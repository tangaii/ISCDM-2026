"""Stream actual native-space sCTA exports through the fixed E07 ROI evaluator."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from common import E07, REFINERS, ROOT, ROI, Stop, atomic_json, cases, drop_cache
from common import ncct_path, read_json, torch_runtime, write_csv
from evaluate_g4_test200 import evaluation_grid, load_resampled, roi_bbox
from generation import GeneratorPipeline, load_matching, load_volume, prepare_low, restore, save_scta, sha256
from metrics_chunked import generation_metrics_chunked, generation_metrics_roi_chunked
from prepare_classifier import archive_index, cache_path, inherited_low, lineage, source_stamp, store, valid_metadata
from views import VERSION, physical_view, prepare_pair
import nibabel as nib
import numpy as np
import torch

ROI_KEYS = ("roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d")


def read_reference(split, case_id, canonical, full=False, edge=False):
    _, shape, affine, spacing = evaluation_grid(canonical)
    mask_path = ROI / split / case_id / "aorta.nii.gz"
    qc = read_json(mask_path.with_name("qc.json"))
    if qc["status"] != "COMPLETE" or qc["qc_status"] != "PASS":
        raise ValueError(f"fixed ROI QC failed for {case_id}")
    target_path = ncct_path(split, case_id).parent.parent / "enhance" / f"{case_id}_enhance.nii.gz"
    mask_img = nib.as_closest_canonical(nib.load(mask_path, mmap=True))
    mask = load_resampled(mask_img, shape, affine, 0) > 0.5
    bounds = roi_bbox(mask, halo=3)
    local_shape = tuple(sl.stop - sl.start for sl in bounds)
    local_affine = affine.copy()
    local_affine[:3, 3] = (affine @ np.asarray([*(sl.start for sl in bounds), 1.0]))[:3]
    target_image = nib.as_closest_canonical(nib.load(target_path, mmap=True))
    raw_target = np.asarray(target_image.dataobj, dtype=np.float32)
    float_target = nib.Nifti1Image(raw_target, target_image.affine)
    target = load_resampled(float_target, local_shape, local_affine, 1)
    whole = load_resampled(float_target, shape, affine, 1) if full or edge else None
    drop_cache(mask_path)
    drop_cache(target_path)
    return local_shape, local_affine, spacing, mask[bounds].copy(), target, shape, affine, whole, mask


def score_native(prediction, reference, full=False, edge=False):
    shape, affine, spacing, roi, target, full_shape, full_affine, whole_target, full_roi = reference
    pred = load_resampled(prediction, shape, affine, 1)
    row = generation_metrics_roi_chunked(target, pred, roi, chunk_depth=24)
    if full or edge:
        pred_whole = load_resampled(prediction, full_shape, full_affine, 1)
        if full:
            row.update({"full_" + key: value for key, value in
                        generation_metrics_chunked(whole_target, pred_whole, chunk_depth=24).items()})
        if edge:
            error = np.clip(pred, -1000, 3000) - np.clip(target, -1000, 3000)
            sums, counts = 0, 0
            for axis, step in enumerate(spacing):
                left = [slice(None)] * 3
                right = left.copy()
                left[axis] = slice(None, -1)
                right[axis] = slice(1, None)
                selected = roi[tuple(left)] | roi[tuple(right)]
                sums += float(np.abs(np.diff(error, axis=axis))[selected].sum(dtype=np.float64)) / step
                counts += int(selected.sum())
            row["edge_mae_hu_per_mm"] = sums / max(1, counts)
            sampled = (slice(None, None, 2),) * 3
            outside = ~full_roi[sampled]
            sample_error = np.abs(np.clip(pred_whole[sampled], -1000, 3000)
                                  - np.clip(whole_target[sampled], -1000, 3000))
            row["nonroi_sample_mae_hu"] = float(sample_error[outside].mean())
    return row


def native_export(original, values, path):
    if not np.isfinite(values).all():
        raise ValueError("native sCTA has nonfinite HU")
    orientation = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R", "A", "S")),
                                                    nib.orientations.io_orientation(original.affine))
    restored = nib.orientations.apply_orientation(values, orientation)
    header = original.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(restored, original.affine, header=header)
    for name in ("qform", "sform"):
        form, code = getattr(original, f"get_{name}")(coded=True)
        getattr(image, f"set_{name}")(form, int(code))
    image.header.set_slope_inter(1.0, 0.0)
    nib.save(image, path)
    native = nib.load(path, mmap=True)
    if (native.shape != original.shape or not np.allclose(native.affine, original.affine, rtol=0, atol=1e-5)
            or native.dataobj.slope != 1 or native.dataobj.inter != 0):
        raise ValueError("exported sCTA geometry or HU scaling differs")
    return nib.as_closest_canonical(native)


def save_classifier_input(split, variant, case_id, source_path, canonical, array, spacing, signature, source=None):
    if variant is None:
        return
    plain_cache = cache_path(split, "NCCT", case_id)
    base = {"protocol": VERSION, "source_stamp": source_stamp(source_path), "source_path": str(source_path)}
    plain = valid_metadata(plain_cache, base)
    if plain is None:
        source = source if source is not None else np.asarray(canonical.dataobj, dtype=np.float32)
        view, bounds = physical_view(source, spacing)
        store(plain_cache, view, bounds, {**base, "spacing_xyz": list(spacing),
                                         "native_shape_xyz": list(source.shape),
                                         "native_affine_ras": canonical.affine.tolist()})
    else:
        bounds = tuple(tuple(v) for v in plain["bounds_dhw"])
    path = cache_path(split, variant, case_id)
    if valid_metadata(path, {**base, **signature}) is None:
        view, test_bounds = physical_view(array, spacing)
        if test_bounds != bounds:
            raise ValueError("mismatching E08 native classifier view")
        store(path, view, bounds, {**base, **signature, "source": "E08 native generation export"})


def summarize(out, rows, elapsed):
    values = {key: float(np.mean([row[key] for row in rows]))
              for key in rows[0] if key.startswith(("roi_", "full_", "edge_", "nonroi_"))
              and not key.endswith(("count", "centres"))}
    write_csv(out / "per_case.csv", rows)
    atomic_json(out / "metrics.json", {"status": "COMPLETE", "n": len(rows), "seconds": elapsed, **values})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--candidate", action="append", nargs=3, metavar=("NAME", "RESTORE", "WEIGHTS"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--make-classifier-cache", action="store_true")
    p.add_argument("--keep-export", action="store_true")
    p.add_argument("--check-spatial", action="store_true")
    p.add_argument("--full-image", action="store_true")
    p.add_argument("--edge", action="store_true")
    p.add_argument("--archive-only", choices=("A", "B", "C"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    torch_runtime()
    device = torch.device(args.device)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    stop = Stop()
    pipeline = GeneratorPipeline(device)
    coarse_sig = lineage("A", pipeline.generator_sha, None)
    g1_archive = archive_index("test", "A", coarse_sig) if args.split == "test" else {}
    archived = None
    if args.archive_only:
        checkpoint = REFINERS[args.archive_only]
        sig = lineage(args.archive_only, pipeline.generator_sha, sha256(checkpoint) if checkpoint else None)
        archived = archive_index(args.split, args.archive_only, sig)
    candidates = []
    for name, mode, path in args.candidate:
        if mode not in {"coarse", "full", "residual"}:
            p.error(f"invalid restoration {mode}")
        ref = Path(path).resolve() if path != "-" else None
        if not archived and (mode == "coarse") != (ref is None):
            p.error("provide refiner checkpoint only for full or residual restoration")
        sig = {"protocol": VERSION, "generator_sha256": pipeline.generator_sha,
               "refiner_sha256": sha256(ref) if ref else None, "inference_batch_size": 1, "restoration": mode}
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / "config.json", {"lineage": sig, "split": args.split,
                    "refiner": str(ref) if ref else None, "archive_only": args.archive_only,
                    "full_image": args.full_image, "edge": args.edge, "shards": args.shards, "shard": args.shard})
        candidates.append((name, mode, ref, out, sig))
    rows = cases(args.split)[args.shard::args.shards]
    if args.check_spatial:
        maxim = max(rows, key=lambda row: ncct_path(args.split, row["id"]).stat().st_size)
        checks = {rows[len(rows) // 2]["id"], maxim["id"]}
    else:
        checks = set()
    spatial = root / "spatial_checks.json"
    checks_done = read_json(spatial) if spatial.exists() else {}
    scores = {n: [] for n, *_ in candidates}
    timer = time.monotonic()
    pending = root / "case_metrics.jsonl"
    resumed = {}
    if pending.is_file():
        import json
        with pending.open() as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                    resumed[entry["case_id"]] = entry
                except json.JSONDecodeError:
                    continue
    for number, row in enumerate(rows, 1):
        if stop:
            return
        case_id = row["id"]
        if case_id in resumed:
            for name in scores:
                scores[name].append(resumed[case_id]["candidates"][name])
            continue
        tick = time.monotonic()
        npath = ncct_path(args.split, case_id)
        original = nib.load(npath, mmap=True)
        canonical = nib.as_closest_canonical(original)
        spacing = tuple(float(v) for v in canonical.header.get_zooms()[:3])
        shape = canonical.shape
        needs_coarse = not archived and (args.split == "test" or args.check_spatial or
                                       any(m in {"residual", "coarse"} for _, m, *_ in candidates))
        source = None
        coarse_native = None
        work = root / ".coarse_native.npy"
        temporary = root / ".eval_native.nii"
        if needs_coarse:
            if case_id in g1_archive:
                coarse_native = load_matching(g1_archive[case_id], canonical)
            else:
                source = np.asarray(canonical.dataobj, dtype=np.float32)
                coarse_native = pipeline.coarse(source, work)
            if args.make_classifier_cache and args.split == "val" and coarse_native is not None:
                save_classifier_input(args.split, "A", case_id, npath, canonical, coarse_native, spacing, coarse_sig, source)
        low_paths = ()
        low_n, low_c = None, None
        if not archived and any(ref is not None for _, _, ref, *_ in candidates):
            if args.split == "test":
                source = source if source is not None else np.asarray(canonical.dataobj, dtype=np.float32)
                low_n = prepare_low(source, spacing, device)
                low_c = prepare_low(coarse_native, spacing, device, low_n.shape)
            else:
                low_n, low_c, low_paths = inherited_low(canonical, spacing, args.split, case_id, pipeline.generator_sha)
            if case_id in checks:
                nc = prepare_low(source, spacing, device)
                cc = prepare_low(coarse_native, spacing, device, nc.shape)
                checks_done[case_id] = {
                    "source_bytes": npath.stat().st_size, "native_shape_xyz": list(shape),
                    "low_shape_xyz": list(nc.shape), "source_affine_ras": canonical.affine.tolist(),
                    "max_ncct_low_hu_difference": float(np.max(np.abs(nc - low_n)) * 4000),
                    "max_coarse_low_hu_difference": float(np.max(np.abs(cc - low_c)) * 4000)}
                del nc, cc
        refined = {}
        # Model inference stays independent of the CTA-derived evaluation reference.
        if not archived:
            for _, _, ref, *_ in candidates:
                if ref is not None and ref not in refined:
                    refined[ref] = pipeline.refine(ref, low_n, low_c)
        reference = None
        case_results = {}
        try:
            for name, mode, ref, out, sig in candidates:
                if archived:
                    native = nib.as_closest_canonical(nib.load(archived[case_id], mmap=True))
                    if native.shape != shape or not np.allclose(native.affine, canonical.affine, rtol=0, atol=1e-5):
                        raise ValueError(f"archived sCTA geometry differs for {case_id}")
                    values = None
                else:
                    values = coarse_native if mode == "coarse" else restore(refined[ref], low_c, coarse_native,
                                                                           shape, device, mode)
                    native = native_export(original, values, temporary)
                if args.make_classifier_cache and values is not None:
                    save_classifier_input(args.split, name, case_id, npath, canonical, values, spacing, sig, source)
                if case_id in checks and mode == "full" and ref == REFINERS["C"]:
                    scta, bounds = physical_view(values, spacing)
                    n, _ = physical_view(source, spacing)
                    cached = cache_path(args.split, "C", case_id)
                    cached_volume = np.load(cached, mmap_mode="r") if cached.exists() else scta
                    x = prepare_pair(n, scta, bounds, torch.device("cpu"))
                    x_cache = prepare_pair(n, cached_volume, bounds, torch.device("cpu"))
                    x_fp16 = prepare_pair(n.astype(np.float16), scta.astype(np.float16), bounds, torch.device("cpu"))
                    result = checks_done[case_id]
                    result.update({"raw_cache_dtype": str(cached_volume.dtype), "bounds_dhw": bounds,
                                   "scta_hu_minmax": [float(values.min()), float(values.max())],
                                   "cached_native_scta_max_hu_difference": float(np.max(np.abs(scta - cached_volume))),
                                   "normalized_inputs_max_abs": (x - x_cache).abs().flatten(1).amax(1).tolist(),
                                   "fp16_simulated_max_abs": (x - x_fp16).abs().flatten(1).amax(1).tolist(),
                                   "output_shape_matches": native.shape == canonical.shape,
                                   "output_affine_max_abs": float(np.max(np.abs(native.affine - canonical.affine)))})
                    atomic_json(spatial, checks_done)
                if args.split != "train":
                    if reference is None:
                        reference = read_reference(args.split, case_id, canonical, args.full_image, args.edge)
                    metrics = score_native(native, reference, args.full_image, args.edge)
                else:
                    metrics = {}
                if args.keep_export and values is not None:
                    save_scta(original, values, out / "scta" / f"{case_id}_scta.nii.gz")
                    drop_cache(out / "scta" / f"{case_id}_scta.nii.gz")
                del native, values
                if archived:
                    drop_cache(archived[case_id])
                drop_cache(temporary)
                temporary.unlink(missing_ok=True)
                result = {"case_id": case_id, **metrics, "seconds_cumulative_per_case": time.monotonic() - tick}
                case_results[name] = result
                scores[name].append(result)
        finally:
            if isinstance(coarse_native, np.memmap):
                coarse_native._mmap.close()
            del coarse_native, source, reference, refined, low_n, low_c
            for path in (work, temporary, npath, *low_paths):
                drop_cache(path)
            work.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)
        elapsed = time.monotonic() - timer
        import json
        with pending.open("a") as stream:
            stream.write(json.dumps({"case_id": case_id, "candidates": case_results}, allow_nan=False) + "\n")
        result = {"epoch_or_step": f"{args.split} {number}/{len(rows)}", "cases": number,
                  "seconds": elapsed, "last_seconds": time.monotonic() - tick}
        atomic_json(root / "progress.json", result)
        if number == 1 or number % 10 == 0:
            print(result, flush=True)
    for name, _, _, out, _ in candidates:
        summarize(out, scores[name], time.monotonic() - timer)


if __name__ == "__main__":
    main()
