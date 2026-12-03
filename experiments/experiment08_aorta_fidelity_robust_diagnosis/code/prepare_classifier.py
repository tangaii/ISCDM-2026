"""Build shared 1.5 mm NCCT and generator-specific sCTA inputs, one case at a time."""
from __future__ import annotations

import argparse
import csv
import time

from common import CACHE, E07, G4, PREP, REFINERS, Stop, atomic_json, cases, drop_cache
from common import ncct_path, read_json, torch_runtime
from generation import GeneratorPipeline, grid_shape, load_matching, load_volume, prepare_low, restore, sha256
from views import VERSION, native_crop, physical_view, save_view
import numpy as np
import torch


ARCHIVE = E07 / "runs/G6_final"
ARCHIVED = {"A": "G1_test200_inference", "B": "G4_test200_inference", "C": "g4b_test200_inference"}


def cache_path(split, variant, case_id):
    return CACHE / split / variant / f"{case_id}.npy"


def lineage(variant, generator_sha, refiner_sha):
    return {"protocol": VERSION, "generator_sha256": generator_sha,
            "refiner_sha256": refiner_sha, "inference_batch_size": 1,
            "restoration": ("coarse" if variant == "A" else
                            "residual" if variant.endswith("-residual") else "full")}


def archive_index(split, variant, signature):
    if variant == "G3-A":
        return {}
    if variant == "B" and split == "val":
        registry = ARCHIVE / "G4A_val40_inference/case_records"
        records = (read_json(path) for path in registry.glob("*.json"))
    elif split == "test":
        root = ARCHIVE / ARCHIVED[variant]
        csv_path = root / "predictions_merged.csv"
        if not csv_path.is_file():
            csv_path = root / "predictions_shard_000.csv"
        with csv_path.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
    else:
        return {}
    paths = {}
    import json
    from pathlib import Path

    for row in records:
        ver = row["model_version"]
        if isinstance(ver, str):
            ver = json.loads(ver)
        if (row["status"] != "COMPLETE" or
                str(row["affine_match"]).lower() != "true" or
                ver["generator_sha256"] != signature["generator_sha256"] or
                ver.get("refiner_sha256") != signature["refiner_sha256"]):
            raise ValueError(f"unexpected archived sCTA provenance for {variant}/{row['case_id']}")
        identifier = row["case_id"].removesuffix("_plain_0000")
        path = Path(row["synthetic_cta_path"])
        if path.is_file():
            paths[identifier] = path
    return paths


def inherited_low(canonical, spacing, split, case_id, generator_sha):
    coarse_file = G4 / "coarse_cache" / split / f"{case_id}.npy"
    plain_file = E07 / "runs/G2_madunet/cache" / split / f"{case_id}.npy"
    coarse_meta = read_json(coarse_file.with_suffix(".json"))
    plain_meta = read_json(plain_file.with_suffix(".json"))
    shape = grid_shape(canonical.shape, spacing)
    scales = np.divide(np.asarray(canonical.shape) - 1, np.asarray(shape) - 1,
                       out=np.ones(3), where=np.asarray(shape) > 1)
    affine = canonical.affine.copy()
    affine[:3, :3] *= scales
    if (coarse_meta["checkpoint_sha256"] != generator_sha or coarse_meta.get("inference_batch_size", 1) != 1
            or not np.allclose(affine, coarse_meta["output_affine_ras"], rtol=0, atol=1e-5)
            or not np.allclose(affine, plain_meta["resampled_affine_ras"], rtol=0, atol=1e-5)
            or coarse_meta["source_sha256"] != plain_meta["signature"]["source_sha256"]):
        raise ValueError(f"E07 2 mm cache geometry or provenance mismatch for {split}/{case_id}")
    pair = np.load(plain_file, mmap_mode="r", allow_pickle=False)
    coarse = np.load(coarse_file, mmap_mode="r", allow_pickle=False)
    if pair.shape != (2, *shape[::-1]) or coarse.shape != shape[::-1]:
        raise ValueError(f"E07 2 mm cache shape mismatch for {split}/{case_id}")
    return pair[0].transpose(2, 1, 0), coarse.transpose(2, 1, 0), (plain_file, coarse_file)


def source_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def valid_metadata(path, required):
    metadata = path.with_suffix(".json")
    if not path.is_file() or not metadata.is_file():
        return None
    saved = read_json(metadata)
    return saved if (all(saved.get(k) == v for k, v in required.items())
                     and saved.get("cache_sha256") == sha256(path)) else None


def store(path, view, bounds, record):
    save_view(path, view)
    atomic_json(path.with_suffix(".json"), {**record, "bounds_dhw": bounds,
                                           "dtype": "float32", "shape_dhw": list(view.shape),
                                           "cache_sha256": sha256(path)})
    drop_cache(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", choices=("train", "val", "test"), required=True)
    parser.add_argument("--variants", nargs="+", choices=("A", "B", "C", "G3-A"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", default=str(PREP))
    args = parser.parse_args()
    from pathlib import Path
    out = Path(args.output_dir)
    torch_runtime()
    device = torch.device(args.device)
    pipeline = GeneratorPipeline(device)
    signatures = {v: lineage(v, pipeline.generator_sha, sha256(REFINERS[v]) if REFINERS[v] else None)
                  for v in args.variants}
    stop = Stop()
    started = time.monotonic()
    complete = 0
    for split in args.split:
        rows = cases(split)
        if args.limit:
            rows = rows[:args.limit]
        archive_variants = list(args.variants)
        if "A" not in archive_variants and any(v in {"B", "C", "G3-A"} for v in args.variants):
            archive_variants.append("A")
        archive = {}
        for variant in archive_variants:
            signature = signatures.get(variant)
            if signature is None:
                signature = lineage(variant, pipeline.generator_sha,
                                    sha256(REFINERS[variant]) if REFINERS[variant] else None)
            archive[variant] = archive_index(split, variant, signature)
        for row in rows:
            if stop:
                return 0
            tick = time.monotonic()
            case_id = row["id"]
            source_file = ncct_path(split, case_id)
            base = {"protocol": VERSION, "source_stamp": source_stamp(source_file),
                    "source_path": str(source_file)}
            plain_cache = cache_path(split, "NCCT", case_id)
            ncct_meta = valid_metadata(plain_cache, base)
            missing = [v for v in args.variants if valid_metadata(
                cache_path(split, v, case_id), {**base, **signatures[v]}) is None]
            if not missing and ncct_meta is not None:
                complete += 1
                continue
            _, canonical, source, spacing = load_volume(source_file)
            if ncct_meta is None:
                n, bounds = physical_view(source, spacing)
                store(plain_cache, n, bounds, {
                    **base, "spacing_xyz": list(spacing), "native_shape_xyz": list(source.shape),
                    "native_affine_ras": canonical.affine.tolist()})
                del n
            else:
                bounds = ncct_meta["bounds_dhw"]
            crop = native_crop(source.shape, spacing)
            low = None
            native_coarse = None
            if split == "test" and any(v != "A" and case_id not in archive.get(v, {}) for v in missing):
                if case_id in archive.get("A", {}):
                    native_coarse = load_matching(archive["A"].get(case_id), canonical)
                if native_coarse is None:
                    work = out / f".{case_id}_test_coarse.npy"
                    prediction = pipeline.coarse(source, work)
                    native_coarse = np.array(prediction, dtype=np.float32, copy=True)
                    prediction._mmap.close()
                    work.unlink(missing_ok=True)
            for variant in missing:
                history_file = archive[variant].get(case_id)
                if history_file:
                    native = load_matching(history_file, canonical)
                    view, current_bounds = physical_view(native, spacing)
                    origin = {"archived_scta": str(history_file)}
                elif variant == "A":
                    native = native_coarse
                    if native is None:
                        work = out / f".{case_id}_coarse.npy"
                        prediction = pipeline.coarse(source[:, :, crop[2]], work)
                        native = np.array(prediction, dtype=np.float32, copy=True)
                        prediction._mmap.close()
                        work.unlink(missing_ok=True)
                    view, current_bounds = physical_view(native[crop[0], crop[1], :], spacing, cropped=True)
                    origin = {"axial_native_slice_subset": [crop[2].start, crop[2].stop]}
                else:
                    if low is None:
                        if split == "test":
                            plain_low = prepare_low(source, spacing, device)
                            coarse_low = prepare_low(native_coarse, spacing, device, plain_low.shape)
                            low_paths = ()
                        else:
                            plain_low, coarse_low, low_paths = inherited_low(canonical, spacing, split, case_id, pipeline.generator_sha)
                        low = (plain_low, coarse_low, low_paths)
                    plain_low, coarse_low, low_paths = low
                    refined = pipeline.refine(REFINERS[variant], plain_low, coarse_low)
                    native = restore(refined, coarse_low, native_coarse, source.shape, device, mode="full")
                    view, current_bounds = physical_view(native, spacing, cropped=True)
                    origin = {"refiner_inputs": [str(p) for p in low_paths]}
                    del refined
                if tuple(tuple(x) for x in bounds) != current_bounds:
                    raise ValueError(f"paired classifier crop differs for {case_id}")
                store(cache_path(split, variant, case_id), view, bounds, {**base, **signatures[variant], **origin})
                del native, view
            if low is not None:
                del low, plain_low, coarse_low
                for path in low_paths:
                    drop_cache(path)
            if native_coarse is not None and isinstance(native_coarse, np.memmap):
                native_coarse._mmap.close()
            del canonical, source, native_coarse
            complete += 1
            seconds = time.monotonic() - started
            record = {"epoch_or_step": f"{split} {case_id}, {complete} cases", "cases": complete,
                      "seconds": seconds, "last_seconds": time.monotonic() - tick}
            atomic_json(out / "progress.json", record)
            if complete % 10 == 0 or complete == 1:
                print(record, flush=True)
    atomic_json(out / "cache_summary.json", {"status": "COMPLETE", "cases": complete,
                                            "splits": args.split, "lineages": signatures,
                                            "seconds": time.monotonic() - started})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
