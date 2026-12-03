#!/usr/bin/env python3
"""Flow one full patient at a time through CTA-GAN and bounded metrics."""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from ctagan_core import EXP, Generator, predict_volume, sha256
from metrics_chunked import generation_metrics_chunked, generation_metrics_roi_chunked, proxy_box, unclipped_mae


PROJECT = EXP.parents[1]
EXCLUDED = {"CT202202080242", "CT202208040959"}
STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def selected_ids(split: str) -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream) if row["split"] == split and row["id"] not in EXCLUDED)


def source_paths(split: str, case_id: str):
    plain = PROJECT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"
    target = PROJECT / "训练验证" / split / "enhance" / f"{case_id}_enhance.nii.gz"
    return plain, target


def advise_drop_file_cache(path: Path):
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def load_float(image_path: Path):
    original = nib.load(str(image_path), mmap=True)
    canonical = nib.as_closest_canonical(original)
    volume = canonical.get_fdata(dtype=np.float32, caching="unchanged")
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"invalid or non-finite volume {image_path}")
    return original, canonical, volume


def save_nifti(reference, prediction_xyz: np.ndarray, path: Path):
    orientation = nib.orientations.ornt_transform(
        nib.orientations.axcodes2ornt(("R", "A", "S")),
        nib.orientations.io_orientation(reference.affine),
    )
    restored = nib.orientations.apply_orientation(prediction_xyz, orientation)
    if restored.shape != reference.shape or not np.isfinite(restored).all():
        raise ValueError("synthetic CTA shape or finite-value validation failed")
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    output = nib.Nifti1Image(restored, reference.affine, header)
    output.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    output.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    output.header.set_slope_inter(1.0, 0.0)
    nib.save(output, str(path))
    check = nib.load(str(path))
    if check.shape != reference.shape or not np.allclose(check.affine, reference.affine, atol=1e-5):
        raise ValueError("saved CTA NIfTI geometry differs from input NCCT")


def evaluate_case(model, split: str, case_id: str, output_dir: Path, device: torch.device,
                  save_scta: bool, reference_roi_root: Path | None, roi_only: bool) -> dict:
    plain_path, target_path = source_paths(split, case_id)
    source_ref, canonical, source = load_float(plain_path)
    work_path = output_dir / "work" / f"{case_id}.npy"
    started = time.monotonic()
    prediction = predict_volume(model, source, device, work_path)
    # Load the paired CTA only after the NCCT-only generator has finished.
    _, target_canonical, target = load_float(target_path)
    if source.shape != target.shape or not np.allclose(canonical.affine, target_canonical.affine, atol=1e-4):
        raise ValueError(f"paired geometry mismatch: {case_id}")
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    full = {} if roi_only else generation_metrics_chunked(target, prediction)
    proxy = {}
    raw_mae = None
    if not roi_only:
        roi = proxy_box(source.shape, spacing)
        proxy = generation_metrics_chunked(target[roi], prediction[roi])
        raw_mae = unclipped_mae(target, prediction)
    roi_metrics = {}
    if reference_roi_root is not None:
        reference_path = reference_roi_root / split / case_id / "aorta.nii.gz"
        reference = nib.as_closest_canonical(nib.load(str(reference_path), mmap=True))
        reference_mask = np.asarray(reference.dataobj, dtype=np.float32) > 0.5
        if reference.shape != canonical.shape or not np.allclose(reference.affine, canonical.affine, atol=1e-4):
            raise ValueError(f"reference ROI geometry mismatch: {case_id}")
        roi_metrics = generation_metrics_roi_chunked(target, prediction, reference_mask)
        del reference, reference_mask
    additional_metrics = {}
    if not roi_only:
        delta_error_sum = 0.0
        count = 0
        high = low = 0
        for z_start in range(0, source.shape[2], 24):
            z_end = min(source.shape[2], z_start + 24)
            source_chunk = np.asarray(source[:, :, z_start:z_end], dtype=np.float32)
            target_chunk = np.asarray(target[:, :, z_start:z_end], dtype=np.float32)
            prediction_chunk = np.asarray(prediction[:, :, z_start:z_end], dtype=np.float32)
            delta_error_sum += float(np.abs((prediction_chunk - source_chunk) - (target_chunk - source_chunk)).sum(dtype=np.float64))
            count += prediction_chunk.size
            high += int(np.count_nonzero(prediction_chunk >= 3000.0))
            low += int(np.count_nonzero(prediction_chunk <= -1000.0))
        additional_metrics = {
            "unclipped_mae_hu": raw_mae,
            "proxy_mae_hu": proxy["mae_hu"], "proxy_psnr_db": proxy["psnr_db"],
            "proxy_ssim_local_3d": proxy["ssim_local_3d"],
            "enhancement_error_hu": delta_error_sum / max(count, 1),
            "over_3000_hu_fraction": high / max(count, 1),
            "at_or_below_minus_1000_hu_fraction": low / max(count, 1),
            "output_hu_min": float(prediction.min()), "output_hu_max": float(prediction.max()),
        }
    record = {"id": case_id, "split": split, **full, **roi_metrics, **additional_metrics,
              "inference_and_metric_seconds": time.monotonic() - started,
              "plain_sha256": sha256(plain_path), "target_sha256": sha256(target_path)}
    if save_scta:
        save_nifti(source_ref, prediction, output_dir / f"{case_id}_scta.nii.gz")
    work_path.unlink(missing_ok=True)
    advise_drop_file_cache(plain_path)
    advise_drop_file_cache(target_path)
    del prediction, source, target
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-scta", action="store_true")
    parser.add_argument("--reference-roi-root", type=Path,
                        help="development-only fixed CTA-derived ROI root; never sent to the model")
    parser.add_argument("--roi-only", action="store_true",
                        help="skip full-image and central-box metrics when those are already available")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=-1)
    args = parser.parse_args()
    if args.roi_only and args.reference_roi_root is None:
        parser.error("--roi-only requires --reference-roi-root")
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    if args.split == "test" and args.start == 0 and args.stop == -1:
        # Old test references may be read only by this explicitly selected evaluation route.
        pass
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Generator(1, 1).to(device)
    model.load_state_dict(checkpoint.get("generator", checkpoint.get("state_dict", checkpoint)), strict=True)
    model.eval()
    checkpoint_digest = sha256(args.checkpoint)
    cases = selected_ids(args.split)
    stop = len(cases) if args.stop < 0 else min(args.stop, len(cases))
    selected = cases[args.start:stop]
    if not selected:
        raise ValueError("evaluation slice is empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "work").mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / f"{args.split}_{args.start:03d}_{stop:03d}.csv"
    records = []
    started = time.monotonic()
    case_root = args.output_dir / "cases"
    case_root.mkdir(parents=True, exist_ok=True)
    for index, case_id in enumerate(selected, 1):
        plain_path, target_path = source_paths(args.split, case_id)
        case_record_path = case_root / f"{case_id}.json"
        record = None
        if case_record_path.is_file():
            try:
                existing = json.loads(case_record_path.read_text(encoding="utf-8"))
                if (existing.get("checkpoint_sha256") == checkpoint_digest and
                        existing.get("plain_sha256") == sha256(plain_path) and
                        existing.get("target_sha256") == sha256(target_path) and
                        (args.reference_roi_root is None or "roi_mae_hu" in existing) and
                        (not args.roi_only or "mae_hu" not in existing) and
                        (not args.save_scta or (args.output_dir / f"{case_id}_scta.nii.gz").is_file())):
                    record = existing
            except (OSError, json.JSONDecodeError):
                pass
        if record is None:
            record = evaluate_case(model, args.split, case_id, args.output_dir, device, args.save_scta,
                                   args.reference_roi_root, args.roi_only)
            record["checkpoint_sha256"] = checkpoint_digest
            temporary = case_record_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(temporary, case_record_path)
        records.append(record)
        print(json.dumps({"case": case_id, "progress": f"{index}/{len(selected)}",
                          "roi_mae_hu": record.get("roi_mae_hu"),
                          "roi_ssim_local_3d": record.get("roi_ssim_local_3d"),
                          "elapsed_seconds": record["inference_and_metric_seconds"]}), flush=True)
        temporary_csv = output_csv.with_suffix(".tmp")
        with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            writer.writeheader()
            writer.writerows(records)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_csv, output_csv)
        (args.output_dir / "progress.json").write_text(json.dumps({"epoch_or_step": f"case={index}/{len(selected)}:{case_id}",
                                                                    "checkpoint_path": str(args.checkpoint)}) + "\n")
        if STOP_REQUESTED:
            break
    aggregate_keys = [] if args.roi_only else ["mae_hu", "psnr_db", "ssim_local_3d", "unclipped_mae_hu",
                                               "proxy_mae_hu", "proxy_psnr_db", "proxy_ssim_local_3d",
                                               "enhancement_error_hu"]
    if args.reference_roi_root is not None:
        aggregate_keys += ["roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d"]
    aggregate = {key: float(np.mean([row[key] for row in records])) for key in aggregate_keys}
    summary = {"status": "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else
               "COMPLETE" if len(records) == len(selected) else "PARTIAL", "split": args.split,
               "n": len(records), "case_equal_weight_means": aggregate,
               "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
               "metric_protocol": {"orientation": "RAS", "clip_hu": [-1000, 3000], "psnr_range": 4000,
                                   "ssim_window": [7, 7, 7], "case_weight": "equal",
                                   "reference_roi_root": str(args.reference_roi_root) if args.reference_roi_root else None,
                                   "reference_roi_is_model_input": False},
               "physical_ppu": os.environ.get("PPU_DEVICE"),
               "ppu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None,
               "wall_seconds": time.monotonic() - started, "per_case_csv": str(output_csv)}
    (args.output_dir / f"{args.split}_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 75 if STOP_REQUESTED else 0


if __name__ == "__main__":
    raise SystemExit(main())
