#!/usr/bin/env python3
"""Evaluate a 3D-mADUNet checkpoint with bounded, one-case-at-a-time inference."""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import zoom

from metrics_chunked import (generation_metrics_chunked, generation_metrics_roi_chunked,
                             proxy_box, unclipped_mae)
from train_madunet_streaming import (CACHE, EXP, PROJECT, HU_MAX, HU_MIN, VENDOR,
                                     advise_drop_file_cache, build_models, clipped_outputs,
                                     selected_ids, sha256)

ROI_CACHE = EXP / "runs/G0_recovery/aorta_roi_cache"

STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def source_paths(split: str, case_id: str) -> tuple[Path, Path]:
    root = PROJECT / "训练验证" / split
    return (root / "plain" / f"{case_id}_plain_0000.nii.gz",
            root / "enhance" / f"{case_id}_enhance.nii.gz")


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


@torch.inference_mode()
def sliding_predict(generator, volume_dhw: np.ndarray, device: torch.device,
                    patch_dhw: tuple[int, int, int], overlap: float) -> np.ndarray:
    # MONAI is isolated in envs/madunet_pkgs so its dependencies cannot replace the PPU stack.
    from monai.inferers import sliding_window_inference

    tensor = torch.from_numpy(np.ascontiguousarray(volume_dhw))[None, None].to(device)
    prediction = sliding_window_inference(
        inputs=tensor, roi_size=patch_dhw, sw_batch_size=1,
        predictor=lambda x: clipped_outputs(generator(x))["level_0"],
        overlap=overlap, mode="gaussian", sigma_scale=0.125, progress=False,
    )[0, 0].float().cpu().numpy()
    del tensor
    return np.asarray(prediction, dtype=np.float32)


def evaluate_case(generator, split: str, case_id: str, device: torch.device,
                  patch_dhw: tuple[int, int, int], overlap: float,
                  roi_only: bool, reference_roi_root: Path) -> dict:
    plain_path, target_path = source_paths(split, case_id)
    cache_path = CACHE / split / f"{case_id}.npy"
    metadata_path = cache_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    started = time.monotonic()
    prediction_dhw = sliding_predict(generator, np.asarray(cache[0], dtype=np.float32), device,
                                     patch_dhw, overlap)
    expected_dhw = tuple(int(value) for value in cache.shape[1:])
    if prediction_dhw.shape != expected_dhw:
        common = tuple(slice(0, min(a, b)) for a, b in zip(prediction_dhw.shape, expected_dhw))
        fixed = np.zeros(expected_dhw, dtype=np.float32)
        fixed[common] = prediction_dhw[common]
        prediction_dhw = fixed
    if roi_only:
        roi_path = ROI_CACHE / split / f"{case_id}.npy"
        roi = np.load(roi_path, mmap_mode="r", allow_pickle=False)
        if roi.shape != expected_dhw or not np.asarray(roi).any():
            raise ValueError(f"invalid fixed reference ROI cache for {case_id}")
        target_hu = np.asarray(cache[1], dtype=np.float32) * (HU_MAX - HU_MIN) + HU_MIN
        prediction_hu = np.clip(prediction_dhw, 0.0, 1.0) * (HU_MAX - HU_MIN) + HU_MIN
        metrics = generation_metrics_roi_chunked(target_hu, prediction_hu, roi)
        record = {
            "id": case_id, "split": split, **metrics,
            "source_shape_xyz": metadata.get("source_shape_xyz"),
            "resampled_shape_dhw": list(expected_dhw),
            "resampled_spacing_mm": metadata.get("resampled_spacing_mm"),
            "reference_roi_path": str(roi_path.relative_to(EXP)),
            "reference_roi_sha256": sha256(roi_path),
            "inference_and_metric_seconds": time.monotonic() - started,
            "plain_sha256": sha256(plain_path), "target_sha256": sha256(target_path),
            "whole_image_metrics": "NOT_COMPUTED_ROI_SCREENING",
        }
        del cache, roi, target_hu, prediction_hu, prediction_dhw
        advise_drop_file_cache(plain_path)
        advise_drop_file_cache(target_path)
        return record

    original = nib.load(str(plain_path), mmap=True)
    canonical = nib.as_closest_canonical(original)
    target_original = nib.load(str(target_path), mmap=True)
    target = nib.as_closest_canonical(target_original)
    source_shape_xyz = tuple(int(value) for value in canonical.shape)
    if target.shape != canonical.shape or not np.allclose(target.affine, canonical.affine, atol=1e-4):
        raise ValueError(f"paired geometry mismatch for {case_id}")
    source_spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    prediction_resampled_xyz = np.clip(prediction_dhw.transpose(2, 1, 0), 0.0, 1.0)
    prediction_xyz = zoom(prediction_resampled_xyz,
                           tuple(dst / src for dst, src in zip(source_shape_xyz,
                                                                 prediction_resampled_xyz.shape)),
                           order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)
    if prediction_xyz.shape != source_shape_xyz:
        fixed = np.zeros(source_shape_xyz, dtype=np.float32)
        common = tuple(slice(0, min(a, b)) for a, b in zip(prediction_xyz.shape, source_shape_xyz))
        fixed[common] = prediction_xyz[common]
        prediction_xyz = fixed
    prediction_hu = prediction_xyz * (HU_MAX - HU_MIN) + HU_MIN
    target_hu = target.get_fdata(dtype=np.float32, caching="unchanged")
    source_hu = canonical.get_fdata(dtype=np.float32, caching="unchanged")
    full = generation_metrics_chunked(target_hu, prediction_hu)
    roi = proxy_box(source_shape_xyz, source_spacing)
    proxy = generation_metrics_chunked(target_hu[roi], prediction_hu[roi])
    delta_sum = 0.0
    count = 0
    high = low = 0
    for z_start in range(0, source_shape_xyz[2], 24):
        z_end = min(source_shape_xyz[2], z_start + 24)
        source_chunk = np.asarray(source_hu[:, :, z_start:z_end], dtype=np.float32)
        target_chunk = np.asarray(target_hu[:, :, z_start:z_end], dtype=np.float32)
        prediction_chunk = np.asarray(prediction_hu[:, :, z_start:z_end], dtype=np.float32)
        delta_sum += float(np.abs((prediction_chunk - source_chunk) - (target_chunk - source_chunk)).sum(dtype=np.float64))
        count += prediction_chunk.size
        high += int(np.count_nonzero(prediction_chunk >= HU_MAX))
        low += int(np.count_nonzero(prediction_chunk <= HU_MIN))
    record = {"id": case_id, "split": split, **full,
              "unclipped_mae_hu": unclipped_mae(target_hu, prediction_hu),
              "proxy_mae_hu": proxy["mae_hu"], "proxy_psnr_db": proxy["psnr_db"],
              "proxy_ssim_local_3d": proxy["ssim_local_3d"],
              "enhancement_error_hu": delta_sum / max(count, 1),
              "over_3000_hu_fraction": high / max(count, 1),
              "at_or_below_minus_1000_hu_fraction": low / max(count, 1),
              "output_hu_min": float(prediction_hu.min()), "output_hu_max": float(prediction_hu.max()),
              "source_shape_xyz": list(source_shape_xyz), "resampled_shape_dhw": list(expected_dhw),
              "resampled_spacing_mm": metadata.get("resampled_spacing_mm"),
              "inference_and_metric_seconds": time.monotonic() - started,
              "plain_sha256": sha256(plain_path), "target_sha256": sha256(target_path)}
    advise_drop_file_cache(plain_path)
    advise_drop_file_cache(target_path)
    del cache, original, canonical, target_original, target, source_hu, target_hu
    del prediction_dhw, prediction_resampled_xyz, prediction_xyz, prediction_hu
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--patch-dhw", nargs=3, type=int, default=(64, 96, 96))
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--roi-only", action="store_true",
                        help="compute only local reference-aorta ROI metrics for checkpoint screening")
    parser.add_argument("--reference-roi-root", type=Path, default=ROI_CACHE,
                        help="fixed CTA-derived local reference ROI root, used for evaluation only")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    generator, _ = build_models(device)
    generator.load_state_dict(checkpoint["generator"], strict=True)
    generator.eval()
    del checkpoint
    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_root = args.output_dir / "cases"
    case_root.mkdir(parents=True, exist_ok=True)
    case_ids = selected_ids(args.split)
    records = []
    started = time.monotonic()
    for index, case_id in enumerate(case_ids, 1):
        case_path = case_root / f"{case_id}.json"
        record = None
        if case_path.is_file():
            try:
                candidate = json.loads(case_path.read_text(encoding="utf-8"))
                roi_record_is_valid = not args.roi_only or (
                    "roi_mae_hu" in candidate and
                    candidate.get("reference_roi_sha256") == sha256(
                        args.reference_roi_root / args.split / f"{case_id}.npy"))
                if candidate.get("checkpoint_sha256") == sha256(args.checkpoint) and roi_record_is_valid:
                    record = candidate
            except (OSError, json.JSONDecodeError):
                record = None
        if record is None:
            record = evaluate_case(generator, args.split, case_id, device,
                                   tuple(args.patch_dhw), args.overlap, args.roi_only,
                                   args.reference_roi_root)
            record["checkpoint_sha256"] = sha256(args.checkpoint)
            atomic_json(case_path, record)
        records.append(record)
        atomic_json(args.output_dir / "progress.json", {
            "epoch_or_step": f"case={index}/{len(case_ids)}:{case_id}",
            "checkpoint_path": str(args.checkpoint.resolve()),
        })
        print(json.dumps({"case": case_id, "progress": f"{index}/{len(case_ids)}",
                          "roi_mae_hu": record.get("roi_mae_hu"),
                          "roi_ssim_local_3d": record.get("roi_ssim_local_3d"),
                          "mae_hu": record.get("mae_hu"),
                          "ssim_local_3d": record.get("ssim_local_3d"),
                          "elapsed_seconds": record["inference_and_metric_seconds"]}), flush=True)
        if STOP_REQUESTED:
            break
    keys = (("roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d") if args.roi_only else
            ("mae_hu", "psnr_db", "ssim_local_3d", "unclipped_mae_hu", "proxy_mae_hu",
             "proxy_psnr_db", "proxy_ssim_local_3d", "enhancement_error_hu"))
    aggregate = {key: float(np.mean([row[key] for row in records])) for key in keys} if records else {}
    summary = {"status": "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else
               "COMPLETE" if len(records) == len(case_ids) else "PARTIAL",
               "split": args.split, "n": len(records), "case_equal_weight_means": aggregate,
               "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
               "metric_protocol": {"orientation": "RAS", "clip_hu": [-1000, 3000],
                                   "psnr_range": 4000, "ssim_window": [7, 7, 7], "case_weight": "equal",
                                   "resampled_target_spacing_mm": 2.0,
                                   "sliding_window_patch_dhw": list(args.patch_dhw),
                                   "sliding_window_overlap": args.overlap},
               "physical_ppu": os.environ.get("PPU_DEVICE"),
               "evaluation_scope": "fixed_reference_aorta_roi_only" if args.roi_only else "whole_image_plus_proxy",
               "ppu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3
               if device.type == "cuda" else None,
               "wall_seconds": time.monotonic() - started,
               "model_source_commit": "7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a"}
    atomic_json(args.output_dir / f"{args.split}_metrics.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 75 if STOP_REQUESTED else 0


if __name__ == "__main__":
    raise SystemExit(main())
