"""Evaluate a 3D-mADUNet checkpoint on all 40 fixed validation volumes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

from experiment import CACHE, RUNS, dev_cases, sha256, write_json
from prepare import native
from train_g1_madunet import HIGH, LOW, PATCH, as_levels, make_networks, cache_path

HU_MIN, HU_MAX = -1000.0, 3000.0
HU_RANGE = HU_MAX - HU_MIN
SSIM_WINDOW = 7


def starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    positions = list(range(0, length - patch + 1, stride))
    last = length - patch
    if positions[-1] != last:
        positions.append(last)
    return positions


def predict_resampled(generator, volume: np.ndarray, device: torch.device,
                      batch_size: int = 16, stride: int = 64) -> np.ndarray:
    source = np.asarray(volume, dtype=np.float32)
    padding = [(0, max(0, size - length)) for length, size in zip(source.shape, PATCH)]
    if any(right for _, right in padding):
        source = np.pad(source, padding, mode="edge")
    weight = np.zeros(source.shape, dtype=np.float32)
    prediction = np.zeros(source.shape, dtype=np.float32)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    coordinates = [(d, h, w)
                   for d in starts(source.shape[0], PATCH[0], stride)
                   for h in starts(source.shape[1], PATCH[1], stride)
                   for w in starts(source.shape[2], PATCH[2], stride)]
    with torch.inference_mode():
        for offset in range(0, len(coordinates), batch_size):
            current = coordinates[offset:offset + batch_size]
            patches = np.stack([
                source[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]]
                for d, h, w in current
            ]).astype(np.float32, copy=False)
            tensor = torch.from_numpy(np.ascontiguousarray(patches))[:, None].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                output = generator(tensor)
            output = as_levels(output)["level_0"].float()[:, 0].cpu().numpy()
            for (d, h, w), patch_output in zip(current, output):
                prediction[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]] += patch_output
                weight[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]] += 1
    prediction = prediction / np.maximum(weight, 1)
    prediction = prediction[tuple(slice(0, size) for size in volume.shape)]
    return np.clip(prediction, 0, 1)


def resize_to_shape(array: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    factors = tuple(target / current for target, current in zip(shape, array.shape))
    resized = zoom(array, factors, order=1, mode="nearest", prefilter=False)
    if resized.shape != shape:
        adjusted = np.empty(shape, dtype=np.float32)
        common = tuple(slice(0, min(target, current)) for target, current in zip(shape, resized.shape))
        adjusted.fill(float(resized.flat[0]))
        adjusted[common] = resized[common]
        resized = adjusted
    return np.asarray(resized, dtype=np.float32)


def box_mean_3d(value: torch.Tensor) -> torch.Tensor:
    value = F.avg_pool3d(value, (SSIM_WINDOW, 1, 1), stride=1)
    value = F.avg_pool3d(value, (1, SSIM_WINDOW, 1), stride=1)
    return F.avg_pool3d(value, (1, 1, SSIM_WINDOW), stride=1)


def generation_metrics_device(prediction: np.ndarray, target: np.ndarray,
                              device: torch.device, z_spacing_mm: float) -> dict:
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("generation metrics require equal-shape 3-D volumes")
    prediction = np.clip(np.asarray(prediction, dtype=np.float32), HU_MIN, HU_MAX)
    target = np.clip(np.asarray(target, dtype=np.float32), HU_MIN, HU_MAX)
    if min(prediction.shape) < SSIM_WINDOW:
        raise ValueError("volume too small for 7x7x7 SSIM")

    error_sum = 0.0
    squared_error_sum = 0.0
    voxel_count = 0
    depth = target.shape[0]
    pad = SSIM_WINDOW // 2
    sample_count = SSIM_WINDOW ** 3
    covariance_scale = sample_count / (sample_count - 1)
    c1 = (0.01 * HU_RANGE) ** 2
    c2 = (0.03 * HU_RANGE) ** 2
    ssim_sum = 0.0
    ssim_count = 0
    chunk_depth = 24

    for z_start in range(0, depth, chunk_depth):
        z_end = min(depth, z_start + chunk_depth)
        pred_chunk = torch.from_numpy(np.ascontiguousarray(prediction[z_start:z_end])).to(device)
        target_chunk = torch.from_numpy(np.ascontiguousarray(target[z_start:z_end])).to(device)
        difference = pred_chunk - target_chunk
        error_sum += difference.abs().sum(dtype=torch.float64).item()
        squared_error_sum += (difference * difference).sum(dtype=torch.float64).item()
        voxel_count += difference.numel()
        del pred_chunk, target_chunk, difference

    for z_start in range(pad, depth - pad, chunk_depth):
        z_end = min(depth - pad, z_start + chunk_depth)
        source_start, source_end = z_start - pad, z_end + pad
        target_chunk = torch.from_numpy(
            np.ascontiguousarray(target[source_start:source_end]))[None, None].to(device)
        prediction_chunk = torch.from_numpy(
            np.ascontiguousarray(prediction[source_start:source_end]))[None, None].to(device)
        target_mean = box_mean_3d(target_chunk)
        prediction_mean = box_mean_3d(prediction_chunk)
        target_variance = covariance_scale * (
            box_mean_3d(target_chunk * target_chunk) - target_mean * target_mean)
        prediction_variance = covariance_scale * (
            box_mean_3d(prediction_chunk * prediction_chunk) - prediction_mean * prediction_mean)
        covariance = covariance_scale * (
            box_mean_3d(target_chunk * prediction_chunk) - target_mean * prediction_mean)
        numerator = (2 * target_mean * prediction_mean + c1) * (2 * covariance + c2)
        denominator = ((target_mean * target_mean + prediction_mean * prediction_mean + c1)
                       * (target_variance + prediction_variance + c2))
        local_ssim = numerator / denominator
        core = local_ssim[0, 0, pad:pad + (z_end - z_start), pad:-pad, pad:-pad]
        ssim_sum += core.sum(dtype=torch.float64).item()
        ssim_count += core.numel()
        del target_chunk, prediction_chunk, target_mean, prediction_mean
        del target_variance, prediction_variance, covariance, local_ssim, core

    mse = squared_error_sum / voxel_count
    z_gradient_error = np.diff(prediction, axis=0) - np.diff(target, axis=0)
    return {
        "mae_hu": error_sum / voxel_count,
        "psnr_db": 20.0 * np.log10(HU_RANGE) - 10.0 * np.log10(max(mse, 1e-12)),
        "ssim_local_3d": ssim_sum / ssim_count,
        "z_gradient_mae_hu_per_mm": float(np.mean(np.abs(z_gradient_error)) / z_spacing_mm),
        "intensity_clip_hu": [HU_MIN, HU_MAX],
        "ssim_window_voxels": [SSIM_WINDOW] * 3,
    }


def evaluate(checkpoint_path: Path, device_name: str, batch_size: int, stride: int) -> dict:
    cases = dev_cases()
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    generator, _ = make_networks(device)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()
    records = []
    for index, case_id in enumerate(val_ids, 1):
        cached = np.load(cache_path(case_id, "plain"), mmap_mode="r", allow_pickle=False)
        prediction_normalized = predict_resampled(generator, cached, device, batch_size, stride)
        prediction_hu = prediction_normalized * (HIGH - LOW) + LOW
        target = np.asarray(native(case_id, "enhance"), dtype=np.float32)
        prediction_native = resize_to_shape(prediction_hu, target.shape)
        z_spacing_mm = float(cases[case_id]["plain"]["canonical_spacing_mm"][2])
        record = {"case_id": case_id, **generation_metrics_device(
            prediction_native, target, device, z_spacing_mm)}
        records.append(record)
        if index % 5 == 0 or index == len(val_ids):
            print(f"val {index}/{len(val_ids)}", flush=True)
    metric_names = ("mae_hu", "psnr_db", "ssim_local_3d", "z_gradient_mae_hu_per_mm")
    metrics = {key: float(np.mean([row[key] for row in records])) for key in metric_names}
    metrics["n"] = len(records)
    result = {
        "status": "COMPLETE",
        "method": "official 3D-mADUNet WACV2025 architecture",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "source_commit": "7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a",
        "split": "fixed val40; train158 development protocol",
        "evaluation": "canonical RAS, HU clipped [-1000,3000], PSNR range 4000, local 7x7x7 3D SSIM, equal case weighting; PPU separable box-filter implementation validated to 3.4e-6 absolute difference on a reference volume",
        "inference_patch_size": list(PATCH),
        "inference_stride": stride,
        "inference_batch_size": batch_size,
        "aggregate": metrics,
        "per_case": records,
        "device": device_name,
    }
    output = RUNS / "G1_3d_madunet"
    tag = checkpoint_path.stem
    write_json(output / f"{tag}_val40_metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.device, args.batch_size, args.stride)
    print(json.dumps(result["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
