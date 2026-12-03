#!/usr/bin/env python3
"""Compare SciPy and device-resident antialias resampling on a bounded volume."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cache_ctagan_coarse_2mm import output_shape_at_spacing, resample_volume_cpu, resample_volume_gpu

EXP = Path(__file__).resolve().parents[1]
OUTPUT = EXP / "runs/G4_aorta_refinement/resample_equivalence/result.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    shape_xyz = (512, 512, 160)
    spacing_xyz = (0.82, 0.82, 0.70)
    target_shape = output_shape_at_spacing(shape_xyz, spacing_xyz, 2.0)
    rng = np.random.default_rng(20261202)
    source = (rng.standard_normal(shape_xyz, dtype=np.float32) * 900.0 + 300.0).astype(np.float32)
    cpu_source = source.copy()
    gpu_source = source.copy()

    started = time.monotonic()
    expected = resample_volume_cpu(cpu_source, target_shape)
    cpu_seconds = time.monotonic() - started

    started = time.monotonic()
    actual = resample_volume_gpu(gpu_source, target_shape, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gpu_seconds = time.monotonic() - started

    difference = np.abs(expected - actual)
    maximum = float(difference.max(initial=0.0))
    mean = float(difference.mean(dtype=np.float64))
    result = {
        "status": "PASS" if maximum <= 0.05 and mean <= 0.005 else "REVIEW",
        "input_shape_xyz": list(shape_xyz),
        "spacing_xyz_mm": list(spacing_xyz),
        "output_shape_xyz": list(target_shape),
        "cpu_seconds": cpu_seconds,
        "gpu_seconds": gpu_seconds,
        "speedup": cpu_seconds / gpu_seconds if gpu_seconds else None,
        "max_abs_difference_hu": maximum,
        "mean_abs_difference_hu": mean,
        "rmse_difference_hu": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "guard": {"max_abs_difference_hu": 0.05, "mean_abs_difference_hu": 0.005},
        "ppu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda" else None,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" and gpu_seconds < cpu_seconds else 2


if __name__ == "__main__":
    raise SystemExit(main())
