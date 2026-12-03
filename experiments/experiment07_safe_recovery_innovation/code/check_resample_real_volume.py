#!/usr/bin/env python3
"""Compare CPU and PPU resampling on an existing NCCT volume and grid."""
from __future__ import annotations

import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from cache_ctagan_coarse_2mm import CACHE, EXP, PROJECT, output_shape_at_spacing, resample_volume_cpu, resample_volume_gpu

OUTPUT = EXP / "runs/G4_aorta_refinement/resample_equivalence/real_volume_result.json"


def main() -> int:
    train_root = EXP / "runs/G4_aorta_refinement/coarse_cache/train"
    records = sorted(path for path in train_root.glob("*.json")
                     if path.name not in {"progress.json", "summary.json"})
    if not records:
        raise FileNotFoundError("no completed G4 coarse-cache case is available")
    case_id = records[0].stem
    cache_meta = json.loads((CACHE / "train" / f"{case_id}.json").read_text(encoding="utf-8"))
    source_path = PROJECT / "训练验证/train/plain" / f"{case_id}_plain_0000.nii.gz"
    image = nib.as_closest_canonical(nib.load(str(source_path), mmap=True))
    source = image.get_fdata(dtype=np.float32, caching="unchanged")
    source_shape = tuple(int(value) for value in image.shape)
    spacing_xyz = tuple(float(value) for value in image.header.get_zooms()[:3])
    target_shape = tuple(int(value) for value in cache_meta["output_shape_dhw"][::-1])
    expected_shape = output_shape_at_spacing(source_shape, spacing_xyz, 2.0)
    if target_shape != expected_shape or not np.isfinite(source).all():
        raise ValueError("NCCT geometry or cache target grid failed validation")

    cpu_source = np.asarray(source, dtype=np.float32).copy()
    gpu_source = np.asarray(source, dtype=np.float32).copy()
    del source
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    started = time.monotonic()
    cpu_result = resample_volume_cpu(cpu_source, target_shape)
    cpu_seconds = time.monotonic() - started

    started = time.monotonic()
    gpu_result = resample_volume_gpu(gpu_source, target_shape, device)
    torch.cuda.synchronize(device)
    gpu_seconds = time.monotonic() - started

    difference = np.abs(cpu_result - gpu_result)
    maximum = float(difference.max(initial=0.0))
    mean = float(difference.mean(dtype=np.float64))
    result = {
        "status": "PASS" if maximum <= 1.5 and mean <= 0.10 and gpu_seconds < cpu_seconds else "REVIEW",
        "source_sha256": __import__("hashlib").sha256(source_path.read_bytes()).hexdigest(),
        "cache_grid_metadata_sha256": __import__("hashlib").sha256(
            (CACHE / "train" / f"{case_id}.json").read_bytes()).hexdigest(),
        "source_shape_xyz": list(source_shape),
        "source_spacing_xyz_mm": list(spacing_xyz),
        "target_shape_xyz": list(target_shape),
        "cpu_seconds": cpu_seconds,
        "ppu_seconds": gpu_seconds,
        "speedup": cpu_seconds / gpu_seconds if gpu_seconds else None,
        "max_abs_difference_hu": maximum,
        "mean_abs_difference_hu": mean,
        "rmse_difference_hu": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "guard": {"max_abs_difference_hu": 1.5, "mean_abs_difference_hu": 0.10},
        "ppu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "grid_semantics": "RAS, same 2 mm output shape, Gaussian anti-alias filter, trilinear zoom aligned at voxel centers",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
