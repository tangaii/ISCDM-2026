#!/usr/bin/env python3
"""Compare frozen CTA-GAN inference at slice batch sizes 1 and 8."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from ctagan_core import EXP, Generator, predict_volume, sha256

PROJECT = EXP.parents[1]
CACHE = EXP / "runs/G2_madunet/cache"
CHECKPOINT = EXP / "runs/G1_baseline/ctagan_official_continuation/best.pt"
OUTPUT = EXP / "runs/G4_aorta_refinement/batch_equivalence"
EXCLUDED = {"CT202202080242", "CT202208040959"}


def selected_cases(split: str) -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in EXCLUDED)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--case-id")
    parser.add_argument("--compare-batch-size", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    case_id = args.case_id or selected_cases(args.split)[0]
    cache_path = CACHE / args.split / f"{case_id}.npy"
    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    if cache.ndim != 4 or cache.shape[0] != 2 or not np.isfinite(cache[0, :8]).all():
        raise ValueError(f"invalid cached volume {cache_path}")
    z_start = max(0, (cache.shape[0] - 8) // 2)
    # G2 cache layout is DHW and stores (clipped HU + 1000) / 4000.
    slab_dhw = np.asarray(cache[0, z_start:z_start + 8], dtype=np.float32)
    slab_hu_xyz = np.ascontiguousarray((slab_dhw * 4000.0 - 1000.0).transpose(2, 1, 0))
    del cache, slab_dhw

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = Generator(1, 1).to(device)
    model.load_state_dict(state.get("generator", state.get("state_dict", state)), strict=True)
    model.eval()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="batch_equiv_", dir=OUTPUT) as temporary:
        temporary_root = Path(temporary)
        timings = {}
        predictions = {}
        for batch_size in (1, args.compare_batch_size):
            started = time.monotonic()
            path = temporary_root / f"prediction_batch{batch_size}.npy"
            prediction = predict_volume(model, slab_hu_xyz, device, path,
                                        inference_batch_size=batch_size)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings[str(batch_size)] = time.monotonic() - started
            predictions[batch_size] = np.asarray(prediction, dtype=np.float32).copy()
            del prediction

    candidate_batch = args.compare_batch_size
    difference = np.abs(predictions[1] - predictions[candidate_batch])
    maximum = float(difference.max(initial=0.0))
    mean = float(difference.mean(dtype=np.float64))
    result = {
        "status": "PASS" if maximum <= 1.0 and mean <= 0.05 else "REVIEW",
        "split": args.split,
        "case_id": case_id,
        "slice_count": 8,
        "checkpoint_sha256": sha256(CHECKPOINT),
        "input_cache_sha256": sha256(cache_path),
        "comparison_batch_size": candidate_batch,
        "prediction_max_abs_difference_hu": maximum,
        "prediction_mean_abs_difference_hu": mean,
        "prediction_rmse_difference_hu": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "runtime_seconds_batch1": timings["1"],
        "runtime_seconds_candidate_batch": timings[str(candidate_batch)],
        "measured_speedup": timings["1"] / timings[str(candidate_batch)] if timings[str(candidate_batch)] else None,
        "comparison_guard": {"max_abs_difference_hu": 1.0, "mean_abs_difference_hu": 0.05},
        "model_eval": bool(not model.training),
        "inference_mode": True,
    }
    (OUTPUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
