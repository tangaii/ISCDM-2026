"""Run full-volume G3-A inference and the shared 40-case generation metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiment import CACHE, RUNS, dev_cases, sha256, write_json
from evaluate_g1_madunet import generation_metrics_device, resize_to_shape
from g3_refinement import ResidualRefiner, predict_refined
from prepare import native
from train_g1_madunet import HIGH, LOW


def evaluate(checkpoint: Path, device_name: str, batch_size: int, stride: int) -> dict:
    cases = dev_cases()
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ResidualRefiner().to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    first_stage_dir = CACHE / "E07_G1_madunet_full_v2/plain"
    records = []
    started = time.monotonic()

    for index, case_id in enumerate(val_ids, 1):
        source = np.load(CACHE / "madunet_1p5/plain" / f"{case_id}.npy",
                         mmap_mode="r", allow_pickle=False)
        first_stage = np.load(first_stage_dir / f"{case_id}.npy",
                              mmap_mode="r", allow_pickle=False)
        if source.shape != first_stage.shape:
            raise ValueError(f"G3 full-volume input shapes differ for {case_id}")
        refined = predict_refined(model, source, first_stage, device, batch_size, stride)
        prediction_hu = refined * (HIGH - LOW) + LOW
        target = np.asarray(native(case_id, "enhance"), dtype=np.float32)
        prediction_native = resize_to_shape(prediction_hu, target.shape)
        z_spacing = float(cases[case_id]["plain"]["canonical_spacing_mm"][2])
        record = {"case_id": case_id, **generation_metrics_device(
            prediction_native, target, device, z_spacing)}
        records.append(record)
        if index % 5 == 0 or index == len(val_ids):
            print(f"G3-A val {index}/{len(val_ids)}", flush=True)

    aggregate = {
        key: float(np.mean([row[key] for row in records]))
        for key in ("mae_hu", "psnr_db", "ssim_local_3d", "z_gradient_mae_hu_per_mm")
    }
    result = {
        "status": "COMPLETE", "method": "G3-A 3D residual sCTA refinement",
        "source_idea": "2S-CEDiff-inspired two-stage structure refinement; original paper code not claimed",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "generator_sha256": state["config"]["generator_sha256"],
        "split": "fixed val40; train158 development protocol", "n": len(records),
        "evaluation": "canonical RAS, HU clipped [-1000,3000], PSNR range 4000, local 7x7x7 3D SSIM, equal case weighting",
        "inference_patch_dhw": [96, 96, 96], "inference_stride": stride,
        "inference_batch_size": batch_size, "aggregate": aggregate,
        "per_case": records, "device": device_name,
        "wall_seconds": time.monotonic() - started, "test_used": False,
    }
    output = RUNS / "G3_aorta_3d_refinement/G3-A"
    write_json(output / "val40_metrics.json", result)
    print(json.dumps(aggregate, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.device, args.batch_size, args.stride)


if __name__ == "__main__":
    main()
