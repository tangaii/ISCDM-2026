#!/usr/bin/env python3
"""Evaluate the official CTA-GAN generator on all 40 validation volumes.

Predictions are accumulated in memory and scored in canonical patient space. No
patient-level prediction volumes are retained after the metrics are written.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
SOURCE_DIR = EXP_DIR / "source"
COMMON_DIR = PROJECT_ROOT / "experiments" / "experiment02_paper_backbones" / "common"
sys.path.insert(0, str(SOURCE_DIR))
sys.path.insert(0, str(COMMON_DIR))

from Model.HdGan import Generator  # noqa: E402
from data import load_pair, read_cases  # noqa: E402
from metrics import generation_metrics  # noqa: E402


HU_LOW = -1024.0
HU_HIGH = 3071.0


def normalize(volume: np.ndarray) -> np.ndarray:
    return np.clip((volume.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(volume: np.ndarray) -> np.ndarray:
    return (np.clip(volume, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


@torch.inference_mode()
def predict_volume(generator: torch.nn.Module, volume_xyz: np.ndarray, device: torch.device, batch_size: int, image_size: int) -> np.ndarray:
    """Run every canonical axial slice and restore the original in-plane shape."""
    slices = []
    for z in range(volume_xyz.shape[2]):
        plane = torch.from_numpy(np.ascontiguousarray(normalize(volume_xyz[:, :, z]))).unsqueeze(0).unsqueeze(0)
        if plane.shape[-1] != image_size or plane.shape[-2] != image_size:
            plane = F.interpolate(plane, size=(image_size, image_size), mode="bilinear", align_corners=False)
        slices.append(plane)
    outputs = []
    for start in range(0, len(slices), batch_size):
        batch = torch.cat(slices[start:start + batch_size], dim=0).to(device)
        prediction = generator(batch).float().cpu()
        if prediction.shape[-2] != volume_xyz.shape[0] or prediction.shape[-1] != volume_xyz.shape[1]:
            prediction = F.interpolate(prediction, size=(volume_xyz.shape[0], volume_xyz.shape[1]), mode="bilinear", align_corners=False)
        outputs.append(prediction[:, 0].numpy())
    # [z, x, y] -> canonical [x, y, z]
    return denormalize(np.transpose(np.concatenate(outputs, axis=0), (1, 2, 0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=EXP_DIR / "formal_run" / "checkpoints" / "best.pt")
    parser.add_argument("--out", type=Path, default=EXP_DIR / "formal_run" / "generation_metrics")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    generator = Generator(1, 1).to(device)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()

    rows = []
    for index, case in enumerate(read_cases(("val",)), start=1):
        reference, canonical, plain, target = load_pair(case)
        prediction = predict_volume(generator, plain, device, max(1, args.batch_size), args.image_size)
        metrics = generation_metrics(prediction, target)
        rows.append({"id": case.case_id, "label": case.label, **metrics})
        print(f"{index}/40 {case.case_id} MAE={metrics['mae_hu']:.4f} PSNR={metrics['psnr_db']:.4f} SSIM={metrics['ssim_local_3d']:.6f}", flush=True)

    numeric = ("mae_hu", "psnr_db", "ssim_local_3d")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "COMPLETE",
        "paper_model": "CTA-GAN official HdGan Generator",
        "checkpoint": str(args.checkpoint),
        "best_epoch": int(state.get("epoch", -1)),
        "device": str(device),
        "val_cases": len(rows),
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in numeric},
        "protocol": {
            "voxel_space": "canonical RAS patient-space volume, no output resampling beyond in-plane model resize",
            "intensity": "common metrics clip both volumes to [-1000, 3000] HU",
            "ssim": "common metrics local 3-D SSIM with 7x7x7 window",
            "roi": "not reported because no verified aortic ROI masks are supplied for all cases",
        },
        "per_case_csv": str(args.out / "per_case.csv"),
    }
    (args.out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
