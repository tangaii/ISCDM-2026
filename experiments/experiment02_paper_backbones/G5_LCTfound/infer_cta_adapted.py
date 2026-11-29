#!/usr/bin/env python3
"""Full validation inference for the LCTfound-ADAPTED paired adapter."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
COMMON_DIR = PROJECT_ROOT / "experiments" / "experiment02_paper_backbones" / "common"
SOURCE_DIR = EXP_DIR / "source"
WEIGHT_DIR = EXP_DIR / "weights" / "pretrained" / "ddpm-lung-256-big-3" / "unet"
sys.path.insert(0, str(SOURCE_DIR))
sys.path.insert(0, str(COMMON_DIR))
os.environ.setdefault("LCTFOUND_PRETRAIN_PATH", str(WEIGHT_DIR))
from image_enhancement.patch_cold_diffusion import Network  # noqa: E402
from data import load_pair, read_cases  # noqa: E402
from metrics import generation_metrics  # noqa: E402
from train_cta_adapted import HU_HIGH, HU_LOW, denormalize, normalize  # noqa: E402


def resize_batch(batch: np.ndarray, size: int) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(batch)).float()
    if tensor.shape[-1] != size or tensor.shape[-2] != size:
        tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    return tensor


@torch.inference_mode()
def predict_volume(model, plain: np.ndarray, device: torch.device, image_size: int, z_stride: int, batch_size: int) -> np.ndarray:
    norm = normalize(plain)
    depth = norm.shape[2]
    indices = list(range(0, depth, max(1, z_stride)))
    if indices[-1] != depth - 1:
        indices.append(depth - 1)
    outputs = []
    prompt = None
    for start in range(0, len(indices), batch_size):
        current = indices[start:start + batch_size]
        x_list = []
        y_list = []
        for z in current:
            z0 = max(0, z - 1)
            z2 = min(depth - 1, z + 1)
            x_list.append(np.stack([norm[:, :, z0], norm[:, :, z], norm[:, :, z2]], axis=0))
            y_list.append(norm[:, :, z][None])
        x = resize_batch(np.stack(x_list), image_size).to(device)
        y = resize_batch(np.stack(y_list), image_size).to(device)
        prompt = torch.zeros((x.shape[0], 1, 768), device=device, dtype=x.dtype)
        t = torch.zeros((x.shape[0],), device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(x, t, y, y, adjust=True, prompt_emb=prompt)
        pred = F.interpolate(pred.float(), size=(plain.shape[0], plain.shape[1]), mode="bilinear", align_corners=False)
        outputs.append(pred[:, 0].cpu().numpy())
    sampled = np.concatenate(outputs, axis=0)
    sampled = np.asarray(sampled, dtype=np.float32)
    # Interpolate only along z between synthesized planes to recover a complete
    # volume without retaining patient-level output files.
    prediction = np.empty((plain.shape[0], plain.shape[1], depth), dtype=np.float32)
    for z in range(depth):
        upper = int(np.searchsorted(indices, z, side="right"))
        if upper == 0:
            plane = sampled[0]
        elif upper == len(indices):
            plane = sampled[-1]
        else:
            lower = upper - 1
            fraction = (z - indices[lower]) / (indices[upper] - indices[lower])
            plane = sampled[lower] * (1.0 - fraction) + sampled[upper] * fraction
        prediction[:, :, z] = plane
    return denormalize(prediction)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=EXP_DIR / "formal_run" / "best.pt")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--z-stride", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=EXP_DIR / "formal_run" / "generation_metrics")
    parser.add_argument("--case-start", type=int, default=0)
    parser.add_argument("--case-end", type=int, default=None)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Network(in_channels=3, out_channels=1, context=True).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    all_cases = read_cases(("val",))
    case_start = max(0, args.case_start)
    case_end = len(all_cases) if args.case_end is None else min(len(all_cases), args.case_end)
    if case_start >= case_end:
        raise ValueError(f"empty validation slice [{case_start}, {case_end})")
    cases = all_cases[case_start:case_end]
    rows = []
    for index, case in enumerate(cases, start=case_start + 1):
        reference, canonical, plain, target = load_pair(case)
        prediction = predict_volume(model, plain, device, args.image_size, args.z_stride, args.batch_size)
        metrics = generation_metrics(prediction, target)
        rows.append({"id": case.case_id, "label": case.label, **metrics})
        print(f"{index}/40 {case.case_id} MAE={metrics['mae_hu']:.4f} PSNR={metrics['psnr_db']:.4f} SSIM={metrics['ssim_local_3d']:.6f}", flush=True)
    numeric = ("mae_hu", "psnr_db", "ssim_local_3d")
    with (args.out / "per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "COMPLETE",
        "method": "LCTfound-ADAPTED",
        "checkpoint": str(args.checkpoint),
        "best_epoch": int(state.get("best_epoch", state.get("epoch", -1))),
        "device": str(device),
        "val_cases": len(rows),
        "case_range": [case_start, case_end],
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in numeric},
        "elapsed_seconds": time.time() - started,
        "protocol": {
            "voxel_space": "canonical RAS patient-space volume, in-plane resize for model and z-stride interpolation back to complete volume",
            "intensity": f"common metrics clip both volumes to [-1000, 3000] HU; model normalization [{HU_LOW}, {HU_HIGH}] HU",
            "ssim": "common metrics local 3-D SSIM with 7x7x7 window",
            "roi": "not reported because no verified aortic ROI masks are supplied for all cases",
            "test_input": "NCCT only; paired CTA target used only by metric evaluator",
        },
        "per_case_csv": str(args.out / "per_case.csv"),
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
