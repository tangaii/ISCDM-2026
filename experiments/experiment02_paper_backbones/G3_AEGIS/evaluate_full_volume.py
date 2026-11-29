#!/usr/bin/env python3
"""Formal 40-case AEGIS validation on paired NIfTI volumes.

This adapter keeps the official CADE sampler and MMF 3-D fusion path.  It
loads the project fine-tuned ControlNet, reconstructs three full-resolution
views in memory for one case, scores the fused CTA immediately, and discards
the patient-level prediction before moving on to the next case.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENDOR = ROOT / "vendor"
COMMON = ROOT.parent / "common"
sys.path[:0] = [str(SOURCE), str(VENDOR), str(COMMON)]
os.environ.setdefault("AEGIS_CLIP_PATH", str(ROOT / "weights" / "clip-vit-large-patch14"))

from cldm.ddim_hacked import DDIMSampler  # noqa: E402
from cldm.model import create_model, load_state_dict  # noqa: E402
from data import load_pair, read_cases, save_canonical_prediction  # noqa: E402
from metrics import generation_metrics  # noqa: E402
from MMF_UNet.unet3d.model import get_model  # noqa: E402


CONFIG = SOURCE / "CADE_utils" / "z2_my_cldm_v15.yaml"
OFFICIAL_CKPT = ROOT / "weights" / "CADE.ckpt"
MMF_CKPT = ROOT / "weights" / "MMF_16_32_64_128.pth"


def normalize_hu(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.clip(values + 1024.0, 0.0, 2048.0) / 2048.0


def normalization_offset(values: np.ndarray) -> float:
    """Return the offset used by the adapter's exact training normalization."""
    return 1024.0


def denormalize_hu(values: np.ndarray, offset: float) -> np.ndarray:
    # Keep the inverse of normalize_hu exact. The shared scorer clips to its
    # common [-1000,3000] HU range after this reconstruction.
    return np.asarray(values, dtype=np.float32) * 2048.0 - offset


def load_cade(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    model = create_model(str(CONFIG)).to(device)
    official_state = load_state_dict(str(OFFICIAL_CKPT), location="cpu")
    missing, unexpected = model.load_state_dict(official_state, strict=False)
    expected_unexpected = {"cond_stage_model.transformer.text_model.embeddings.position_ids"}
    if missing or set(unexpected) != expected_unexpected:
        raise RuntimeError(f"unexpected official CADE mismatch: missing={missing}, unexpected={unexpected}")
    del official_state
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "control_model" not in state:
        raise KeyError(f"project checkpoint has no control_model state: {checkpoint}")
    model.control_model.load_state_dict(state["control_model"], strict=True)
    model.control_scales = [1.0] * 13
    model.eval()
    return model


def load_mmf(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    config = {
        "name": "UNet3D",
        "in_channels": 3,
        "out_channels": 1,
        "layer_order": "gcr",
        "f_maps": [16, 32, 64, 128],
        "num_groups": 8,
        "is_segmentation": False,
    }
    model = get_model(config)
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {key[7:] if key.startswith("module.") else key: value for key, value in raw.items()}
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"MMF strict load returned missing={missing}, unexpected={unexpected}")
    return model.to(device).eval()


@torch.inference_mode()
def cade_view(
    volume_dhw: np.ndarray,
    prompt: str,
    model: torch.nn.Module,
    sampler: DDIMSampler,
    device: torch.device,
    batch_size: int,
    ddim_steps: int,
    guidance_scale: float,
) -> np.ndarray:
    """Generate one view's contrast map with the official CADE sampler."""
    outputs: list[np.ndarray] = []
    original_hw = tuple(int(x) for x in volume_dhw.shape[1:])
    model.control_scales = [1.0] * 13
    for start in range(0, volume_dhw.shape[0], batch_size):
        raw_batch = np.asarray(volume_dhw[start : start + batch_size], dtype=np.float32)
        # The project adapter follows the authors' 512x512 slice contract.
        # Preserve the upper-left crop/padding used by the training dataset,
        # then restore each view to its original in-plane shape below.
        batch = np.zeros((raw_batch.shape[0], 512, 512), dtype=np.float32)
        copy_h = min(raw_batch.shape[1], 512)
        copy_w = min(raw_batch.shape[2], 512)
        batch[:, :copy_h, :copy_w] = raw_batch[:, :copy_h, :copy_w]
        batch = np.ascontiguousarray(batch)
        source = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
        control = source[:, None].repeat(1, 3, 1, 1)
        context = model.get_learned_conditioning([prompt] * len(batch))
        cond = {"c_concat": [control], "c_crossattn": [context]}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            samples, _ = sampler.sample(
                S=ddim_steps,
                batch_size=len(batch),
                shape=(4, 64, 64),
                conditioning=cond,
                verbose=False,
                eta=0.0,
                unconditional_guidance_scale=guidance_scale,
                unconditional_conditioning=None,
            )
            decoded = model.decode_first_stage(samples).mean(dim=1, keepdim=True)
            decoded = F.interpolate(decoded, size=(512, 512), mode="bilinear", align_corners=False)
            if original_hw != (512, 512):
                decoded = F.interpolate(decoded, size=original_hw, mode="bilinear", align_corners=False)
        outputs.append(decoded[:, 0].float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def predict_case(
    model: torch.nn.Module,
    mmf: torch.nn.Module,
    sampler: DDIMSampler,
    plain_xyz: np.ndarray,
    device: torch.device,
    batch_size: int,
    ddim_steps: int,
    guidance_scale: float,
    mmf_patch_depth: int,
    mmf_stride_depth: int,
) -> np.ndarray:
    # Training uses [canonical X,Y,Z] -> [D,H,W]. Preserve that exact layout.
    source_offset = normalization_offset(plain_xyz)
    source_dhw = np.transpose(normalize_hu(plain_xyz), (2, 1, 0))
    transverse = cade_view(source_dhw, "transverse plane", model, sampler, device, batch_size, ddim_steps, guidance_scale)
    coronal_dhw = np.transpose(source_dhw, (1, 0, 2))
    coronal = np.transpose(
        cade_view(coronal_dhw, "coronal plane", model, sampler, device, batch_size, ddim_steps, guidance_scale),
        (1, 0, 2),
    )
    sagittal_dhw = np.transpose(source_dhw, (2, 0, 1))
    sagittal = np.transpose(
        cade_view(sagittal_dhw, "sagittal plane", model, sampler, device, batch_size, ddim_steps, guidance_scale),
        (1, 2, 0),
    )
    views = np.stack((transverse, sagittal, coronal), axis=0).astype(np.float32)
    contrast_dhw = mmf_sliding_window(
        mmf,
        views,
        device,
        patch_depth=mmf_patch_depth,
        stride_depth=mmf_stride_depth,
    )
    contrast_xyz = np.transpose(contrast_dhw, (2, 1, 0))
    source_xyz = np.transpose(source_dhw, (2, 1, 0))
    return denormalize_hu(source_xyz + contrast_xyz, source_offset)


@torch.inference_mode()
def mmf_sliding_window(
    mmf: torch.nn.Module,
    views: np.ndarray,
    device: torch.device,
    patch_depth: int,
    stride_depth: int,
) -> np.ndarray:
    """Apply the official MMF 3-D refiner without allocating a whole volume.

    The authors' inference code uses a sliding window for the 3-D fusion
    network.  The project volumes are 512x512 in-plane, so each window keeps
    the complete in-plane field and slides only along the depth axis.
    """
    if views.ndim != 4 or views.shape[0] != 3:
        raise ValueError(f"expected views shaped (3,D,H,W), got {views.shape}")
    if patch_depth < 1 or stride_depth < 1:
        raise ValueError("MMF patch and stride must be positive")
    _, depth, height, width = views.shape
    patch_depth = min(patch_depth, depth)
    starts = list(range(0, max(1, depth - patch_depth + 1), stride_depth))
    last_start = max(0, depth - patch_depth)
    if starts[-1] != last_start:
        starts.append(last_start)
    predictions = np.zeros((depth, height, width), dtype=np.float32)
    counts = np.zeros((depth, height, width), dtype=np.float32)
    for start in starts:
        end = min(depth, start + patch_depth)
        patch = views[:, start:end]
        actual_depth = patch.shape[1]
        if actual_depth < patch_depth:
            pad = np.zeros((3, patch_depth - actual_depth, height, width), dtype=np.float32)
            patch = np.concatenate((patch, pad), axis=1)
        tensor = torch.from_numpy(np.ascontiguousarray(patch[None])).to(device=device, dtype=torch.float32)
        output = mmf(tensor)[0, 0].float().cpu().numpy()
        output = output[:actual_depth]
        predictions[start:end] += output
        counts[start:end] += 1.0
        del tensor, output
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(counts == 0):
        raise RuntimeError("MMF sliding window left uncovered voxels")
    return predictions / counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "formal_run" / "best.pt")
    parser.add_argument("--mmf-checkpoint", type=Path, default=MMF_CKPT)
    parser.add_argument("--out", type=Path, default=ROOT / "formal_run" / "generation_metrics")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ddim-steps", type=int, default=10)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--mmf-patch-depth", type=int, default=128)
    parser.add_argument("--mmf-stride-depth", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-cases", type=int, help="run only the first N full volumes for throughput benchmarking")
    parser.add_argument("--case-offset", type=int, default=0, help="start index for a disjoint validation shard")
    parser.add_argument("--case-count", type=int, help="number of validation cases in this shard")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.ddim_steps < 1
        or args.mmf_patch_depth < 1
        or args.mmf_stride_depth < 1
        or (args.limit_cases is not None and args.limit_cases < 1)
        or args.case_offset < 0
        or (args.case_count is not None and args.case_count < 1)
    ):
        raise ValueError("batch-size, ddim-steps, MMF patch depth, and MMF stride must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cade = load_cade(args.checkpoint, device)
    sampler = DDIMSampler(cade)
    mmf = load_mmf(args.mmf_checkpoint, device)
    rows: list[dict[str, object]] = []
    cases = read_cases(("val",))
    if args.limit_cases is not None:
        cases = cases[: args.limit_cases]
    cases = cases[args.case_offset : args.case_offset + args.case_count if args.case_count is not None else None]
    if not cases:
        raise ValueError("the requested validation shard contains no cases")
    for index, case in enumerate(cases, start=1):
        case_start = time.time()
        reference, _, plain, target = load_pair(case)
        prediction = predict_case(
            cade,
            mmf,
            sampler,
            plain,
            device,
            args.batch_size,
            args.ddim_steps,
            args.guidance_scale,
            args.mmf_patch_depth,
            args.mmf_stride_depth,
        )
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError(f"invalid prediction for {case.case_id}: shape={prediction.shape}, target={target.shape}")
        metrics = generation_metrics(prediction, target)
        row = {"id": case.case_id, "label": case.label, **metrics, "elapsed_sec": time.time() - case_start}
        rows.append(row)
        if args.save_predictions:
            save_canonical_prediction(reference, prediction, args.out / "predictions" / f"{case.case_id}.nii.gz")
        print(
            f"{index}/{len(cases)} {case.case_id} MAE={metrics['mae_hu']:.4f} "
            f"PSNR={metrics['psnr_db']:.4f} SSIM={metrics['ssim_local_3d']:.6f} "
            f"elapsed={row['elapsed_sec']:.1f}s",
            flush=True,
        )
        del reference, plain, target, prediction
        if device.type == "cuda":
            torch.cuda.empty_cache()
    numeric = ("mae_hu", "psnr_db", "ssim_local_3d")
    with (args.out / "per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checkpoint_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    payload = {
        "status": "COMPLETE" if len(rows) == 40 and args.case_offset == 0 else "PARTIAL",
        "paper_model": "AEGIS official CADE + MMF",
        "checkpoint": str(args.checkpoint),
        "mmf_checkpoint": str(args.mmf_checkpoint),
        "checkpoint_epoch": int(checkpoint_state.get("epoch", -1)),
        "checkpoint_best_epoch": int(checkpoint_state.get("best_epoch", -1)),
        "device": str(device),
        "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES", "not recorded"),
        "batch_size": args.batch_size,
        "ddim_steps": args.ddim_steps,
        "guidance_scale": args.guidance_scale,
        "mmf_patch_depth": args.mmf_patch_depth,
        "mmf_stride_depth": args.mmf_stride_depth,
        "seed": args.seed,
        "val_cases": len(rows),
        "validation_scope": "complete 40-case validation" if len(rows) == 40 and args.case_offset == 0 else "full-resolution validation shard or throughput benchmark",
        "case_offset": args.case_offset,
        "case_count": args.case_count if args.case_count is not None else len(rows),
        "training_time_sec": None,
        "inference_time_sec": time.time() - started,
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in numeric},
        "protocol": {
            "voxel_space": "canonical RAS patient-space volume, no output resampling",
            "input": "NCCT only for inference; paired CTA used only by the scoring loop",
            "normalization": "HU clipped to [0,2048] after -1024 offset, matching the adapter training path",
            "ssim": "common metrics local 3-D SSIM with 7x7x7 window",
            "roi": "not reported because no verified aortic ROI masks are supplied for all cases",
        },
        "per_case_csv": str(args.out / "per_case.csv"),
    }
    (args.out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
