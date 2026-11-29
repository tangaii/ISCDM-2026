#!/usr/bin/env python3
"""LCTfound-ADAPTED paired NCCT-to-CTA training entry point.

The checked LCTfound release contains the official conditional diffusion UNet
and its lung pretraining checkpoint, but no virtual-CTA paired-volume runner.
This adapter keeps that official Network and its adjustment modules, freezes
the pretrained denoising backbone, and learns the one-channel enhancement
head plus adjustment modules from paired NIfTI axial patches.  The adaptation
is deliberately named in all output metadata and is not presented as the
author's unreleased virtual-CTA implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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


HU_LOW = -1000.0
HU_HIGH = 3000.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize(x: np.ndarray) -> np.ndarray:
    return np.clip((x.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def resize_plane(plane: np.ndarray, size: int) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(plane)).float()[None, None]
    if tensor.shape[-1] != size or tensor.shape[-2] != size:
        tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    return tensor[0, 0]


class PairedSliceDataset(Dataset):
    def __init__(self, cases, image_size: int, slices_per_case: int, preload_workers: int = 4):
        self.cases = list(cases)
        self.image_size = image_size
        # Cache only the selected axial planes. Keeping complete 512x512xD
        # volumes for every case makes startup unnecessarily expensive and
        # consumes tens to hundreds of GB before the first optimizer step.
        self.samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        def sample_case(case):
            _, _, plain, target = load_pair(case)
            depth = plain.shape[2]
            if slices_per_case >= depth:
                indices = list(range(depth))
            else:
                indices = np.linspace(0, depth - 1, slices_per_case, dtype=np.int64).tolist()
            case_samples = []
            for z in indices:
                z = int(z)
                z0 = max(0, z - 1)
                z2 = min(depth - 1, z + 1)
                x = np.stack(
                    [normalize(plain[:, :, z0]), normalize(plain[:, :, z]), normalize(plain[:, :, z2])],
                    axis=0,
                )
                y = normalize(plain[:, :, z])[None]
                gt = normalize(target[:, :, z])[None]
                case_samples.append((x, y, gt))
            del plain, target
            return case_samples

        with ThreadPoolExecutor(max_workers=max(1, preload_workers)) as executor:
            for case_index, case_samples in enumerate(executor.map(sample_case, self.cases), start=1):
                self.samples.extend(case_samples)
                if case_index % 20 == 0 or case_index == len(self.cases):
                    print(f"dataset_cached={case_index}/{len(self.cases)}", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        x, y, gt = self.samples[index]
        x = torch.stack([resize_plane(item, self.image_size) for item in x])
        y = resize_plane(y[0], self.image_size).unsqueeze(0)
        gt = resize_plane(gt[0], self.image_size).unsqueeze(0)
        return {"x": x, "y": y, "gt": gt}


def configure_model(device: torch.device) -> Network:
    model = Network(in_channels=3, out_channels=1, context=True).to(device)
    # The official enhancement wrapper replaces the loaded 3-channel head.
    # Zero initialization makes the adapted model start at the NCCT residual
    # path while the newly learned modules acquire the CTA contrast mapping.
    torch.nn.init.zeros_(model.unet.conv_out.weight)
    torch.nn.init.zeros_(model.unet.conv_out.bias)
    train_prefixes = ("unet.conv_out", "unet.down_adjust_blocks", "unet.up_adjust_blocks", "unet.down_temb", "unet.up_temb")
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(train_prefixes)
    return model


def forward_adapted(model, batch, device, amp_dtype):
    x = batch["x"].to(device, non_blocking=True)
    y = batch["y"].to(device, non_blocking=True)
    gt = batch["gt"].to(device, non_blocking=True)
    # The official conditioning interface consumes a second paired image.
    # At test time both conditioning tensors are NCCT, so the adapted runner
    # uses the same NCCT slice in both slots and never requires CTA at inference.
    prompt = torch.zeros((x.shape[0], 1, 768), device=device, dtype=x.dtype)
    timesteps = torch.zeros((x.shape[0],), device=device, dtype=torch.long)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        prediction = model(x, timesteps, y, y, adjust=True, prompt_emb=prompt)
        loss = F.smooth_l1_loss(prediction, gt)
    return loss, prediction, gt


def evaluate_slice_loss(model, loader, device, amp_dtype):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            loss, _, _ = forward_adapted(model, batch, device, amp_dtype)
            total += float(loss.item()) * batch["x"].shape[0]
            count += batch["x"].shape[0]
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--preload-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--slices-per-case", type=int, default=8)
    parser.add_argument("--val-slices-per-case", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=EXP_DIR / "formal_run")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")
    started = time.time()

    train_cases = read_cases(("train",))
    val_cases = read_cases(("val",))
    train_data = PairedSliceDataset(train_cases, args.image_size, args.slices_per_case, args.preload_workers)
    val_data = PairedSliceDataset(val_cases, args.image_size, args.val_slices_per_case, args.preload_workers)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = configure_model(device)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    amp_dtype = torch.bfloat16
    start_epoch = 0
    best_val = float("inf")
    best_epoch = -1
    checkpoint = args.output / "latest.pt"
    best_checkpoint = args.output / "best.pt"
    if args.resume and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_val = float(state["best_val"])
        best_epoch = int(state.get("best_epoch", -1))

    log_path = args.output / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            train_total = 0.0
            train_count = 0
            epoch_start = time.time()
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss, _, _ = forward_adapted(model, batch, device, amp_dtype)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                train_total += float(loss.item()) * batch["x"].shape[0]
                train_count += batch["x"].shape[0]
            scheduler.step()
            val_loss = evaluate_slice_loss(model, val_loader, device, amp_dtype)
            record = {"epoch": epoch, "train_loss": train_total / max(train_count, 1), "val_loss": val_loss, "elapsed_seconds": time.time() - epoch_start}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch, "best_val": best_val, "best_epoch": best_epoch, "config": vars(args)}
            torch.save(state, checkpoint)
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                state["best_val"] = best_val
                state["best_epoch"] = best_epoch
                torch.save(state, best_checkpoint)

    result = {
        "status": "TRAINED",
        "method": "LCTfound-ADAPTED",
        "official_commit": (EXP_DIR / "commit.txt").read_text().strip(),
        "official_weight_path": str(WEIGHT_DIR / "diffusion_pytorch_model.safetensors"),
        "pretrained_backbone_loaded": True,
        "trainable_parameter_policy": "official UNet backbone frozen; conv_out and official adjustment/timestep modules fine-tuned",
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_slice_val_loss": best_val,
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "slices_per_case": args.slices_per_case,
        "checkpoint": str(best_checkpoint),
        "normalization_hu": [HU_LOW, HU_HIGH],
        "adaptation_note": "paired NIfTI train/val adapter and direct t=0 conditional enhancement objective added because official release has no virtual-CTA runner; no CTA is read during inference",
    }
    (args.output / "train_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
