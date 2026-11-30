#!/usr/bin/env python3
"""Registered G2-C CTA-GAN refinement candidate for Experiment 04.

The upstream generator, discriminator, registration network, and spatial
transformer are retained. G2-C adds one small registered edge-consistency
term to the audited G2-B objective.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
E03_CODE = PROJECT_ROOT / "experiments/experiment03_aorta_generalization/code"
if str(E03_CODE) not in sys.path:
    sys.path.insert(0, str(E03_CODE))
VENDOR_DIR = E03_CODE / "vendor_ctagan"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from Model.HdGan import Discriminator, Generator  # noqa: E402
from trainer.reg import Reg  # noqa: E402
from trainer.transformer import Transformer_2D  # noqa: E402
from common_utils import physical_device_record, write_json  # noqa: E402


HU_LOW = -1024.0
HU_HIGH = 3071.0
E02_CHECKPOINT = PROJECT_ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/formal_run/checkpoints/best.pt"


def norm_hu(x: np.ndarray) -> np.ndarray:
    return np.clip((x.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denorm_hu(x: torch.Tensor) -> torch.Tensor:
    return (torch.clamp(x, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def smoothness_loss(flow: torch.Tensor) -> torch.Tensor:
    dy = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
    dx = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])
    return torch.mean(dx * dx) + torch.mean(dy * dy)


def edge_structure_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Small 2-D gradient consistency penalty in normalized HU space."""
    pred_dx = prediction[:, :, :, 1:] - prediction[:, :, :, :-1]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    pred_dy = prediction[:, :, 1:, :] - prediction[:, :, :-1, :]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def locate_cases(split: str) -> list[dict[str, object]]:
    table = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    table = table[table["split"].eq(split)].copy()
    plain_dir = PROJECT_ROOT / "训练验证" / split / "plain"
    enhance_dir = PROJECT_ROOT / "训练验证" / split / "enhance"
    cases = []
    for row in table.itertuples(index=False):
        cases.append({
            "id": str(row.id),
            "label": int(row.label),
            "plain": plain_dir / f"{row.id}_plain_0000.nii.gz",
            "enhance": enhance_dir / f"{row.id}_enhance.nii.gz",
        })
    return cases


class SliceDataset(Dataset):
    def __init__(self, cases: list[dict[str, object]], image_size: int, slice_step: int, augment: bool, seed: int):
        self.image_size = image_size
        self.augment = augment
        self.rng = random.Random(seed)
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        started = time.time()
        for case_index, case in enumerate(cases, start=1):
            plain_image = nib.load(str(case["plain"]), mmap=True)
            target_image = nib.load(str(case["enhance"]), mmap=True)
            if plain_image.shape != target_image.shape or not np.allclose(plain_image.affine, target_image.affine, atol=1e-4):
                raise ValueError(f"paired geometry mismatch for {case['id']}")
            plain = np.asarray(plain_image.get_fdata(dtype=np.float32, caching="unchanged"))
            target = np.asarray(target_image.get_fdata(dtype=np.float32, caching="unchanged"))
            depth = plain.shape[2]
            slices = list(range(0, depth, max(1, slice_step)))
            if slices[-1] != depth - 1:
                slices.append(depth - 1)
            for z in slices:
                self.samples.append((norm_hu(plain[:, :, z]).astype(np.float16), norm_hu(target[:, :, z]).astype(np.float16)))
            del plain, target
            if case_index == 1 or case_index % 20 == 0 or case_index == len(cases):
                rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
                print(f"slice-cache {case_index}/{len(cases)} cases, {len(self.samples)} slices, max_rss={rss_gib:.1f} GiB, elapsed={time.time() - started:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        plain, target = self.samples[item]
        x = torch.from_numpy(np.ascontiguousarray(plain)).float()[None, None]
        y = torch.from_numpy(np.ascontiguousarray(target)).float()[None, None]
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            y = F.interpolate(y, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = x[0]
        y = y[0]
        if self.augment:
            if self.rng.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[1])
            if self.rng.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
        return x, y


def load_state(generator: nn.Module, registration: nn.Module, discriminator: nn.Module, checkpoint: Path) -> None:
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    generator.load_state_dict(state["generator"], strict=True)
    registration.load_state_dict(state["registration"], strict=True)
    discriminator.load_state_dict(state["discriminator"], strict=True)


def focus_l1_loss(prediction: torch.Tensor, target: torch.Tensor, source: torch.Tensor, lambda_focus: float) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        source_hu = denorm_hu(source)
        target_hu = denorm_hu(target)
        delta_hu = torch.clamp(torch.abs(target_hu - source_hu), 0.0, 320.0)
        tissue = ((source_hu > -900.0) | (target_hu > -900.0)).to(prediction.dtype)
        weights = 1.0 + lambda_focus * torch.clamp((delta_hu - 40.0) / 160.0, 0.0, 1.0) * tissue
    absolute_error = torch.abs(prediction - target)
    weighted = (weights * absolute_error).sum() / weights.sum().clamp_min(1.0)
    return weighted, weights.detach()


def autocast_context(device: torch.device, enabled: bool):
    if enabled:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def evaluate_subset(generator: nn.Module, cases: list[dict[str, object]], device: torch.device, image_size: int, max_slices_per_case: int, amp: bool) -> dict[str, float]:
    generator.eval()
    absolute = 0.0
    squared = 0.0
    count = 0
    with torch.inference_mode():
        for case in cases:
            source = norm_hu(np.asarray(nib.load(str(case["plain"])).get_fdata(dtype=np.float32, caching="unchanged")))
            target = norm_hu(np.asarray(nib.load(str(case["enhance"])).get_fdata(dtype=np.float32, caching="unchanged")))
            depth = source.shape[2]
            indexes = np.linspace(0, depth - 1, min(depth, max_slices_per_case), dtype=int)
            for z in indexes:
                x = torch.from_numpy(np.ascontiguousarray(source[:, :, z]))[None, None].to(device)
                y = torch.from_numpy(np.ascontiguousarray(target[:, :, z]))[None, None]
                if image_size != x.shape[-1] or image_size != x.shape[-2]:
                    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
                    y = F.interpolate(y, size=(image_size, image_size), mode="bilinear", align_corners=False)
                with autocast_context(device, amp):
                    prediction = generator(x)
                difference = (prediction.float().cpu() - y).numpy()
                absolute += float(np.abs(difference).sum())
                squared += float(np.square(difference).sum())
                count += int(difference.size)
    mse = squared / max(count, 1)
    return {"slice_subset_mae_norm": absolute / max(count, 1), "slice_subset_psnr_norm": float(-10.0 * np.log10(max(mse, 1e-12))), "n_pixels": count}


def save_checkpoint(path: Path, generator: nn.Module, registration: nn.Module, discriminator: nn.Module, optimizer_g, optimizer_d, epoch: int, best: float, variant: str, config: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "best_val_l1": best,
        "variant": variant,
        "generator": generator.state_dict(),
        "registration": registration.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "config": config,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["G2-C"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--slice-step", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--lambda-direct", type=float, default=10.0)
    parser.add_argument("--lambda-focus", type=float, default=10.0)
    parser.add_argument("--focus-proxy-lambda", type=float, default=2.0)
    parser.add_argument("--lambda-edge", type=float, default=0.10)
    parser.add_argument("--amp", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs != 8:
        raise ValueError("G2 formal refinement is fixed at eight additional epochs")
    seed_everything(args.seed)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and args.amp != "off"
    if args.amp == "on" and not amp:
        raise RuntimeError("bf16 AMP was requested but is not supported on this device")
    out = EXP_DIR / "runs/G3_ctagan_refine" / args.variant
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    train_cases = locate_cases("train")
    val_cases = locate_cases("val")
    dataset = SliceDataset(train_cases, args.image_size, args.slice_step, augment=True, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True)
    generator = Generator(1, 1).to(device)
    discriminator = Discriminator(1).to(device)
    registration = Reg(args.image_size, args.image_size, 1, 1).to(device)
    spatial = Transformer_2D().to(device)
    optimizer_g = torch.optim.Adam(list(generator.parameters()) + list(registration.parameters()), lr=args.lr, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    config: dict[str, object] = {
        "status": "RUNNING",
        "variant": args.variant,
        "registered_candidate": "G2-C",
        "base_model": "official CTA-GAN HdGan Generator + Discriminator + Reg + Transformer_2D",
        "official_source_commit": "a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c",
        "init_checkpoint": str(E02_CHECKPOINT),
        "init_checkpoint_sha256": __import__("hashlib").sha256(E02_CHECKPOINT.read_bytes()).hexdigest(),
        "device": physical_device_record(device),
        "amp": {"requested": args.amp, "enabled": amp, "dtype": "bfloat16" if amp else "float32"},
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "slice_step": args.slice_step,
        "workers": args.workers,
        "learning_rate": args.lr,
        "seed": args.seed,
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "train_slices": len(dataset),
        "loss": {
            "registration_l1": 20.0,
            "smoothness": 10.0,
            "generator_adversarial": 1.0,
            "discriminator_lsgan": 1.0,
            "direct_l1": args.lambda_direct,
            "focus_weighted_l1": args.lambda_focus,
            "edge_structure_l1": args.lambda_edge,
            "edge_formula": "mean absolute error of x/y finite differences on normalized 2-D slices",
            "focus_proxy_formula": "w=1+2*clip((abs(CTA-NCCT)_HU-40)/160,0,1) on non-air proxy voxels, delta clipped at 320 HU",
        },
        "fair_initialization": "G2-A and G2-B both load the identical E02 best.pt; G2-B never loads G2-A output",
    }
    write_json(out / "config.json", config)
    log(f"PID={os.getpid()} device={physical_device_record(device)} amp={amp} slices={len(dataset)}")
    latest_path = out / "checkpoints/latest.pt"
    start_epoch = 1
    best_val = float("inf")
    if args.resume and latest_path.is_file():
        resume_state = torch.load(str(latest_path), map_location="cpu", weights_only=False)
        generator.load_state_dict(resume_state["generator"], strict=True)
        registration.load_state_dict(resume_state["registration"], strict=True)
        discriminator.load_state_dict(resume_state["discriminator"], strict=True)
        optimizer_g.load_state_dict(resume_state["optimizer_g"])
        optimizer_d.load_state_dict(resume_state["optimizer_d"])
        start_epoch = int(resume_state["epoch"]) + 1
        best_val = float(resume_state.get("best_val_l1", best_val))
        random.setstate(resume_state["rng_python"])
        np.random.set_state(resume_state["rng_numpy"])
        torch.set_rng_state(resume_state["rng_torch"])
        if resume_state.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(resume_state["rng_cuda"])
        log(f"resuming from epoch {start_epoch} using {latest_path}")
    else:
        load_state(generator, registration, discriminator, E02_CHECKPOINT)
    wall_started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        generator.train()
        registration.train()
        discriminator.train()
        started = time.time()
        sums = {"g": 0.0, "d": 0.0, "reg": 0.0, "smooth": 0.0, "adv": 0.0, "direct": 0.0, "focus": 0.0, "edge": 0.0}
        count = 0
        for source, target in loader:
            source = source.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer_g.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                fake = generator(source)
                flow = registration(fake, target)
                warped = spatial(fake, flow)
                reg_loss = F.l1_loss(warped, target)
                smooth_loss = smoothness_loss(flow)
                predicted_fake_for_generator = discriminator(fake)
                adv_loss = F.mse_loss(predicted_fake_for_generator, torch.ones_like(predicted_fake_for_generator))
                direct_loss = F.l1_loss(fake, target)
                focus_loss, weights = focus_l1_loss(fake, target, source, args.focus_proxy_lambda)
                focus_mean_weight = weights.mean()
                edge_loss = edge_structure_loss(fake, target)
                g_loss = 20.0 * reg_loss + 10.0 * smooth_loss + adv_loss + args.lambda_direct * direct_loss + args.lambda_focus * focus_loss + args.lambda_edge * edge_loss
            g_loss.backward()
            optimizer_g.step()

            optimizer_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_for_d = generator(source)
            with autocast_context(device, amp):
                predicted_fake = discriminator(fake_for_d)
                predicted_real = discriminator(target)
                d_loss = 0.5 * (F.mse_loss(predicted_fake, torch.zeros_like(predicted_fake)) + F.mse_loss(predicted_real, torch.ones_like(predicted_real)))
            d_loss.backward()
            optimizer_d.step()
            batch_n = int(source.shape[0])
            count += batch_n
            for key, value in {"g": g_loss, "d": d_loss, "reg": reg_loss, "smooth": smooth_loss, "adv": adv_loss, "direct": direct_loss, "focus": focus_loss, "edge": edge_loss}.items():
                sums[key] += float(value.detach().float().cpu()) * batch_n
            sums["focus"] += 0.0 * float(focus_mean_weight.detach().float().cpu())
        validation = evaluate_subset(generator, val_cases, device, args.image_size, max_slices_per_case=8, amp=amp)
        record = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": {key: value / max(count, 1) for key, value in sums.items()},
            "validation_slice_subset": validation,
            "outer_full_volume_selection": False,
        }
        with (out / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        log(json.dumps(record))
        save_checkpoint(out / "checkpoints/latest.pt", generator, registration, discriminator, optimizer_g, optimizer_d, epoch, best_val, args.variant, config)
        if epoch == 2:
            save_checkpoint(out / "checkpoints/fixed_epoch2.pt", generator, registration, discriminator, optimizer_g, optimizer_d, epoch, best_val, args.variant, config)
        if validation["slice_subset_mae_norm"] < best_val:
            best_val = validation["slice_subset_mae_norm"]
            save_checkpoint(out / "checkpoints/best_slice.pt", generator, registration, discriminator, optimizer_g, optimizer_d, epoch, best_val, args.variant, config)
    completed_epoch = args.epochs
    save_checkpoint(out / "checkpoints/final.pt", generator, registration, discriminator, optimizer_g, optimizer_d, completed_epoch, best_val, args.variant, config)
    config.update({"status": "COMPLETE", "completed_epoch": completed_epoch, "best_slice_subset_mae_norm": best_val, "elapsed_wall_sec": time.time() - wall_started})
    write_json(out / "config.json", config)
    log(f"completed {args.variant}; best slice subset MAE norm={best_val:.6f}")


if __name__ == "__main__":
    main()
