#!/usr/bin/env python3
"""Train the released CTA-GAN generator on paired NIfTI volumes.

This keeps the upstream CTA-GAN Generator, Discriminator, registration U-Net,
and spatial transformer.  Only the input adapter is new.  The upstream data
loader expects DICOM files and imports every historical trainer at package
initialisation, which is unsuitable for the paired NIfTI challenge data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import resource
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path(__file__).resolve().parent
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from Model.HdGan import Discriminator, Generator  # noqa: E402
from trainer.reg import Reg  # noqa: E402
from trainer.transformer import Transformer_2D  # noqa: E402


HU_LOW = -1024.0
HU_HIGH = 3071.0


def norm_hu(x: np.ndarray) -> np.ndarray:
    return np.clip((x.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denorm_hu(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def smooothing_loss(y_pred: torch.Tensor) -> torch.Tensor:
    """The upstream CTA-GAN flow smoothness loss from trainer/utils.py."""
    dy = torch.abs(y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :])
    dx = torch.abs(y_pred[:, :, :, 1:] - y_pred[:, :, :, :-1])
    return torch.mean(dx * dx) + torch.mean(dy * dy)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def locate_cases(root: Path, split: str) -> list[dict]:
    """Pair files using selected_cases.csv and retain only train or val rows."""
    table = pd.read_csv(root / "selected_cases.csv")
    table = table[table["split"].eq(split)].copy()
    plain = {p.name.replace("_plain_0000.nii.gz", ""): p for p in (root / "训练验证" / split / "plain").glob("*.nii.gz")}
    enhance = {p.name.replace("_enhance.nii.gz", ""): p for p in (root / "训练验证" / split / "enhance").glob("*.nii.gz")}
    cases = []
    missing = []
    for row in table.itertuples(index=False):
        cid = str(row.id)
        if cid not in plain or cid not in enhance:
            missing.append(cid)
            continue
        cases.append({"id": cid, "label": int(row.label), "plain": plain[cid], "enhance": enhance[cid]})
    if missing:
        raise FileNotFoundError(f"Missing paired NIfTI files for {split}: {missing[:5]}")
    if len(cases) != len(table):
        raise RuntimeError(f"Expected {len(table)} {split} cases, paired {len(cases)}")
    return cases


class SliceDataset(Dataset):
    """A memory-backed subset of axial slices from paired training volumes."""

    def __init__(self, cases: list[dict], image_size: int, slice_step: int, augment: bool, preload: bool = True):
        self.image_size = int(image_size)
        self.augment = augment
        self.cases = cases
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.case_slice_count: dict[str, int] = {}
        # Read each compressed volume once, then retain only regularly sampled
        # axial planes. The full 160-pair dataset is ~150 GiB as float32, while
        # the sampled planes need only a few GiB of host RAM.
        load_started = time.time()
        for case_num, case in enumerate(cases, start=1):
            plain_img = nib.load(str(case["plain"]), mmap=True)
            target_img = nib.load(str(case["enhance"]), mmap=True)
            if plain_img.shape != target_img.shape:
                raise ValueError(f"Shape mismatch for {case['id']}: {plain_img.shape} vs {target_img.shape}")
            if not np.allclose(plain_img.affine, target_img.affine, atol=1e-4):
                raise ValueError(f"Affine mismatch for {case['id']}")
            plain = np.asarray(plain_img.get_fdata(dtype=np.float32, caching="unchanged"))
            target = np.asarray(target_img.get_fdata(dtype=np.float32, caching="unchanged"))
            depth = plain.shape[2]
            z_values = list(range(0, depth, max(1, slice_step)))
            if z_values[-1] != depth - 1:
                z_values.append(depth - 1)
            self.case_slice_count[case["id"]] = len(z_values)
            for z in z_values:
                self.samples.append((norm_hu(plain[:, :, z]).astype(np.float16), norm_hu(target[:, :, z]).astype(np.float16)))
            del plain, target
            if case_num == 1 or case_num % 10 == 0 or case_num == len(cases):
                rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
                print(f"slice-cache {case_num}/{len(cases)} cases, {len(self.samples)} slices, max_rss={rss_gib:.1f} GiB, elapsed={time.time() - load_started:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        p, q = self.samples[item]
        x = torch.from_numpy(np.ascontiguousarray(p)).float()[None, None]
        y = torch.from_numpy(np.ascontiguousarray(q)).float()[None, None]
        if self.image_size != x.shape[-1] or self.image_size != x.shape[-2]:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            y = F.interpolate(y, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = x[0]
        y = y[0]
        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[1])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
        return x, y


def load_official_generator(net: nn.Module, checkpoint: Path) -> None:
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected CTA-GAN checkpoint type: {type(state)}")
    net.load_state_dict(state, strict=True)


def evaluate_slice_subset(
    generator: nn.Module,
    cases: list[dict],
    device: torch.device,
    image_size: int,
    max_slices_per_case: int,
) -> dict:
    generator.eval()
    abs_sum = 0.0
    sq_sum = 0.0
    n = 0
    with torch.inference_mode():
        for case in cases:
            p = norm_hu(np.asarray(nib.load(str(case["plain"])).get_fdata(dtype=np.float32, caching="unchanged")))
            q = norm_hu(np.asarray(nib.load(str(case["enhance"])).get_fdata(dtype=np.float32, caching="unchanged")))
            depth = p.shape[2]
            zs = np.linspace(0, depth - 1, min(depth, max_slices_per_case), dtype=int)
            for z in zs:
                x = torch.from_numpy(np.ascontiguousarray(p[:, :, z]))[None, None].to(device)
                y = q[:, :, z]
                if image_size != x.shape[-1] or image_size != x.shape[-2]:
                    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
                    y_t = torch.from_numpy(y)[None, None]
                    y_t = F.interpolate(y_t, size=(image_size, image_size), mode="bilinear", align_corners=False)
                    y = y_t[0, 0].numpy()
                pred = generator(x)[0, 0].float().cpu().numpy()
                diff = pred - y
                abs_sum += float(np.abs(diff).sum())
                sq_sum += float((diff * diff).sum())
                n += int(diff.size)
    mse = sq_sum / max(n, 1)
    return {"slice_subset_mae_norm": abs_sum / max(n, 1), "slice_subset_psnr_norm": float(-10.0 * np.log10(max(mse, 1e-12))), "n_pixels": n}


def save_checkpoint(path: Path, generator: nn.Module, registration: nn.Module, discriminator: nn.Module, opt_g, opt_d, epoch: int, best: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "best_val_l1": best,
        "generator": generator.state_dict(),
        "registration": registration.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_g": opt_g.state_dict(),
        "optimizer_d": opt_d.state_dict(),
    }, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--slice-step", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-train-slices", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=0, help="Limit cases for a loader smoke check only")
    parser.add_argument("--max-val-cases", type=int, default=0, help="Limit validation cases for a loader smoke check only")
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    out = args.out
    ckpt_dir = out / "checkpoints"
    log_path = out / "train_log.jsonl"
    out.mkdir(parents=True, exist_ok=True)

    train_cases = locate_cases(args.root, "train")
    val_cases = locate_cases(args.root, "val")
    if args.max_cases > 0:
        train_cases = train_cases[:args.max_cases]
    if args.max_val_cases > 0:
        val_cases = val_cases[:args.max_val_cases]
    print(f"paired NIfTI cases train={len(train_cases)} val={len(val_cases)}; device={device}; input={args.image_size}x{args.image_size}", flush=True)
    dataset = SliceDataset(train_cases, args.image_size, args.slice_step, augment=True, preload=True)
    if args.max_train_slices > 0 and len(dataset.samples) > args.max_train_slices:
        rng = np.random.default_rng(args.seed)
        dataset.samples = [dataset.samples[i] for i in rng.choice(len(dataset.samples), args.max_train_slices, replace=False)]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True)

    generator = Generator(1, 1).to(device)
    discriminator = Discriminator(1).to(device)
    registration = Reg(args.image_size, args.image_size, 1, 1).to(device)
    spatial = Transformer_2D().to(device)
    official_init = SOURCE / "output/Hd/model/netG_A2B_45_32.6358_0.939.pth"
    if official_init.exists():
        load_official_generator(generator, official_init)
        init_source = str(official_init)
    else:
        init_source = "random_initialization_official_generator"

    opt_g = torch.optim.Adam(list(generator.parameters()) + list(registration.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    start_epoch = 1
    best_val = float("inf")
    if args.resume is not None and args.resume.exists():
        state = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        generator.load_state_dict(state["generator"])
        registration.load_state_dict(state["registration"])
        discriminator.load_state_dict(state["discriminator"])
        opt_g.load_state_dict(state["optimizer_g"])
        opt_d.load_state_dict(state["optimizer_d"])
        start_epoch = int(state["epoch"]) + 1
        best_val = float(state.get("best_val_l1", best_val))
        init_source = f"resume:{args.resume}"

    config = {
        "model": "official CTA-GAN HdGan Generator + Discriminator + Reg",
        "source_commit": (SOURCE / "../commit.txt").resolve().read_text().strip() if (SOURCE / "../commit.txt").resolve().exists() else "a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c",
        "init_checkpoint": init_source,
        "device": str(device),
        "epochs_requested": args.epochs,
        "image_size_train": args.image_size,
        "slice_step": args.slice_step,
        "batch_size": args.batch_size,
        "normalization": {"low_hu": HU_LOW, "high_hu": HU_HIGH},
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "train_slices": len(dataset),
        "seed": args.seed,
        "loss": {"registration_l1": 20.0, "smoothness": 10.0, "generator_adversarial": 1.0, "discriminator_lsgan": 1.0},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    for epoch in range(start_epoch, args.epochs + 1):
        generator.train()
        registration.train()
        discriminator.train()
        epoch_start = time.time()
        loss_sum = {"g": 0.0, "d": 0.0, "reg": 0.0, "smooth": 0.0, "adv": 0.0}
        count = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt_g.zero_grad(set_to_none=True)
            fake = generator(x)
            flow = registration(fake, y)
            warped = spatial(fake, flow)
            reg_loss = F.l1_loss(warped, y)
            smooth_loss = smooothing_loss(flow)
            pred_fake_for_g = discriminator(fake)
            adv_loss = F.mse_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
            g_loss = 20.0 * reg_loss + 10.0 * smooth_loss + adv_loss
            g_loss.backward()
            opt_g.step()

            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_d = generator(x)
            pred_fake = discriminator(fake_d)
            pred_real = discriminator(y)
            d_loss = 0.5 * (F.mse_loss(pred_fake, torch.zeros_like(pred_fake)) + F.mse_loss(pred_real, torch.ones_like(pred_real)))
            d_loss.backward()
            opt_d.step()

            b = x.shape[0]
            count += b
            loss_sum["g"] += float(g_loss.detach()) * b
            loss_sum["d"] += float(d_loss.detach()) * b
            loss_sum["reg"] += float(reg_loss.detach()) * b
            loss_sum["smooth"] += float(smooth_loss.detach()) * b
            loss_sum["adv"] += float(adv_loss.detach()) * b

        subset = evaluate_slice_subset(generator, val_cases, device, args.image_size, max_slices_per_case=8)
        val_l1 = float(subset["slice_subset_mae_norm"])
        elapsed = time.time() - epoch_start
        rec = {"epoch": epoch, "seconds": elapsed, "train": {k: v / max(count, 1) for k, v in loss_sum.items()}, "val": subset}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        save_checkpoint(ckpt_dir / "latest.pt", generator, registration, discriminator, opt_g, opt_d, epoch, best_val)
        if val_l1 < best_val:
            best_val = val_l1
            save_checkpoint(ckpt_dir / "best.pt", generator, registration, discriminator, opt_g, opt_d, epoch, best_val)
        print(json.dumps(rec), flush=True)

    config["best_val_slice_subset_mae_norm"] = best_val
    config["completed_epoch"] = args.epochs
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
