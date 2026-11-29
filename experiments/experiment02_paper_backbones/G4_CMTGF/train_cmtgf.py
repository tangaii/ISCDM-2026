#!/usr/bin/env python3
"""CMTGF-ADAPTED training and validation entry point.

The networks in this file are imported directly from the official CMTGF
repository. The original 3D MTGA predicts two channels, a true/false-lumen
label volume and a CE-CT volume. This project has no lumen annotations, so the
unavailable lumen head and loss are removed. The official 3D U-Net generator,
PatchGAN discriminator, and ResNet-10 classifier trunks are retained. This is
recorded as CMTGF-ADAPTED in the report.

The source scans are whole-volume NIfTI images rather than the aorta crops
expected by the original pipeline. Canonical scans are resampled to 128^3 for
the official unet_128 implementation and restored to original NIfTI geometry
for final validation metrics. No test rows are read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
SOURCE_DIR = EXP_DIR / "source"
COMMON_DIR = PROJECT_ROOT / "experiments" / "experiment02_paper_backbones" / "common"
sys.path.insert(0, str(SOURCE_DIR))
sys.path.insert(0, str(COMMON_DIR))

from models import networks3d  # noqa: E402
from data import load_pair, read_cases, save_canonical_prediction  # noqa: E402
from metrics import binary_metrics, generation_metrics, youden_threshold  # noqa: E402


MODEL_SHAPE_DHW = (128, 128, 128)
PLAIN_CLIP_HU = (-1000.0, 3000.0)
CTA_CLIP_HU = (-1000.0, 3000.0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def volume_to_model(volume_xyz: np.ndarray, target_shape: tuple[int, int, int], clip: tuple[float, float]) -> np.ndarray:
    """Convert canonical X/Y/Z HU data to model D/H/W normalized float16."""
    volume_xyz = np.nan_to_num(volume_xyz.astype(np.float32, copy=False), nan=clip[0], posinf=clip[1], neginf=clip[0])
    volume_xyz = np.clip(volume_xyz, clip[0], clip[1])
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    factors = tuple(float(wanted) / float(current) for wanted, current in zip(target_shape, volume_dhw.shape))
    if any(abs(factor - 1.0) > 1e-5 for factor in factors):
        volume_dhw = zoom(volume_dhw, factors, order=1, mode="nearest", prefilter=False)
    if volume_dhw.shape != target_shape:
        raise RuntimeError(f"resampling produced {volume_dhw.shape}, expected {target_shape}")
    normalized = (volume_dhw - clip[0]) / (clip[1] - clip[0]) * 2.0 - 1.0
    return normalized.astype(np.float16, copy=False)


class CMTGFVolumeDataset(Dataset):
    def __init__(self, cases, training: bool, log, cache_dir: Path | None = None):
        self.cases = list(cases)
        self.training = training
        self.log = log
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.inputs: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.original_refs: list[nib.Nifti1Image] = []
        self.original_shapes: list[tuple[int, ...]] = []
        self.canonical_shapes: list[tuple[int, ...]] = []
        started = time.time()
        for index, case in enumerate(self.cases, start=1):
            cache_path = self.cache_dir / f"{case.case_id}.npz" if self.cache_dir is not None else None
            if cache_path is not None and cache_path.is_file():
                cached = np.load(cache_path, allow_pickle=False)
                source_model = np.asarray(cached["source"], dtype=np.float16)
                target_model = np.asarray(cached["target"], dtype=np.float16)
                canonical_shape = tuple(int(x) for x in cached["canonical_shape"])
                original_shape = tuple(int(x) for x in cached["original_shape"])
                # Keep only the small NIfTI header/reference object in memory.
                plain_ref = nib.load(str(case.plain_path))
            else:
                plain_ref, canonical_ref, plain, enhance = load_pair(case)
                source_model = volume_to_model(plain, MODEL_SHAPE_DHW, PLAIN_CLIP_HU)
                target_model = volume_to_model(enhance, MODEL_SHAPE_DHW, CTA_CLIP_HU)
                canonical_shape = tuple(int(x) for x in canonical_ref.shape[:3])
                original_shape = tuple(int(x) for x in plain_ref.shape[:3])
                if cache_path is not None:
                    np.savez(
                        cache_path,
                        source=source_model,
                        target=target_model,
                        canonical_shape=np.asarray(canonical_shape, dtype=np.int64),
                        original_shape=np.asarray(original_shape, dtype=np.int64),
                    )
            self.inputs.append(source_model)
            self.targets.append(target_model)
            self.original_refs.append(plain_ref)
            self.original_shapes.append(original_shape)
            self.canonical_shapes.append(canonical_shape)
            if index % 20 == 0 or index == len(self.cases):
                log(f"preprocessed {index}/{len(self.cases)} {case.split} cases")
        source = "cache" if self.cache_dir is not None and all((self.cache_dir / f"{case.case_id}.npz").is_file() for case in self.cases) else "NIfTI"
        log(f"preprocessing {len(self.cases)} {self.cases[0].split} cases from {source} took {time.time() - started:.1f}s")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int):
        source = self.inputs[index].astype(np.float32, copy=True)
        target = self.targets[index].astype(np.float32, copy=True)
        if self.training:
            # Spatial flips are applied to both modalities.  They preserve the
            # full-volume tensor size required by the official classifier.
            for axis in range(3):
                if random.random() < 0.5:
                    source = np.flip(source, axis=axis).copy()
                    target = np.flip(target, axis=axis).copy()
            if random.random() < 0.35:
                scale = random.uniform(0.95, 1.05)
                shift = random.uniform(-0.025, 0.025)
                source = np.clip(source * scale + shift, -1.0, 1.0)
        return (
            torch.from_numpy(np.ascontiguousarray(source)),
            torch.from_numpy(np.ascontiguousarray(target)),
            torch.tensor(self.cases[index].label, dtype=torch.long),
            self.cases[index].case_id,
        )


def build_networks(device: torch.device, ngf: int, ndf: int):
    # These constructors are the unmodified official CMTGF implementations.
    # unet_128, PatchGAN and ResNet-10 are all official CMTGF variants.
    # The one-channel generator head reflects the only available voxelwise
    # target, CTA. The classifier still receives [synthetic CTA, NCCT].
    net_g = networks3d.define_G(1, 1, ngf, "unet_128", "batch", False, "normal", 0.02, []).to(device)
    net_d = networks3d.define_D(2, ndf, "basic", 3, "batch", True, "normal", 0.02, []).to(device)
    net_c = networks3d.define_C(2, "B", 128, 128, 128, "resnet_10", True, []).to(device)
    return net_g, net_d, net_c


def cmtgf_step(net_g, net_d, net_c, optimizer_g, optimizer_d, optimizer_c, source, target, labels, lambda_l1, lambda_c):
    """One official MTGA update with the missing-lumen loss omitted."""
    fake = net_g(source)
    fake_pair = torch.cat((source, fake), dim=1)
    real_pair = torch.cat((source, target), dim=1)

    optimizer_d.zero_grad(set_to_none=True)
    pred_fake = net_d(fake_pair.detach())
    pred_real = net_d(real_pair)
    with torch.autocast(device_type=source.device.type, enabled=False):
        loss_d_fake = F.binary_cross_entropy(pred_fake.float(), torch.zeros_like(pred_fake, dtype=torch.float32))
        loss_d_real = F.binary_cross_entropy(pred_real.float(), torch.ones_like(pred_real, dtype=torch.float32))
    loss_d = 0.5 * (loss_d_fake + loss_d_real)
    loss_d.backward()
    optimizer_d.step()

    optimizer_c.zero_grad(set_to_none=True)
    classifier_input = torch.cat((fake.detach(), source), dim=1)
    logits_c = net_c(classifier_input)
    loss_c = F.cross_entropy(logits_c.float(), labels)
    loss_c.backward()
    optimizer_c.step()

    optimizer_g.zero_grad(set_to_none=True)
    for parameter in net_d.parameters():
        parameter.requires_grad_(False)
    for parameter in net_c.parameters():
        parameter.requires_grad_(False)
    pred_fake_for_g = net_d(fake_pair)
    with torch.autocast(device_type=source.device.type, enabled=False):
        loss_g_gan = F.binary_cross_entropy(pred_fake_for_g.float(), torch.ones_like(pred_fake_for_g, dtype=torch.float32))
    logits_for_g = net_c(torch.cat((fake, source), dim=1))
    loss_g_c = F.cross_entropy(logits_for_g.float(), labels) * lambda_c
    loss_g_l1 = F.l1_loss(fake.float(), target.float()) * lambda_l1
    loss_g = loss_g_gan + loss_g_c + loss_g_l1
    loss_g.backward()
    optimizer_g.step()
    for parameter in net_d.parameters():
        parameter.requires_grad_(True)
    for parameter in net_c.parameters():
        parameter.requires_grad_(True)
    return {
        "D": float(loss_d.detach()),
        "G_GAN": float(loss_g_gan.detach()),
        "G_L1_CTA": float(loss_g_l1.detach()),
        "G_CE": float(loss_g_c.detach()),
        "C": float(loss_c.detach()),
    }


@torch.inference_mode()
def infer_dataset(net_g, net_c, dataset: CMTGFVolumeDataset, device: torch.device, save_predictions: bool = False, out_dir: Path | None = None, compute_generation: bool = False):
    net_g.eval()
    net_c.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    generation_rows: list[dict] = []
    for index, case in enumerate(dataset.cases):
        source = torch.from_numpy(dataset.inputs[index].astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(1).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            fake = net_g(source)
            logits = net_c(torch.cat((fake, source), dim=1))
        probability = float(torch.softmax(logits.float(), dim=1)[0, 1].cpu())
        probabilities.append(probability)
        labels.append(int(case.label))
        if compute_generation or save_predictions:
            prediction_dhw = fake[0, 0].float().cpu().numpy()
            original_dhw_shape = (dataset.canonical_shapes[index][2], dataset.canonical_shapes[index][1], dataset.canonical_shapes[index][0])
            factors = tuple(float(wanted) / float(current) for wanted, current in zip(original_dhw_shape, prediction_dhw.shape))
            restored_dhw = zoom(prediction_dhw, factors, order=1, mode="nearest", prefilter=False)
            restored_xyz = np.transpose(restored_dhw, (2, 1, 0))
            restored_hu = (restored_xyz + 1.0) * 0.5 * (CTA_CLIP_HU[1] - CTA_CLIP_HU[0]) + CTA_CLIP_HU[0]
            if save_predictions and out_dir is not None:
                save_canonical_prediction(dataset.original_refs[index], restored_hu, out_dir / f"{case.case_id}.nii.gz")
            if compute_generation:
                _, _, _, enhance = load_pair(case)
                generation_rows.append({"id": case.case_id, "label": case.label, **generation_metrics(restored_hu, enhance)})
    return np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64), generation_rows


def write_metrics(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--lambda-l1", type=float, default=200.0)
    parser.add_argument("--lambda-c", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-dir", default=str(EXP_DIR / "cache"))
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    run_dir = EXP_DIR / "runs" / f"seed{args.seed}"
    checkpoint_dir = EXP_DIR / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cases = read_cases(("train", "val"))
    train_cases = [case for case in cases if case.split == "train"]
    val_cases = [case for case in cases if case.split == "val"]
    log(f"PID={os.getpid()} device={device} PPU={torch.cuda.get_device_name(device.index) if device.type == 'cuda' else 'CPU'}")
    log(f"official CMTGF commit={(EXP_DIR / 'commit.txt').read_text().strip()} train={len(train_cases)} val={len(val_cases)}")
    log(f"official model configuration=unet_128/3D PatchGAN/ResNet-10, D/H/W={MODEL_SHAPE_DHW}, batch={args.batch_size}, AMP=bfloat16 with BCE evaluated in fp32")
    cache_root = Path(args.cache_dir)
    train_set = CMTGFVolumeDataset(train_cases, training=True, log=log, cache_dir=cache_root / "train")
    val_set = CMTGFVolumeDataset(val_cases, training=False, log=log, cache_dir=cache_root / "val")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")

    net_g, net_d, net_c = build_networks(device, args.ngf, args.ndf)
    log("loaded official networks3d.define_G(unet_128), define_D(basic), define_C(resnet_10); no pretrained CMTGF weights were provided")
    optimizer_g = torch.optim.Adam(net_g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(net_d.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_c = torch.optim.Adam(net_c.parameters(), lr=2e-4, betas=(0.5, 0.999))

    best_score = -math.inf
    best_epoch = 0
    start_epoch = 1
    best_path = checkpoint_dir / f"G4_CMTGF_ADAPTED_seed{args.seed}_best.pt"
    resume_path = checkpoint_dir / f"G4_CMTGF_ADAPTED_seed{args.seed}_latest.pt"
    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        net_g.load_state_dict(state["net_g"]); net_d.load_state_dict(state["net_d"]); net_c.load_state_dict(state["net_c"])
        optimizer_g.load_state_dict(state["optimizer_g"]); optimizer_d.load_state_dict(state["optimizer_d"]); optimizer_c.load_state_dict(state["optimizer_c"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state["best_score"]); best_epoch = int(state["best_epoch"])
        log(f"resumed from {resume_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        net_g.train(); net_d.train(); net_c.train()
        epoch_losses: list[dict[str, float]] = []
        for batch_index, (source, target, labels, _) in enumerate(train_loader, start=1):
            source = source.to(device, non_blocking=True).unsqueeze(1)
            target = target.to(device, non_blocking=True).unsqueeze(1)
            labels = labels.to(device, non_blocking=True)
            if batch_index == 1:
                log(f"epoch {epoch}/{args.epochs} first training batch started on {device}")
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                losses = cmtgf_step(net_g, net_d, net_c, optimizer_g, optimizer_d, optimizer_c, source, target, labels, args.lambda_l1, args.lambda_c)
            epoch_losses.append(losses)
            if batch_index % 20 == 0 or batch_index == len(train_loader):
                log(f"epoch {epoch}/{args.epochs} batch {batch_index}/{len(train_loader)} loss_G_L1={losses['G_L1_CTA']:.4f} loss_C={losses['C']:.4f}")
        # Classification is evaluated every epoch.  Full generation metrics
        # are computed for the selected checkpoint to avoid repeated 3-D SSIM.
        net_g.eval(); net_c.eval()
        train_labels, train_probs, _ = infer_dataset(net_g, net_c, train_set, device, False)
        val_labels, val_probs, _ = infer_dataset(net_g, net_c, val_set, device, False)
        val_auc = float(roc_auc_score(val_labels, val_probs))
        # Keep both BCE operands in one dtype.  Inference probabilities are
        # intentionally retained as float64 for metric calculations.
        val_bce = float(F.binary_cross_entropy(torch.tensor(val_probs, dtype=torch.float64), torch.tensor(val_labels, dtype=torch.float64)))
        mean_losses = {key: float(np.mean([row[key] for row in epoch_losses])) for key in epoch_losses[0]}
        record = {"epoch": epoch, "train_auroc": float(roc_auc_score(train_labels, train_probs)), "val_auroc": val_auc, "val_bce": val_bce, "epoch_sec": time.time() - epoch_started, **mean_losses}
        with (run_dir / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        log(json.dumps(record))
        if val_auc > best_score:
            best_score = val_auc; best_epoch = epoch
            torch.save({"epoch": epoch, "seed": args.seed, "net_g": net_g.state_dict(), "net_c": net_c.state_dict(), "net_d": net_d.state_dict(), "val_auroc": val_auc}, best_path)
            log(f"new best checkpoint epoch={epoch} val_AUROC={val_auc:.4f}")
        torch.save({"epoch": epoch, "best_score": best_score, "best_epoch": best_epoch, "net_g": net_g.state_dict(), "net_c": net_c.state_dict(), "net_d": net_d.state_dict(), "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict(), "optimizer_c": optimizer_c.state_dict()}, resume_path)

    state = torch.load(best_path, map_location="cpu", weights_only=False)
    net_g.load_state_dict(state["net_g"]); net_c.load_state_dict(state["net_c"]); net_g.to(device).eval(); net_c.to(device).eval()
    train_labels, train_probs, _ = infer_dataset(net_g, net_c, train_set, device, False)
    val_labels, val_probs, generation_rows = infer_dataset(net_g, net_c, val_set, device, args.save_predictions, run_dir / "val_predictions", compute_generation=True)
    predictions_csv = run_dir / "val_case_probabilities.csv"
    with predictions_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "label", "probability"]); writer.writeheader()
        for case, label, probability in zip(val_cases, val_labels, val_probs):
            writer.writerow({"id": case.case_id, "label": int(label), "probability": float(probability)})
    threshold = youden_threshold(train_labels, train_probs)
    fixed_metrics = binary_metrics(val_labels, val_probs, 0.5)
    calibrated_metrics = binary_metrics(val_labels, val_probs, threshold)
    generation_numeric = ("mae_hu", "psnr_db", "ssim_local_3d")
    metrics = {"status": "COMPLETE", "adaptation": "CMTGF-ADAPTED", "paper": "A Cascaded Multi-Task Generative Framework for Detecting Aortic Dissection on 3-D Non-Contrast-Enhanced CT", "official_repository": "https://github.com/yXiangXiong/CMTGF", "official_commit": (EXP_DIR / "commit.txt").read_text().strip(), "pretrained_weights_loaded": False, "missing_supervision": "No true/false lumen annotation exists in project data. The unannotated lumen prediction head is removed, while the official CTA generator, PatchGAN discriminator, and ResNet-10 classifier are retained.", "best_epoch": best_epoch, "classification_threshold_0.5": fixed_metrics, "classification_train_calibrated": {"threshold_source": "training-set predictions from the selected checkpoint, Youden-J; validation labels were not used to choose the threshold", **calibrated_metrics}, "generation_mean": {key: float(np.mean([row[key] for row in generation_rows])) for key in generation_numeric}, "generation_per_case_csv": str(run_dir / "generation_per_case.csv"), "val_case_probabilities": str(predictions_csv), "checkpoint": str(best_path)}
    with (run_dir / "generation_per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(generation_rows[0])); writer.writeheader(); writer.writerows(generation_rows)
    write_metrics(EXP_DIR / "metrics.json", metrics)
    log(json.dumps(metrics))


if __name__ == "__main__":
    main()
