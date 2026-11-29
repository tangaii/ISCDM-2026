#!/usr/bin/env python3
"""Fine-tune the official FlexiCT-3D backbone for NCCT dissection classification."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
SOURCE_DIR = EXP_DIR / "source"
sys.path.insert(0, str(SOURCE_DIR))
from flexi_ct import Flexi_CT_3D  # noqa: E402


TARGET_SPACING_MM = 1.5
TARGET_SHAPE_DHW = (224, 160, 160)
INPUT_CLIP_HU = (-1000.0, 1000.0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def crop_or_pad_center(volume: np.ndarray, target: tuple[int, int, int]) -> np.ndarray:
    slices = []
    pads = []
    for current, wanted in zip(volume.shape, target):
        start = max((current - wanted) // 2, 0)
        stop = start + min(current, wanted)
        slices.append(slice(start, stop))
        missing = max(wanted - current, 0)
        pads.append((missing // 2, missing - missing // 2))
    volume = volume[tuple(slices)]
    pad_value = float(volume.min())
    return np.pad(volume, pads, mode="constant", constant_values=pad_value)


def preprocess_ncct(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    image = nib.load(str(path))
    canonical = nib.as_closest_canonical(image)
    spacing_xyz = tuple(float(x) for x in canonical.header.get_zooms()[:3])
    source_shape_xyz = tuple(int(x) for x in canonical.shape[:3])
    volume_xyz = np.asarray(canonical.dataobj, dtype=np.float32)
    volume_xyz = np.clip(volume_xyz, *INPUT_CLIP_HU)
    factors = tuple(spacing / TARGET_SPACING_MM for spacing in spacing_xyz)
    # Crop in the native grid before interpolation. This preserves the same
    # centered physical field of view while avoiding interpolation of the full
    # 512x512x700+ volume for every case.
    native_target_xyz = tuple(max(1, int(round(target * TARGET_SPACING_MM / spacing)))
                           for target, spacing in zip((TARGET_SHAPE_DHW[2], TARGET_SHAPE_DHW[1], TARGET_SHAPE_DHW[0]), spacing_xyz))
    native_slices = []
    for current, wanted in zip(volume_xyz.shape, native_target_xyz):
        start = max((current - wanted) // 2, 0)
        stop = start + min(current, wanted)
        native_slices.append(slice(start, stop))
    volume_xyz = volume_xyz[tuple(native_slices)]
    if not all(abs(factor - 1.0) < 1e-3 for factor in factors):
        volume_xyz = zoom(volume_xyz, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    del volume_xyz

    mean = float(volume_dhw.mean(dtype=np.float64))
    std = float(volume_dhw.std(dtype=np.float64))
    volume_dhw = (volume_dhw - mean) / max(std, 1e-6)
    volume_dhw = crop_or_pad_center(volume_dhw, TARGET_SHAPE_DHW)
    volume_dhw = np.nan_to_num(volume_dhw, nan=0.0, posinf=0.0, neginf=0.0)
    info = {
        "source_shape_xyz": source_shape_xyz,
        "canonical_spacing_xyz_mm": spacing_xyz,
        "resampled_shape_dhw": [int(x) for x in volume_dhw.shape],
        "target_spacing_mm": TARGET_SPACING_MM,
        "target_shape_dhw": TARGET_SHAPE_DHW,
        "normalization": "clip HU [-1000,1000], then per-volume z-score before center crop/pad",
        "source_affine": image.affine.tolist(),
        "canonical_affine": canonical.affine.tolist(),
        "orientation_codes": nib.aff2axcodes(canonical.affine),
    }
    return volume_dhw.astype(np.float16), info


class VolumeDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, data_root: Path, log):
        self.rows = rows.reset_index(drop=True)
        self.log = log
        self.volumes: list[np.ndarray] = []
        self.preprocess_info: list[dict[str, object]] = []
        start = time.time()
        def load_case(position_row):
            position, row = position_row
            image_path = data_root / str(row.split) / "plain" / f"{row.id}_plain_0000.nii.gz"
            volume, info = preprocess_ncct(image_path)
            return position, volume, info

        loaded = [None] * len(self.rows)
        with ThreadPoolExecutor(max_workers=8) as executor:
            for completed, (position, volume, info) in enumerate(executor.map(load_case, self.rows.iterrows()), start=1):
                loaded[position] = (volume, info)
                if completed % 20 == 0 or completed == len(self.rows):
                    log(f"preprocessed {completed}/{len(self.rows)} {self.rows.iloc[0].split} cases")
        self.volumes = [item[0] for item in loaded]
        self.preprocess_info = [item[1] for item in loaded]
        log(f"preprocessing {len(self.rows)} {self.rows.iloc[0].split} cases took {time.time() - start:.1f}s")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        volume = self.volumes[index].astype(np.float32, copy=True)
        tensor = torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0)
        label = torch.tensor(float(self.rows.iloc[index].label), dtype=torch.float32)
        return tensor, label


class AugmentedDataset(Dataset):
    def __init__(self, base: VolumeDataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label = self.base[index]
        volume = tensor[0].numpy()
        if random.random() < 0.5:
            volume = volume[:, :, ::-1]
        if random.random() < 0.5:
            volume = volume[:, ::-1, :]
        volume = np.rot90(volume, k=random.randrange(4), axes=(1, 2)).copy()
        volume = volume * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
        if random.random() < 0.5:
            volume += np.random.normal(0.0, 0.025, volume.shape).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0), label


class FlexiDissectionClassifier(nn.Module):
    def __init__(self, backbone: Flexi_CT_3D):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.LayerNorm(864),
            nn.Linear(864, 256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 1),
        )

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        features = self.backbone(volume)["cls_token"]
        return self.head(features).squeeze(1)


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    results = []
    for volumes, _ in loader:
        volumes = volumes.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(volumes)
        results.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return np.asarray(results, dtype=np.float64)


def calibrated_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, probabilities)
    finite = np.isfinite(thresholds)
    scores = true_positive_rate - false_positive_rate
    best_score = np.max(scores[finite])
    candidates = thresholds[finite & (scores == best_score)]
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run_dir = EXP_DIR / "runs" / f"seed{args.seed}"
    checkpoint_dir = EXP_DIR / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    start_wall = time.time()

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    seed_everything(args.seed)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    data_root = PROJECT_ROOT / "训练验证"
    cases = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    cases = cases[cases.split.isin(["train", "val"])].copy()
    if set(cases.split.unique()) != {"train", "val"} or cases.id.duplicated().any():
        raise RuntimeError("Expected unique train/val cases only")
    train_rows = cases[cases.split == "train"].reset_index(drop=True)
    val_rows = cases[cases.split == "val"].reset_index(drop=True)
    log(f"PID={os.getpid()} device={device} PPU={torch.cuda.get_device_name(device.index)}")
    log(f"seed={args.seed} train={len(train_rows)} val={len(val_rows)} batch={args.batch_size} workers={args.workers}")
    log(f"official checkpoint={EXP_DIR / 'weights/FlexiCT-3D.pth'}")

    train_set = VolumeDataset(train_rows, data_root, log=log)
    val_set = VolumeDataset(val_rows, data_root, log=log)
    train_loader = DataLoader(AugmentedDataset(train_set), batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=True, persistent_workers=args.workers > 0, drop_last=False)
    train_eval_loader = DataLoader(train_set, batch_size=args.batch_size * 2, shuffle=False,
                                   num_workers=args.workers, pin_memory=True,
                                   persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)

    checkpoint = EXP_DIR / "weights" / "FlexiCT-3D.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Official FlexiCT-3D checkpoint not found: {checkpoint}")
    backbone = Flexi_CT_3D(checkpoint_path=str(checkpoint), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    model = FlexiDissectionClassifier(backbone).to(device)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    log(f"official FlexiCT-3D loaded strictly; params={total_params:,}; runtime patch_size=16 (official supported kernel resampling)")

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 8e-6},
        {"params": model.head.parameters(), "lr": 2e-4},
    ], weight_decay=0.05)
    best_auc = -math.inf
    best_bce = math.inf
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    resume_path = checkpoint_dir / f"G2_seed{args.seed}_resume.pt"
    best_path = checkpoint_dir / f"G2_FlexiCT3D_seed{args.seed}_best.pt"
    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        best_auc = float(state["best_auc"])
        best_bce = float(state["best_bce"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        log(f"resuming at epoch {start_epoch} from {resume_path}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        if epoch <= 5:
            lr_scale = epoch / 5.0
        else:
            progress = (epoch - 5) / max(args.epochs - 5, 1)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = 8e-6 * lr_scale
        optimizer.param_groups[1]["lr"] = 2e-4 * lr_scale
        model.train()
        losses = []
        for volumes, labels in train_loader:
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(volumes)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        train_probabilities = predict(model, train_eval_loader, device)
        val_probabilities = predict(model, val_loader, device)
        train_labels = train_rows.label.to_numpy(dtype=np.int64)
        val_labels = val_rows.label.to_numpy(dtype=np.int64)
        val_auc = float(roc_auc_score(val_labels, val_probabilities))
        val_bce = float(F.binary_cross_entropy(torch.tensor(val_probabilities, dtype=torch.float64),
                                               torch.tensor(val_labels, dtype=torch.float64)))
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_auroc": float(roc_auc_score(train_labels, train_probabilities)),
            "val_auroc": val_auc,
            "val_bce": val_bce,
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
            "epoch_sec": time.time() - epoch_started,
            "train_probability_min_median_max": [float(x) for x in np.quantile(train_probabilities, [0, .5, 1])],
            "val_probability_min_median_max": [float(x) for x in np.quantile(val_probabilities, [0, .5, 1])],
        }
        with (run_dir / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        log(json.dumps(record))

        improved = val_auc > best_auc + 1e-5 or (abs(val_auc - best_auc) <= 1e-5 and val_bce < best_bce)
        if improved:
            best_auc = val_auc
            best_bce = val_bce
            best_epoch = epoch
            stale_epochs = 0
            payload = {
                "epoch": epoch,
                "seed": args.seed,
                "model": model.state_dict(),
                "val_auroc": val_auc,
                "val_bce": val_bce,
            }
            temp_path = best_path.with_suffix(".tmp")
            torch.save(payload, temp_path)
            temp_path.replace(best_path)
            case_output = val_rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
            case_output["probability"] = val_probabilities
            case_output.to_csv(run_dir / "val_case_probabilities.csv", index=False)
            log(f"new best checkpoint at epoch {epoch}: AUROC={val_auc:.4f}")
        else:
            stale_epochs += 1

        if epoch % 5 == 0:
            resume_payload = {
                "epoch": epoch,
                "best_auc": best_auc,
                "best_bce": best_bce,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng_python": random.getstate(),
                "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(device),
            }
            temp_resume = resume_path.with_suffix(".tmp")
            torch.save(resume_payload, temp_resume)
            temp_resume.replace(resume_path)
        if stale_epochs >= args.patience:
            log(f"early stopping after {stale_epochs} epochs without AUROC improvement")
            break

    if not best_path.exists():
        raise RuntimeError("Training ended without a selected checkpoint")
    best_state = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"])
    model.to(device).eval()
    train_probabilities = predict(model, train_eval_loader, device)
    val_probabilities = predict(model, val_loader, device)
    train_labels = train_rows.label.to_numpy(dtype=np.int64)
    val_labels = val_rows.label.to_numpy(dtype=np.int64)
    threshold = calibrated_threshold(train_labels, train_probabilities)
    val_fixed = calculate_metrics(val_labels, val_probabilities, 0.5)
    val_calibrated = calculate_metrics(val_labels, val_probabilities, threshold)
    case_output = val_rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    case_output["probability"] = val_probabilities
    case_output.to_csv(run_dir / "val_case_probabilities.csv", index=False)
    train_output = train_rows[["id", "patient_group", "label"]].copy()
    train_output["probability"] = train_probabilities
    train_output.to_csv(run_dir / "train_case_probabilities.csv", index=False)

    device_audit = {}
    for equipment, group in case_output.groupby("equipment"):
        if len(group) >= 3:
            y = group.label.to_numpy(dtype=np.int64)
            p = group.probability.to_numpy(dtype=np.float64)
            metrics = {"n": int(len(group)), "positive_rate": float(y.mean()),
                       "mean_probability": float(p.mean()), "mean_spacing_z_mm": float(group.spacing_z_nifti.mean())}
            if len(np.unique(y)) == 2:
                metrics["auroc"] = float(roc_auc_score(y, p))
            device_audit[str(equipment)] = metrics
    metrics = {
        "status": "COMPLETE",
        "paper": "Universal CT Representations from Anatomy to Disease Phenotype through Stage-wise Pretraining (FlexiCT)",
        "official_repository": "https://github.com/ricklisz/FlexiCT",
        "official_commit": (EXP_DIR / "commit.txt").read_text().strip(),
        "official_checkpoint": str(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "pretrained_weights_loaded": True,
        "checkpoint_load": "official Flexi_CT_3D wrapper loaded teacher backbone with strict=True",
        "fine_tuned_components": "all 16 FlexiCT-3D transformer blocks, patch embedding, normalization and binary MLP task head",
        "input_modalities": ["NCCT only"],
        "preprocessing": {
            "target_spacing_mm": TARGET_SPACING_MM,
            "target_shape_dhw": TARGET_SHAPE_DHW,
            "clip_hu": INPUT_CLIP_HU,
            "normalization": "per-volume z-score after HU clipping",
            "spatial_policy": "NIfTI reoriented to closest RAS, resampled to 1.5 mm isotropic, then centered crop/pad; 224 slices cover the 340 mm median cranio-caudal scan extent",
            "runtime_patch_size": 16,
        },
        "seed": args.seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device.index),
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs_requested": args.epochs,
        "epochs_completed": int(best_state["epoch"] if best_state["epoch"] > 0 else 0),
        "best_epoch": int(best_state["epoch"]),
        "best_val_auroc": float(best_state["val_auroc"]),
        "elapsed_wall_sec": time.time() - start_wall,
        "train_n": int(len(train_rows)),
        "val_n": int(len(val_rows)),
        "threshold_source": "Youden J threshold selected using in-sample train probabilities from the selected checkpoint; not OOF and not an independent calibration estimate",
        "val_metrics_threshold_0_5": val_fixed,
        "val_metrics_train_calibrated_threshold": val_calibrated,
        "train_metrics_threshold_0_5": calculate_metrics(train_labels, train_probabilities, 0.5),
        "train_calibrated_threshold": threshold,
        "val_probability_distribution": {
            "min": float(val_probabilities.min()),
            "p10": float(np.quantile(val_probabilities, .1)),
            "median": float(np.median(val_probabilities)),
            "p90": float(np.quantile(val_probabilities, .9)),
            "max": float(val_probabilities.max()),
            "positive_mean": float(val_probabilities[val_labels == 1].mean()),
            "negative_mean": float(val_probabilities[val_labels == 0].mean()),
        },
        "val_by_equipment_audit_n_ge_3": device_audit,
        "validation_protocol": "40 CSV-selected val cases, train-only threshold calibration, no test split read",
        "best_checkpoint": str(best_path),
    }
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "preprocessing_manifest.json", {
        "train": {str(row.id): info for row, info in zip(train_rows.itertuples(), train_set.preprocess_info)},
        "val": {str(row.id): info for row, info in zip(val_rows.itertuples(), val_set.preprocess_info)},
    })
    if resume_path.exists():
        resume_path.unlink()
    log(f"final metrics written; best_epoch={best_epoch} val_AUROC={best_auc:.4f} wall={time.time()-start_wall:.1f}s")


if __name__ == "__main__":
    main()
