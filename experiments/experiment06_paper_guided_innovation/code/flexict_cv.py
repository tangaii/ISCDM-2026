#!/usr/bin/env python3
"""Strict patient-level five-fold OOF training for the official FlexiCT-3D model."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
VENDOR_DIR = CODE_DIR.parent / "vendor/flexict"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from common_utils import (  # noqa: E402
    TARGET_SHAPE_DHW,
    classification_metrics,
    case_table,
    maybe_bootstrap_auc,
    physical_device_record,
    preprocess_ncct,
    seed_everything,
    write_json,
)
from flexi_ct import Flexi_CT_3D  # noqa: E402


OFFICIAL_CHECKPOINT = EXP_DIR.parents[1] / "experiments/experiment02_paper_backbones/G2_FlexiCT/weights/FlexiCT-3D.pth"
SCHEDULE_EPOCHS = 32
BACKBONE_LR = 8e-6
HEAD_LR = 2e-4
WEIGHT_DECAY = 0.05


def log_line(path: Path, message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def make_or_load_folds(rows: pd.DataFrame, path: Path) -> dict[str, Any]:
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = set(rows["id"].astype(str))
        observed = {case_id for fold in payload["folds"] for case_id in fold["test_ids"]}
        if expected != observed or len(observed) != len(rows):
            raise RuntimeError("Existing fold manifest does not cover exactly the 160 train cases")
        return payload
    labels = rows["label"].to_numpy(dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    folds = []
    for fold_index, (_, test_indexes) in enumerate(splitter.split(rows["id"], labels), start=1):
        test_rows = rows.iloc[test_indexes].copy()
        train_rows = rows.drop(test_rows.index)
        folds.append({
            "fold": fold_index,
            "train_ids": train_rows["id"].astype(str).tolist(),
            "test_ids": test_rows["id"].astype(str).tolist(),
            "test_n": int(len(test_rows)),
            "test_positive_n": int(test_rows["label"].sum()),
            "test_equipment_counts": {str(k): int(v) for k, v in test_rows["equipment"].value_counts().to_dict().items()},
        })
    payload = {"seed": 0, "method": "StratifiedKFold(labels, shuffle=True, random_state=0), patient IDs are unique", "folds": folds}
    write_json(path, payload)
    return payload


def cache_preprocessed(rows: pd.DataFrame, cache_path: Path, metadata_path: Path, log_path: Path) -> tuple[np.memmap, dict[str, int], dict[str, Any]]:
    ids = rows["id"].astype(str).tolist()
    if cache_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("ids") == ids and metadata.get("shape") == [len(ids), 1, *TARGET_SHAPE_DHW]:
            return np.load(cache_path, mmap_mode="r"), {case_id: i for i, case_id in enumerate(ids)}, metadata
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float16, shape=(len(ids), 1, *TARGET_SHAPE_DHW))
    info: dict[str, Any] = {"ids": ids, "shape": [len(ids), 1, *TARGET_SHAPE_DHW], "preprocessing": "E02 exact NCCT preprocessing"}
    started = time.time()
    for index, row in rows.reset_index(drop=True).iterrows():
        volume, case_info = preprocess_ncct(Path(row["plain_path"]))
        array[index, 0] = volume
        info.setdefault("case_info", {})[str(row["id"])] = case_info
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(rows):
            log_line(log_path, f"preprocessed {index + 1}/{len(rows)} train cases")
    array.flush()
    write_json(metadata_path, info)
    log_line(log_path, f"preprocessing completed in {time.time() - started:.1f}s, cache={cache_path}")
    return np.load(cache_path, mmap_mode="r"), {case_id: i for i, case_id in enumerate(ids)}, info


class VolumeDataset(Dataset):
    def __init__(self, array: np.ndarray, indexes: list[int], labels: np.ndarray, augment: bool, seed: int):
        self.array = array
        self.indexes = list(indexes)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.augment = augment
        self.rng = random.Random(seed)
        self.numpy_rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indexes)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        volume = np.asarray(self.array[self.indexes[item], 0], dtype=np.float32).copy()
        if self.augment:
            if self.rng.random() < 0.5:
                volume = volume[:, :, ::-1]
            if self.rng.random() < 0.5:
                volume = volume[:, ::-1, :]
            volume = np.rot90(volume, k=self.rng.randrange(4), axes=(1, 2)).copy()
            volume = volume * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-0.1, 0.1)
            if self.rng.random() < 0.5:
                volume += self.numpy_rng.normal(0.0, 0.025, volume.shape).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0)
        label = torch.tensor(self.labels[item], dtype=torch.float32)
        return tensor, label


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


def lr_scale(epoch: int) -> float:
    if epoch <= 5:
        return epoch / 5.0
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - 5) / (SCHEDULE_EPOCHS - 5)))


def autocast_context(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output: list[float] = []
    for volumes, _ in loader:
        volumes = volumes.to(device, non_blocking=True)
        with autocast_context(device):
            logits = model(volumes)
        output.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return np.asarray(output, dtype=np.float64)


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def train_one_fold(
    rows: pd.DataFrame,
    array: np.ndarray,
    id_to_index: dict[str, int],
    fold: dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    fold_number = int(fold["fold"])
    log_path = run_dir / f"fold{fold_number}_seed{args.seed}.log"
    fold_started = time.time()
    train_ids = set(fold["train_ids"])
    test_ids = set(fold["test_ids"])
    if train_ids & test_ids:
        raise RuntimeError(f"Fold {fold_number} train/test ID overlap")
    train_rows = rows[rows["id"].astype(str).isin(train_ids)].reset_index(drop=True)
    test_rows = rows[rows["id"].astype(str).isin(test_ids)].reset_index(drop=True)
    train_indexes = [id_to_index[str(case_id)] for case_id in train_rows["id"]]
    test_indexes = [id_to_index[str(case_id)] for case_id in test_rows["id"]]
    seed_everything(args.seed * 100 + fold_number)
    train_dataset = VolumeDataset(array, train_indexes, train_rows["label"].to_numpy(), augment=True, seed=args.seed * 1000 + fold_number)
    test_dataset = VolumeDataset(array, test_indexes, test_rows["label"].to_numpy(), augment=False, seed=args.seed * 1000 + fold_number + 500)
    loader_generator = torch.Generator().manual_seed(args.seed * 10000 + fold_number)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)

    backbone = Flexi_CT_3D(checkpoint_path=str(OFFICIAL_CHECKPOINT), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    model = FlexiDissectionClassifier(backbone).to(device)
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": BACKBONE_LR}, {"params": model.head.parameters(), "lr": HEAD_LR}],
        weight_decay=WEIGHT_DECAY,
    )
    checkpoint_path = run_dir / f"fold{fold_number}_seed{args.seed}_final.pt"
    resume_path = run_dir / f"fold{fold_number}_seed{args.seed}_latest.pt"
    start_epoch = 1
    if args.resume and resume_path.is_file():
        state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        if "rng_python" in state:
            random.setstate(state["rng_python"])
            np.random.set_state(state["rng_numpy"])
            torch.set_rng_state(state["rng_torch"])
            if device.type == "cuda" and state.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(state["rng_cuda"], device)
            if state.get("loader_generator") is not None:
                loader_generator.set_state(state["loader_generator"])
        log_line(log_path, f"resumed from epoch {start_epoch}")
    log_line(log_path, f"fold={fold_number} seed={args.seed} train={len(train_rows)} test={len(test_rows)} device={physical_device_record(device)}")
    log_line(log_path, f"fresh official initialization={OFFICIAL_CHECKPOINT}; schedule_total_epochs={SCHEDULE_EPOCHS}; requested_epochs={args.epochs}")
    epoch_records = []
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        scale = lr_scale(epoch)
        optimizer.param_groups[0]["lr"] = BACKBONE_LR * scale
        optimizer.param_groups[1]["lr"] = HEAD_LR * scale
        model.train()
        losses = []
        for volumes, labels in train_loader:
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                logits = model(volumes)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else None,
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "lr_head": float(optimizer.param_groups[1]["lr"]),
            "seconds": float(time.time() - epoch_started),
            "outer_test_used": False,
        }
        epoch_records.append(record)
        with (run_dir / f"fold{fold_number}_seed{args.seed}_epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        log_line(log_path, json.dumps(record))
        if epoch % 5 == 0 and epoch < args.epochs:
            payload = {
                "epoch": epoch,
                "model": cpu_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "seed": args.seed,
                "fold": fold_number,
                "schedule_total_epochs": SCHEDULE_EPOCHS,
                "rng_python": random.getstate(),
                "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "loader_generator": loader_generator.get_state(),
            }
            torch.save(payload, resume_path)
    probabilities = predict(model, test_loader, device)
    labels = test_rows["label"].to_numpy(dtype=np.int64)
    if len(probabilities) != len(test_rows):
        raise RuntimeError(f"Fold {fold_number} prediction length mismatch")
    metrics = classification_metrics(labels, probabilities, threshold=0.5)
    output = test_rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    output["probability"] = probabilities
    output["prediction"] = (probabilities >= 0.5).astype(np.int64)
    output.to_csv(run_dir / f"fold{fold_number}_seed{args.seed}_test_predictions.csv", index=False)
    checkpoint_payload = {
        "status": "COMPLETE",
        "model": cpu_state_dict(model),
        "seed": args.seed,
        "fold": fold_number,
        "epochs_completed": args.epochs,
        "official_checkpoint": str(OFFICIAL_CHECKPOINT),
        "schedule_total_epochs": SCHEDULE_EPOCHS,
        "metrics": metrics,
        "train_ids": sorted(train_ids),
        "test_ids": sorted(test_ids),
    }
    torch.save(checkpoint_payload, checkpoint_path)
    if resume_path.exists():
        resume_path.unlink()
    result = {
        "fold": fold_number,
        "seed": args.seed,
        "train_n": len(train_rows),
        "test_n": len(test_rows),
        "test_positive_n": int(labels.sum()),
        "metrics": metrics,
        "checkpoint": str(checkpoint_path),
        "epochs_completed": args.epochs,
        "seconds": float(time.time() - fold_started),
        "device": physical_device_record(device),
        "epoch_records": epoch_records,
    }
    write_json(run_dir / f"fold{fold_number}_seed{args.seed}_metrics.json", result)
    log_line(log_path, f"completed fold {fold_number}: {json.dumps(metrics)}")
    return result


def run(args: argparse.Namespace) -> None:
    run_dir = EXP_DIR / "runs" / "G1_flexict_cv" / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rows = case_table(PROJECT_ROOT, "train")
    if len(rows) != 160 or rows["id"].duplicated().any():
        raise RuntimeError(f"Expected 160 unique train cases, got {len(rows)}")
    folds = make_or_load_folds(rows, EXP_DIR / "configs" / "g1_folds_seed0.json")
    log_path = run_dir / "preprocess.log"
    array, id_to_index, cache_info = cache_preprocessed(rows, EXP_DIR / "cache" / "flexict_train_v1.npy", EXP_DIR / "cache" / "flexict_train_v1.json", log_path)
    write_json(run_dir / "run_meta.json", {
        "status": "RUNNING",
        "seed": args.seed,
        "fold_manifest": str(EXP_DIR / "configs" / "g1_folds_seed0.json"),
        "train_n": len(rows),
        "epochs": args.epochs,
        "schedule_total_epochs": SCHEDULE_EPOCHS,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "device": physical_device_record(device),
        "official_checkpoint": str(OFFICIAL_CHECKPOINT),
        "official_checkpoint_sha256": __import__("common_utils").sha256_file(OFFICIAL_CHECKPOINT),
        "preprocessing_cache": str(EXP_DIR / "cache" / "flexict_train_v1.npy"),
        "cache_info": {"shape": cache_info.get("shape"), "preprocessing": cache_info.get("preprocessing")},
        "outer_test_used_for_selection": False,
    })
    fold_results = []
    for fold in folds["folds"]:
        fold_results.append(train_one_fold(rows, array, id_to_index, fold, args, run_dir, device))
    pieces = []
    for result in fold_results:
        pieces.append(pd.read_csv(run_dir / f"fold{result['fold']}_seed{args.seed}_test_predictions.csv"))
    oof = pd.concat(pieces, ignore_index=True)
    if len(oof) != len(rows) or oof["id"].duplicated().any() or set(oof["id"]) != set(rows["id"]):
        raise RuntimeError("OOF coverage is not exactly one prediction per train case")
    oof = oof.sort_values("id").reset_index(drop=True)
    oof.to_csv(run_dir / f"oof_predictions_seed{args.seed}.csv", index=False)
    labels = oof["label"].to_numpy(dtype=np.int64)
    probabilities = oof["probability"].to_numpy(dtype=np.float64)
    overall = classification_metrics(labels, probabilities, threshold=0.5)
    overall["bootstrap_auroc_95ci"] = maybe_bootstrap_auc(labels, probabilities, seed=args.seed, n_boot=1000)
    summary = {
        "status": "COMPLETE",
        "seed": args.seed,
        "folds": fold_results,
        "oof_n": len(oof),
        "oof_unique_n": int(oof["id"].nunique()),
        "oof_metrics_threshold_0_5": overall,
        "official_initialization_each_fold": True,
        "outer_test_used_for_checkpoint_selection": False,
        "fixed_epochs": args.epochs,
        "cosine_schedule_total_epochs": SCHEDULE_EPOCHS,
        "elapsed_wall_sec": float(sum(item["seconds"] for item in fold_results)),
        "device": physical_device_record(device),
    }
    write_json(run_dir / f"summary_seed{args.seed}.json", summary)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    meta.update({"status": "COMPLETE", "summary": str(run_dir / f"summary_seed{args.seed}.json")})
    write_json(run_dir / "run_meta.json", meta)
    log_line(run_dir / "run.log", f"completed seed={args.seed}: {json.dumps(overall)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs != 20:
        raise ValueError("Experiment 03 G1 is fixed at 20 epochs")
    run(args)


if __name__ == "__main__":
    main()
