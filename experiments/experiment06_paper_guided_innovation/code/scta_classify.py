#!/usr/bin/env python3
"""Train fixed-budget FlexiCT classifiers on sCTA or NCCT+sCTA."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
VENDOR_DIR = CODE_DIR.parent / "vendor/flexict"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from common_utils import classification_metrics, maybe_bootstrap_auc, physical_device_record, write_json  # noqa: E402
from flexi_ct import Flexi_CT_3D  # noqa: E402
from flexict_cv import OFFICIAL_CHECKPOINT, autocast_context, lr_scale  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CacheDataset(Dataset):
    def __init__(self, ncct: np.ndarray | None, scta: np.ndarray, labels: np.ndarray, fusion: bool, augment: bool, seed: int):
        self.ncct = ncct
        self.scta = scta
        self.labels = np.asarray(labels, dtype=np.float32)
        self.fusion = fusion
        self.augment = augment
        self.rng = random.Random(seed)
        self.numpy_rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def _transform(self, volume: np.ndarray) -> np.ndarray:
        if self.rng.random() < 0.5:
            volume = volume[:, :, ::-1]
        if self.rng.random() < 0.5:
            volume = volume[:, ::-1, :]
        volume = np.rot90(volume, k=self.rng.randrange(4), axes=(1, 2)).copy()
        volume = volume * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-0.1, 0.1)
        if self.rng.random() < 0.5:
            volume += self.numpy_rng.normal(0.0, 0.025, volume.shape).astype(np.float32)
        return volume

    def __getitem__(self, index: int):
        scta = np.asarray(self.scta[index, 0], dtype=np.float32).copy()
        ncct = np.asarray(self.ncct[index, 0], dtype=np.float32).copy() if self.ncct is not None else None
        if self.augment:
            # Each modality gets the same spatial transform. Intensity jitter is
            # shared in magnitude but applied separately to preserve modality
            # identity while keeping the anatomy aligned.
            flip_d = self.rng.random() < 0.5
            flip_h = self.rng.random() < 0.5
            rotate_k = self.rng.randrange(4)
            scale = self.rng.uniform(0.9, 1.1)
            offset = self.rng.uniform(-0.1, 0.1)
            noise = self.rng.random() < 0.5
            noise_seed = self.numpy_rng.integers(0, 2**32 - 1)
            def apply(volume: np.ndarray) -> np.ndarray:
                if flip_d:
                    volume = volume[:, :, ::-1]
                if flip_h:
                    volume = volume[:, ::-1, :]
                volume = np.rot90(volume, k=rotate_k, axes=(1, 2)).copy()
                volume = volume * scale + offset
                if noise:
                    local_rng = np.random.default_rng(int(noise_seed))
                    volume += local_rng.normal(0.0, 0.025, volume.shape).astype(np.float32)
                return volume
            scta = apply(scta)
            if ncct is not None:
                ncct = apply(ncct)
        scta_tensor = torch.from_numpy(np.ascontiguousarray(scta)).unsqueeze(0)
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        if self.fusion:
            return torch.from_numpy(np.ascontiguousarray(ncct)).unsqueeze(0), scta_tensor, label
        return scta_tensor, label


class SctaClassifier(nn.Module):
    def __init__(self, backbone: Flexi_CT_3D):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(864), nn.Linear(864, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 1))

    def forward(self, scta: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(scta)["cls_token"]).squeeze(1)


class FusionClassifier(nn.Module):
    def __init__(self, backbone: Flexi_CT_3D):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(1728), nn.Linear(1728, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 1))

    def encode_pair(self, ncct: torch.Tensor, scta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.backbone(ncct)["cls_token"], self.backbone(scta)["cls_token"]

    def forward(self, ncct: torch.Tensor, scta: torch.Tensor) -> torch.Tensor:
        ncct_features, scta_features = self.encode_pair(ncct, scta)
        return self.head(torch.cat([ncct_features, scta_features], dim=1)).squeeze(1)


def build_backbone() -> Flexi_CT_3D:
    backbone = Flexi_CT_3D(checkpoint_path=str(OFFICIAL_CHECKPOINT), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    return backbone


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, fusion: bool) -> np.ndarray:
    model.eval()
    values = []
    for batch in loader:
        if fusion:
            ncct, scta, _ = batch
            ncct = ncct.to(device, non_blocking=True)
            scta = scta.to(device, non_blocking=True)
            with autocast_context(device):
                logits = model(ncct, scta)
        else:
            scta, _ = batch
            scta = scta.to(device, non_blocking=True)
            with autocast_context(device):
                logits = model(scta)
        values.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return np.asarray(values, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["G3-scta-only", "G4-ncct-scta-fusion"], required=True)
    parser.add_argument("--cache-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=203)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs != 20:
        raise ValueError("G3/G4 fixed budget is 20 epochs")
    fusion = args.mode == "G4-ncct-scta-fusion"
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cache_dir = EXP_DIR / "cache" / args.cache_name
    train_scta = np.load(cache_dir / "scta_train.npy", mmap_mode="r")
    val_scta = np.load(cache_dir / "scta_val.npy", mmap_mode="r")
    train_rows = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    train_rows = train_rows[train_rows["split"].eq("train")].copy().reset_index(drop=True)
    val_rows = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    val_rows = val_rows[val_rows["split"].eq("val")].copy().reset_index(drop=True)
    ncct_cache = np.load(EXP_DIR / "cache/flexict_train_v1.npy", mmap_mode="r") if fusion else None
    val_ncct = None
    if fusion:
        val_ncct_path = EXP_DIR / "cache/flexict_val_v1.npy"
        if not val_ncct_path.is_file():
            array = np.lib.format.open_memmap(val_ncct_path, mode="w+", dtype=np.float16, shape=(len(val_rows), 1, 224, 160, 160))
            from common_utils import preprocess_ncct
            for index, row in val_rows.iterrows():
                plain_path = PROJECT_ROOT / "训练验证" / "val" / "plain" / f"{row['id']}_plain_0000.nii.gz"
                array[index, 0] = preprocess_ncct(plain_path)[0]
            array.flush()
        val_ncct = np.load(val_ncct_path, mmap_mode="r")
    train_dataset = CacheDataset(ncct_cache, train_scta, train_rows["label"].to_numpy(), fusion, True, args.seed)
    val_dataset = CacheDataset(val_ncct, val_scta, val_rows["label"].to_numpy(), fusion, False, args.seed + 1)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_dataset, batch_size=max(1, args.batch_size * 2), shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    backbone = build_backbone()
    model = (FusionClassifier(backbone) if fusion else SctaClassifier(backbone)).to(device)
    head = model.head
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 8e-6}, {"params": head.parameters(), "lr": 2e-4}], weight_decay=0.05)
    out_dir = EXP_DIR / "runs" / ("G4_ncct_scta_fusion" if fusion else "G3_scta_only")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    checkpoint = out_dir / "final.pt"
    latest = out_dir / "latest.pt"
    started = time.time()
    start_epoch = 1
    if args.resume and latest.is_file():
        state = torch.load(str(latest), map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
    config = {"status": "RUNNING", "mode": args.mode, "cache_name": args.cache_name, "epochs": args.epochs, "batch_size": args.batch_size, "workers": args.workers, "seed": args.seed, "device": physical_device_record(device), "schedule_total_epochs": 32, "scta_cache_contract": "synthetic CTA generated from NCCT only"}
    write_json(out_dir / "config.json", config)
    epochs = []
    for epoch in range(start_epoch, args.epochs + 1):
        scale = lr_scale(epoch)
        optimizer.param_groups[0]["lr"] = 8e-6 * scale
        optimizer.param_groups[1]["lr"] = 2e-4 * scale
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if fusion:
                ncct, scta, labels = batch
                ncct = ncct.to(device, non_blocking=True)
                scta = scta.to(device, non_blocking=True)
            else:
                scta, labels = batch
                scta = scta.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast_context(device):
                logits = model(ncct, scta) if fusion else model(scta)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr_backbone": optimizer.param_groups[0]["lr"], "lr_head": optimizer.param_groups[1]["lr"], "seconds": time.time() - started}
        epochs.append(epoch_record)
        log_path.open("a", encoding="utf-8").write(json.dumps(epoch_record) + "\n")
        torch.save({"epoch": epoch, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "optimizer": optimizer.state_dict(), "config": config}, latest)
        print(json.dumps(epoch_record), flush=True)
    torch.save({"epoch": args.epochs, "epochs_completed": args.epochs, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": config, "training_seconds": time.time() - started}, checkpoint)
    gradient_check = None
    if fusion:
        # A post-training input-gradient probe verifies that both aligned
        # modalities reach the shared encoder and the final loss.
        model.eval()
        ncct_probe, scta_probe, labels_probe = next(iter(val_loader))
        ncct_probe = ncct_probe.to(device, non_blocking=True).requires_grad_(True)
        scta_probe = scta_probe.to(device, non_blocking=True).requires_grad_(True)
        labels_probe = labels_probe.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        with autocast_context(device):
            probe_logits = model(ncct_probe, scta_probe)
            probe_loss = F.binary_cross_entropy_with_logits(probe_logits.float(), labels_probe)
        probe_loss.backward()
        ncct_norm = float(ncct_probe.grad.detach().float().norm().cpu())
        scta_norm = float(scta_probe.grad.detach().float().norm().cpu())
        gradient_check = {
            "status": "PASS" if ncct_norm > 0.0 and scta_norm > 0.0 else "FAIL",
            "probe_loss": float(probe_loss.detach().float().cpu()),
            "ncct_input_gradient_l2": ncct_norm,
            "scta_input_gradient_l2": scta_norm,
            "batch_size": int(labels_probe.shape[0]),
        }
        write_json(out_dir / "fusion_gradient_check.json", gradient_check)
        model.zero_grad(set_to_none=True)
    probabilities = predict(model, val_loader, device, fusion)
    output = val_rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    output["probability"] = probabilities
    output["prediction"] = (probabilities >= 0.5).astype(np.int64)
    output.to_csv(out_dir / "val_case_probabilities.csv", index=False)
    labels = output["label"].to_numpy(dtype=np.int64)
    metrics = classification_metrics(labels, probabilities, 0.5)
    metrics["bootstrap_auroc_95ci"] = maybe_bootstrap_auc(labels, probabilities, seed=args.seed + 100, n_boot=1000)
    payload = {"status": "COMPLETE", "mode": args.mode, "data_split": "40-case original val, fixed after 20 epochs", "metrics_threshold_0_5": metrics, "checkpoint": str(checkpoint), "per_case_csv": str(out_dir / "val_case_probabilities.csv"), "epochs": epochs, "device": physical_device_record(device), "training_seconds": time.time() - started, "fusion_gradient_check": gradient_check}
    write_json(out_dir / "metrics.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
