#!/usr/bin/env python3
"""Fixed two-fold full-aorta MIL pilot for the triggered G2 coverage study.

The fold-safe generator creates sCTA from NCCT only. Full-length canonical
volumes are resampled at 1.5 mm, split into overlapping 224-slice windows,
and encoded by the official FlexiCT backbone. A small case-level attention
head is trained on the frozen official features for the pilot decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
E04_DIR = CODE_DIR.parent
ROOT = E04_DIR.parents[1]
E03_CODE = ROOT / "experiments/experiment03_aorta_generalization/code"
if str(E03_CODE) not in sys.path:
    sys.path.insert(0, str(E03_CODE))
VENDOR_DIR = E03_CODE / "vendor_ctagan"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from common_utils import classification_metrics, physical_device_record, write_json  # noqa: E402
from flexict_cv import autocast_context  # noqa: E402
from scta_classify import build_backbone  # noqa: E402
from fold_safe_pipeline import predict_volume, sha256  # noqa: E402
from Model.HdGan import Generator  # noqa: E402

TARGET_XY = 160
WINDOW_Z = 224
STRIDE_Z = 112
TARGET_SPACING = 1.5
NCCT_CLIP = (-1000.0, 1000.0)
SCTA_CLIP = (-1000.0, 3000.0)
FIXED_MANIFEST = E03_CODE.parent / "configs/g1_folds_seed0.json"
OFFICIAL_GENERATOR = ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/source/output/Hd/model/netG_A2B_45_32.6358_0.939.pth"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def table_rows() -> pd.DataFrame:
    table = pd.read_csv(ROOT / "selected_cases.csv")
    rows = table[table["split"].eq("train")].copy().reset_index(drop=True)
    rows["plain_path"] = rows["id"].map(lambda value: ROOT / "训练验证/train/plain" / f"{value}_plain_0000.nii.gz")
    return rows


def canonical_full(path: Path, clip: tuple[float, float]) -> tuple[np.ndarray, tuple[float, float, float], dict[str, object]]:
    image = nib.as_closest_canonical(nib.load(str(path), mmap=True))
    spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
    volume = np.asarray(image.dataobj, dtype=np.float32)
    volume = np.clip(volume, *clip)
    # Preserve all z slices. XY is brought to the same physical field of view
    # as FlexiCT before 1.5 mm resampling.
    native_xy = (max(1, int(round(TARGET_XY * TARGET_SPACING / spacing[0]))), max(1, int(round(TARGET_XY * TARGET_SPACING / spacing[1]))))
    slices = []
    for current, wanted in zip(volume.shape[:2], native_xy):
        start = max((current - wanted) // 2, 0)
        slices.append(slice(start, start + min(current, wanted)))
    slices.append(slice(None))
    volume = volume[tuple(slices)]
    factors = tuple(spacing[index] / TARGET_SPACING for index in range(3))
    if any(abs(factor - 1.0) > 1e-3 for factor in factors):
        volume = zoom(volume, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume = np.transpose(volume, (2, 1, 0))
    mean = float(volume.mean(dtype=np.float64))
    std = max(float(volume.std(dtype=np.float64)), 1e-6)
    volume = np.nan_to_num((volume - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    info = {"source_shape_xyz": list(image.shape[:3]), "spacing_xyz_mm": list(spacing), "resampled_shape_dhw": list(volume.shape), "mean": mean, "std": std}
    return volume, spacing, info


def windows(volume: np.ndarray) -> np.ndarray:
    depth = int(volume.shape[0])
    starts = list(range(0, max(1, depth - WINDOW_Z + 1), STRIDE_Z))
    last = max(0, depth - WINDOW_Z)
    if starts[-1] != last:
        starts.append(last)
    result = []
    for start in starts:
        block = volume[start:start + WINDOW_Z]
        if block.shape[0] < WINDOW_Z:
            pad_value = float(block.min()) if block.size else 0.0
            block = np.pad(block, ((0, WINDOW_Z - block.shape[0]), (0, 0), (0, 0)), mode="constant", constant_values=pad_value)
        if block.shape[1:] != (TARGET_XY, TARGET_XY):
            block = np.asarray(F.interpolate(torch.from_numpy(block)[None, None], size=(WINDOW_Z, TARGET_XY, TARGET_XY), mode="trilinear", align_corners=False)[0, 0])
        result.append(block.astype(np.float16))
    return np.stack(result, axis=0)


@torch.inference_mode()
def encode_case(row: pd.Series, generator: nn.Module, backbone: nn.Module, device: torch.device) -> np.ndarray:
    plain_image = nib.as_closest_canonical(nib.load(str(row["plain_path"]), mmap=True))
    plain_raw = np.asarray(plain_image.dataobj, dtype=np.float32)
    fake_raw = predict_volume(generator, plain_raw, device, image_size=256, batch_size=8, amp=device.type == "cuda" and torch.cuda.is_bf16_supported())
    ncct, _, ncct_info = canonical_full(Path(row["plain_path"]), NCCT_CLIP)
    scta, _, scta_info = canonical_full_from_array(fake_raw, tuple(float(x) for x in plain_image.header.get_zooms()[:3]), SCTA_CLIP)
    ncct_windows = windows(ncct)
    scta_windows = windows(scta)
    if ncct_windows.shape != scta_windows.shape:
        raise RuntimeError(f"window geometry mismatch for {row['id']}: {ncct_windows.shape} vs {scta_windows.shape}")
    features = []
    for start in range(0, len(ncct_windows), 2):
        x = torch.from_numpy(np.ascontiguousarray(ncct_windows[start:start + 2])).float().unsqueeze(1).to(device)
        y = torch.from_numpy(np.ascontiguousarray(scta_windows[start:start + 2])).float().unsqueeze(1).to(device)
        with autocast_context(device):
            f_ncct = backbone(x)["cls_token"].float()
            f_scta = backbone(y)["cls_token"].float()
        features.append(torch.cat([f_ncct, f_scta], dim=1).cpu().numpy())
    result = np.concatenate(features, axis=0).astype(np.float32)
    return result


def canonical_full_from_array(volume_xyz: np.ndarray, spacing: tuple[float, float, float], clip: tuple[float, float]) -> tuple[np.ndarray, tuple[float, float, float], dict[str, object]]:
    volume = np.clip(np.asarray(volume_xyz, dtype=np.float32), *clip)
    native_xy = (max(1, int(round(TARGET_XY * TARGET_SPACING / spacing[0]))), max(1, int(round(TARGET_XY * TARGET_SPACING / spacing[1]))))
    slices = []
    for current, wanted in zip(volume.shape[:2], native_xy):
        start = max((current - wanted) // 2, 0)
        slices.append(slice(start, start + min(current, wanted)))
    slices.append(slice(None))
    volume = volume[tuple(slices)]
    factors = tuple(spacing[index] / TARGET_SPACING for index in range(3))
    if any(abs(factor - 1.0) > 1e-3 for factor in factors):
        volume = zoom(volume, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume = np.transpose(volume, (2, 1, 0))
    mean = float(volume.mean(dtype=np.float64))
    std = max(float(volume.std(dtype=np.float64)), 1e-6)
    volume = np.nan_to_num((volume - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return volume, spacing, {"resampled_shape_dhw": list(volume.shape), "mean": mean, "std": std}


class FeatureDataset(Dataset):
    def __init__(self, features: list[np.ndarray], labels: np.ndarray):
        self.features = features
        self.labels = np.asarray(labels, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return torch.from_numpy(self.features[index]), torch.tensor(self.labels[index], dtype=torch.float32)


def collate(batch):
    max_windows = max(item[0].shape[0] for item in batch)
    values = torch.zeros((len(batch), max_windows, 1728), dtype=torch.float32)
    mask = torch.zeros((len(batch), max_windows), dtype=torch.bool)
    labels = torch.stack([item[1] for item in batch])
    for index, (features, _) in enumerate(batch):
        values[index, :features.shape[0]] = features
        mask[index, :features.shape[0]] = True
    return values, mask, labels


class AttentionMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(1728, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.LayerNorm(1728), nn.Linear(1728, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 1))

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.attention(values).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        pooled = (values * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(pooled).squeeze(1)


def load_features(fold: int, device: torch.device) -> tuple[list[np.ndarray], pd.DataFrame, dict[str, object]]:
    rows = table_rows()
    manifest = json.loads(FIXED_MANIFEST.read_text(encoding="utf-8"))
    item = next(value for value in manifest["folds"] if int(value["fold"]) == fold)
    fold_dir = E04_DIR / "runs/G2_full_aorta_fusion" / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    features_path = fold_dir / "features.npy"
    metadata_path = fold_dir / "features_metadata.json"
    if features_path.is_file() and metadata_path.is_file():
        packed = np.load(features_path, allow_pickle=True)
        return [np.asarray(value, dtype=np.float32) for value in packed], rows, item
    checkpoint = E04_DIR / "runs/G1_fold_safe_cv" / f"fold{fold}/checkpoints/generator_final.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    generator = Generator(1, 1).to(device)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()
    backbone = build_backbone().to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    values = []
    started = time.time()
    for index, (_, row) in enumerate(rows.iterrows(), start=1):
        values.append(encode_case(row, generator, backbone, device))
        print(f"G2 fold{fold} features {index}/{len(rows)} {row['id']} windows={values[-1].shape[0]}", flush=True)
    np.save(features_path, np.array(values, dtype=object), allow_pickle=True)
    write_json(metadata_path, {"status": "COMPLETE", "fold": fold, "n_cases": len(values), "generator_checkpoint": str(checkpoint), "generator_sha256": sha256(checkpoint), "source_contract": "NCCT-only synthesis; raw CTA never read", "window_z": WINDOW_Z, "stride_z": STRIDE_Z, "target_spacing_mm": TARGET_SPACING, "elapsed_sec": time.time() - started, "max_windows": max(value.shape[0] for value in values)})
    return values, rows, item


def train_fold(fold: int, device: torch.device, epochs: int, seed: int) -> dict[str, object]:
    seed_everything(seed)
    features, rows, item = load_features(fold, device)
    id_to_index = {str(value): index for index, value in enumerate(rows["id"].tolist())}
    train_indices = [id_to_index[str(value)] for value in item["train_ids"]]
    test_indices = [id_to_index[str(value)] for value in item["test_ids"]]
    train_set = FeatureDataset([features[index] for index in train_indices], rows.iloc[train_indices]["label"].to_numpy())
    test_set = FeatureDataset([features[index] for index in test_indices], rows.iloc[test_indices]["label"].to_numpy())
    loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    model = AttentionMIL().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    fold_dir = E04_DIR / "runs/G2_full_aorta_fusion" / f"fold{fold}"
    log_path = fold_dir / "train.jsonl"
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for values, mask, labels in loader:
            values, mask, labels = values.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(values, mask), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"G2 fold{fold} epoch {epoch}/{epochs} loss={record['train_loss']:.6f}", flush=True)
    model.eval()
    probabilities = []
    test_loader = DataLoader(test_set, batch_size=4, shuffle=False, collate_fn=collate)
    with torch.inference_mode():
        for values, mask, _ in test_loader:
            probabilities.extend(torch.sigmoid(model(values.to(device), mask.to(device))).cpu().numpy().tolist())
    output = rows.iloc[test_indices][["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    output["probability"] = np.asarray(probabilities, dtype=np.float64)
    output["prediction"] = (output["probability"] >= 0.5).astype(np.int64)
    output.to_csv(fold_dir / "test_predictions.csv", index=False)
    metrics = classification_metrics(output["label"].to_numpy(), output["probability"].to_numpy(), 0.5)
    result = {"status": "COMPLETE", "fold": fold, "epochs": epochs, "metrics_threshold_0_5": metrics, "test_predictions": str(fold_dir / "test_predictions.csv"), "training_seconds": time.time() - started, "encoder": "official FlexiCT frozen feature extractor", "pooling": "masked attention", "device": physical_device_record(device)}
    write_json(fold_dir / "metrics.json", result)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": result}, fold_dir / "final.pt")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=(1, 2), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs != 20:
        raise ValueError("G2 pilot budget is fixed at 20 epochs")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    result = train_fold(args.fold, device, args.epochs, args.seed)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
