#!/usr/bin/env python3
"""Shared, auditable utilities for ISCDM 2026 experiment 03."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)


TARGET_SPACING_MM = 1.5
TARGET_SHAPE_DHW = (224, 160, 160)
INPUT_CLIP_HU = (-1000.0, 1000.0)
GEN_CLIP_HU = (-1000.0, 3000.0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def crop_or_pad_center(volume: np.ndarray, target: tuple[int, int, int]) -> np.ndarray:
    slices = []
    pads = []
    for current, wanted in zip(volume.shape, target):
        start = max((current - wanted) // 2, 0)
        stop = start + min(current, wanted)
        slices.append(slice(start, stop))
        missing = max(wanted - current, 0)
        pads.append((missing // 2, missing - missing // 2))
    cropped = volume[tuple(slices)]
    pad_value = float(np.nanmin(cropped)) if cropped.size else 0.0
    return np.pad(cropped, pads, mode="constant", constant_values=pad_value)


def preprocess_ncct(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact E02 NCCT preprocessing, accepting a NIfTI path."""
    image = nib.load(str(path))
    canonical = nib.as_closest_canonical(image)
    spacing_xyz = tuple(float(x) for x in canonical.header.get_zooms()[:3])
    source_shape_xyz = tuple(int(x) for x in canonical.shape[:3])
    volume_xyz = np.asarray(canonical.dataobj, dtype=np.float32)
    volume_xyz = np.clip(volume_xyz, *INPUT_CLIP_HU)
    factors = tuple(spacing / TARGET_SPACING_MM for spacing in spacing_xyz)
    native_target_xyz = tuple(
        max(1, int(round(target * TARGET_SPACING_MM / spacing)))
        for target, spacing in zip((TARGET_SHAPE_DHW[2], TARGET_SHAPE_DHW[1], TARGET_SHAPE_DHW[0]), spacing_xyz)
    )
    native_slices = []
    for current, wanted in zip(volume_xyz.shape, native_target_xyz):
        start = max((current - wanted) // 2, 0)
        stop = start + min(current, wanted)
        native_slices.append(slice(start, stop))
    volume_xyz = volume_xyz[tuple(native_slices)]
    if not all(abs(factor - 1.0) < 1e-3 for factor in factors):
        volume_xyz = zoom(volume_xyz, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    mean = float(volume_dhw.mean(dtype=np.float64))
    std = float(volume_dhw.std(dtype=np.float64))
    volume_dhw = (volume_dhw - mean) / max(std, 1e-6)
    volume_dhw = crop_or_pad_center(volume_dhw, TARGET_SHAPE_DHW)
    volume_dhw = np.nan_to_num(volume_dhw, nan=0.0, posinf=0.0, neginf=0.0)
    info = {
        "source_shape_xyz": source_shape_xyz,
        "canonical_spacing_xyz_mm": spacing_xyz,
        "target_shape_dhw": TARGET_SHAPE_DHW,
        "target_spacing_mm": TARGET_SPACING_MM,
        "normalization": "clip HU [-1000,1000], then per-volume z-score before center crop/pad",
        "source_affine": image.affine.tolist(),
        "canonical_affine": canonical.affine.tolist(),
        "orientation_codes": nib.aff2axcodes(canonical.affine),
    }
    return volume_dhw.astype(np.float16), info


def preprocess_canonical_array(volume_xyz: np.ndarray, spacing_xyz: tuple[float, float, float]) -> np.ndarray:
    """Apply the E02 spatial and intensity policy to a canonical XYZ array."""
    volume_xyz = np.asarray(volume_xyz, dtype=np.float32)
    volume_xyz = np.clip(volume_xyz, *INPUT_CLIP_HU)
    factors = tuple(float(spacing) / TARGET_SPACING_MM for spacing in spacing_xyz)
    native_target_xyz = tuple(
        max(1, int(round(target * TARGET_SPACING_MM / spacing)))
        for target, spacing in zip((TARGET_SHAPE_DHW[2], TARGET_SHAPE_DHW[1], TARGET_SHAPE_DHW[0]), spacing_xyz)
    )
    native_slices = []
    for current, wanted in zip(volume_xyz.shape, native_target_xyz):
        start = max((current - wanted) // 2, 0)
        stop = start + min(current, wanted)
        native_slices.append(slice(start, stop))
    volume_xyz = volume_xyz[tuple(native_slices)]
    if not all(abs(factor - 1.0) < 1e-3 for factor in factors):
        volume_xyz = zoom(volume_xyz, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    mean = float(volume_dhw.mean(dtype=np.float64))
    std = float(volume_dhw.std(dtype=np.float64))
    volume_dhw = (volume_dhw - mean) / max(std, 1e-6)
    volume_dhw = crop_or_pad_center(volume_dhw, TARGET_SHAPE_DHW)
    return np.nan_to_num(volume_dhw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def case_table(project_root: Path, split: str) -> pd.DataFrame:
    table = pd.read_csv(project_root / "selected_cases.csv")
    rows = table[table["split"].eq(split)].copy().reset_index(drop=True)
    if rows.empty:
        raise RuntimeError(f"No cases for split={split}")
    plain_dir = project_root / "训练验证" / split / "plain"
    enhance_dir = project_root / "训练验证" / split / "enhance"
    rows["plain_path"] = rows["id"].map(lambda value: str(plain_dir / f"{value}_plain_0000.nii.gz"))
    rows["enhance_path"] = rows["id"].map(lambda value: str(enhance_dir / f"{value}_enhance.nii.gz"))
    missing = rows[~rows["plain_path"].map(lambda value: Path(value).is_file()) | ~rows["enhance_path"].map(lambda value: Path(value).is_file())]
    if not missing.empty:
        raise FileNotFoundError(f"Missing {split} NIfTI files: {missing.id.tolist()[:10]}")
    return rows


def ece_score(labels: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = max(len(labels), 1)
    result = 0.0
    for index in range(bins):
        left, right = edges[index], edges[index + 1]
        mask = (probabilities >= left) & (probabilities <= right if index == bins - 1 else probabilities < right)
        if not np.any(mask):
            continue
        result += float(mask.mean()) * abs(float(labels[mask].mean()) - float(probabilities[mask].mean()))
    return float(result)


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    unique = np.unique(labels)
    safe_probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)
    result: dict[str, Any] = {
        "n": int(len(labels)),
        "positive_n": int(labels.sum()),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(labels, probabilities)) if len(unique) == 2 else None,
        "auprc": float(average_precision_score(labels, probabilities)) if len(unique) == 2 else None,
        "accuracy": float(accuracy_score(labels, predictions)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, safe_probabilities, labels=[0, 1])),
        "ece_10bin": ece_score(labels, probabilities, bins=10),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }
    return result


def train_only_youden(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    finite = np.isfinite(thresholds)
    scores = tpr - fpr
    best = float(np.max(scores[finite]))
    candidates = thresholds[finite & np.isclose(scores, best)]
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def maybe_bootstrap_auc(labels: np.ndarray, probabilities: np.ndarray, seed: int = 0, n_boot: int = 1000) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        indexes = rng.integers(0, len(labels), len(labels))
        sample_labels = labels[indexes]
        if len(np.unique(sample_labels)) < 2:
            continue
        values.append(float(roc_auc_score(sample_labels, probabilities[indexes])))
    if not values:
        return {"n_boot": n_boot, "valid_bootstrap": 0, "ci95": [None, None]}
    return {"n_boot": n_boot, "valid_bootstrap": len(values), "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]}


def physical_device_record(device: torch.device) -> dict[str, Any]:
    record = {"pid": os.getpid(), "logical_device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if device.type == "cuda" and torch.cuda.is_available():
        record["device_name"] = torch.cuda.get_device_name(device.index or 0)
        record["device_index_visible"] = int(device.index or 0)
        record["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return record
