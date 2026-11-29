#!/usr/bin/env python3
"""Evaluate already-trained G1 fold checkpoints on the untouched 40-case val split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
if str(CODE_DIR / "vendor_flexict") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "vendor_flexict"))

from common_utils import classification_metrics, case_table, maybe_bootstrap_auc, physical_device_record, preprocess_ncct, write_json  # noqa: E402
from flexi_ct import Flexi_CT_3D  # noqa: E402
from flexict_cv import FlexiDissectionClassifier, autocast_context, OFFICIAL_CHECKPOINT  # noqa: E402


class InMemoryDataset(Dataset):
    def __init__(self, volumes: list[np.ndarray], labels: np.ndarray):
        self.volumes = volumes
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, index: int):
        return torch.from_numpy(np.ascontiguousarray(self.volumes[index].astype(np.float32))).unsqueeze(0), torch.tensor(self.labels[index], dtype=torch.float32)


@torch.inference_mode()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    values = []
    for volumes, _ in loader:
        volumes = volumes.to(device, non_blocking=True)
        with autocast_context(device):
            logits = model(volumes)
        values.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return np.asarray(values, dtype=np.float64)


def build_model(device: torch.device) -> FlexiDissectionClassifier:
    backbone = Flexi_CT_3D(checkpoint_path=str(OFFICIAL_CHECKPOINT), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    return FlexiDissectionClassifier(backbone).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rows = case_table(PROJECT_ROOT, "val")
    volumes = []
    for index, row in rows.iterrows():
        volume, _ = preprocess_ncct(Path(row["plain_path"]))
        volumes.append(volume)
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(rows):
            print(f"preprocessed val {index + 1}/{len(rows)}", flush=True)
    loader = DataLoader(InMemoryDataset(volumes, rows["label"].to_numpy()), batch_size=args.batch_size, shuffle=False, pin_memory=True)
    run_dir = EXP_DIR / "runs/G1_flexict_cv" / f"seed{args.seed}"
    probability_columns = []
    checkpoint_records = []
    for fold in range(1, 6):
        checkpoint = run_dir / f"fold{fold}_seed{args.seed}_final.pt"
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        model = build_model(device)
        model.load_state_dict(state["model"], strict=True)
        probabilities = predict(model, loader, device)
        probability_columns.append(probabilities)
        checkpoint_records.append({"fold": fold, "checkpoint": str(checkpoint), "checkpoint_epoch": state.get("epochs_completed")})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    matrix = np.stack(probability_columns, axis=1)
    output = rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    for fold in range(1, 6):
        output[f"probability_fold{fold}"] = matrix[:, fold - 1]
    output["probability"] = matrix.mean(axis=1)
    output["prediction"] = (output["probability"] >= 0.5).astype(np.int64)
    output_path = run_dir / f"val_5fold_ensemble_seed{args.seed}.csv"
    output.to_csv(output_path, index=False)
    labels = output["label"].to_numpy(dtype=np.int64)
    probabilities = output["probability"].to_numpy(dtype=np.float64)
    metrics = classification_metrics(labels, probabilities, 0.5)
    metrics["bootstrap_auroc_95ci"] = maybe_bootstrap_auc(labels, probabilities, seed=args.seed + 100, n_boot=1000)
    payload = {
        "status": "COMPLETE",
        "seed": args.seed,
        "data_split": "original 40-case val, used only after all fold training",
        "n": len(output),
        "metrics_threshold_0_5": metrics,
        "checkpoints": checkpoint_records,
        "per_case_csv": str(output_path),
        "device": physical_device_record(device),
        "probability_definition": "arithmetic mean of five fold checkpoint probabilities, each fold trained without the case",
    }
    write_json(run_dir / f"val_5fold_ensemble_seed{args.seed}.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
