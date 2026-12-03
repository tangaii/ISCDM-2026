#!/usr/bin/env python3
"""Train frozen-feature FlexiCT patient classifiers with central or full-scan pooling."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)
from torch import nn
from torch.nn import functional as torch_f
from cohort import excluded_case_ids


EXP = Path(__file__).resolve().parents[1]
FEATURES = EXP / "runs/G5_diagnosis/features"
OUTPUT = EXP / "runs/G5_diagnosis/classifiers"
SEED = 0
STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def case_rows(split: str) -> list[dict[str, str]]:
    root = EXP.parents[1]
    excluded = excluded_case_ids()
    with (root / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["split"] == split and row["id"] not in excluded]


def atomic_save(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return sha256(path)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


class AttentionMIL(nn.Module):
    def __init__(self, input_width: int, pooling: str):
        super().__init__()
        self.pooling = pooling
        self.encoder = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, 256), nn.GELU())
        self.attention_v = nn.Linear(256, 128)
        self.attention_u = nn.Linear(256, 128)
        self.attention_score = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
                                  nn.Dropout(0.30), nn.Linear(128, 1))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        features = self.encoder(windows)
        if self.pooling == "central":
            pooled = features[len(features) // 2]
        else:
            scores = self.attention_score(torch.tanh(self.attention_v(features)) *
                                          torch.sigmoid(self.attention_u(features))).squeeze(1)
            weights = torch.softmax(scores, dim=0)
            pooled = torch.sum(weights[:, None] * features, dim=0)
        return self.head(pooled).reshape(())


def select_columns(features: np.ndarray, mode: str) -> np.ndarray:
    if mode == "ncct":
        return features[..., :864]
    if mode == "scta":
        return features[..., 864:1728]
    if mode == "fusion":
        return features
    raise ValueError(mode)


@torch.inference_mode()
def score_case(model: nn.Module, array_path: Path, mode: str, pooling: str,
               device: torch.device, variant: int = 0) -> float:
    features = np.load(array_path, mmap_mode="r", allow_pickle=False)
    selected = np.asarray(select_columns(features[min(variant, features.shape[0] - 1)], mode), dtype=np.float32)
    tensor = torch.from_numpy(selected).to(device)
    model.eval()
    return float(torch.sigmoid(model(tensor)).cpu())


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray, seed: int = 1707,
                      bootstrap_draws: int = 2000) -> dict:
    predictions = probabilities >= 0.5
    labels_int = labels.astype(np.int64)
    tn = int(np.sum((labels_int == 0) & (~predictions)))
    fp = int(np.sum((labels_int == 0) & predictions))
    fn = int(np.sum((labels_int == 1) & (~predictions)))
    tp = int(np.sum((labels_int == 1) & predictions))
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        selected = (probabilities >= lower) & (probabilities < lower + 0.1)
        if selected.any():
            ece += float(selected.mean() * abs(probabilities[selected].mean() - labels[selected].mean()))
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(bootstrap_draws):
        indices = rng.integers(0, len(labels_int), len(labels_int))
        sampled_labels = labels_int[indices]
        if np.unique(sampled_labels).size == 2:
            samples.append(roc_auc_score(sampled_labels, probabilities[indices]))
    return {"n": int(len(labels)), "auroc": float(roc_auc_score(labels_int, probabilities)),
            "auprc": float(average_precision_score(labels_int, probabilities)),
            "acc": float(accuracy_score(labels_int, predictions)), "sen": tp / max(tp + fn, 1),
            "spe": tn / max(tn + fp, 1), "f1": float(f1_score(labels_int, predictions, zero_division=0)),
            "brier": float(brier_score_loss(labels, probabilities)),
            "logloss": float(log_loss(labels, probabilities, labels=[0, 1])), "ece": ece,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "auroc_bootstrap_ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
            if samples else [None, None], "threshold": 0.5}


def evaluate_validation(model: nn.Module, mode: str, pooling: str,
                        rows: list[dict[str, str]], device: torch.device,
                        feature_root: Path = FEATURES) -> tuple[dict, list[dict]]:
    values = []
    predictions = []
    for row in rows:
        path = feature_root / "val/ncct" / f"{row['id']}.npy"
        probability = score_case(model, path, mode, pooling, device)
        values.append(probability)
        predictions.append({"id": row["id"], "label": int(row["label"]), "probability": probability})
    metrics = calculate_metrics(np.asarray([int(row["label"]) for row in rows], dtype=np.float64),
                                np.asarray(values, dtype=np.float64), bootstrap_draws=0)
    return metrics, predictions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ncct", "scta", "fusion"), required=True)
    parser.add_argument("--pooling", choices=("central", "mil"), required=True)
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--feature-root", type=Path, default=FEATURES)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--progress-path", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    train_rows = case_rows("train")
    val_rows = case_rows("val")
    if len(train_rows) != 158 or len(val_rows) != 40:
        raise ValueError(f"expected train158/val40, got {len(train_rows)}/{len(val_rows)}")
    feature_root = args.feature_root.resolve()
    output_root = args.output_root.resolve()
    missing = [row["id"] for row in train_rows + val_rows
               if not (feature_root / row["split"] / "ncct" / f"{row['id']}.npy").is_file()]
    if missing:
        raise FileNotFoundError(f"feature cache incomplete, first missing={missing[0]}")
    input_width = {"ncct": 864, "scta": 864, "fusion": 1792}[args.mode]
    model = AttentionMIL(input_width, args.pooling).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.02)
    name = f"{args.mode}_{args.pooling}" + ("_robust" if args.robust else "")
    output = output_root / name
    output.mkdir(parents=True, exist_ok=True)
    progress_path = args.progress_path or output / "progress.json"
    best_path, latest_path = output / "best.pt", output / "latest.pt"
    train_metadata = json.loads((feature_root / "train/ncct/complete.json").read_text(encoding="utf-8"))
    val_metadata = json.loads((feature_root / "val/ncct/complete.json").read_text(encoding="utf-8"))
    train_refiner_sha256 = train_metadata.get("refiner_sha256")
    validation_refiner_sha256 = val_metadata.get("refiner_sha256")
    if train_refiner_sha256 != validation_refiner_sha256:
        raise ValueError("train and validation feature caches use different refiner checkpoints")
    signature = {"mode": args.mode, "pooling": args.pooling, "robust_domain_variant_sampling": args.robust,
                 "input_width": input_width, "frozen_encoder": True,
                 "train_feature_manifest_sha256": sha256(feature_root / "train/ncct/complete.json"),
                 "validation_feature_manifest_sha256": sha256(feature_root / "val/ncct/complete.json"),
                 "train_feature_generator_sha256": train_metadata["generator_sha256"],
                 "validation_feature_generator_sha256": val_metadata["generator_sha256"],
                 "encoder_sha256": train_metadata["encoder_sha256"],
                 "train_feature_refiner_sha256": train_refiner_sha256,
                 "validation_feature_refiner_sha256": validation_refiner_sha256,
                 "seed": SEED,
                 "epochs_requested": args.epochs, "patience": args.patience}
    started = time.monotonic()
    best_auroc, best_logloss, best_epoch, stale, start_epoch = -1.0, float("inf"), 0, 0, 1
    if latest_path.is_file():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        if saved.get("signature") != signature:
            raise ValueError("latest checkpoint signature does not match this run")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        best_auroc = float(saved["best_auroc"])
        best_logloss = float(saved["best_logloss"])
        best_epoch = int(saved["best_epoch"])
        stale = int(saved["stale_epochs"])
        start_epoch = int(saved["epoch"]) + 1
        if saved.get("rng_torch") is not None:
            torch.set_rng_state(saved["rng_torch"])
    elif best_path.is_file():
        raise RuntimeError("best checkpoint exists without a latest recovery checkpoint")
    if start_epoch > args.epochs:
        saved_metrics = json.loads((output / "training.json").read_text(encoding="utf-8"))
        if saved_metrics.get("status") == "COMPLETE":
            print(json.dumps(saved_metrics, ensure_ascii=False), flush=True)
            return 0
    log = output / "epochs.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        torch.manual_seed(SEED + epoch)
        model.train()
        rng = np.random.default_rng(SEED + epoch)
        order = rng.permutation(len(train_rows))
        losses = []
        for index in order:
            row = train_rows[int(index)]
            path = feature_root / "train/ncct" / f"{row['id']}.npy"
            features = np.load(path, mmap_mode="r", allow_pickle=False)
            variant = int(rng.integers(0, features.shape[0])) if args.robust else 0
            selected = np.asarray(select_columns(features[variant], args.mode), dtype=np.float32)
            tensor = torch.from_numpy(selected).to(device)
            label = torch.tensor(float(row["label"]), device=device)
            optimizer.zero_grad(set_to_none=True)
            logit = model(tensor)
            loss = torch_f.binary_cross_entropy_with_logits(logit, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics, val_predictions = evaluate_validation(
            model, args.mode, args.pooling, val_rows, device, feature_root)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": val_metrics,
               "seconds": time.monotonic() - started,
               "ppu_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
               "physical_ppu": os.environ.get("PPU_DEVICE")}
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        improved = (val_metrics["auroc"] > best_auroc or
                    (val_metrics["auroc"] == best_auroc and val_metrics["logloss"] < best_logloss))
        if improved:
            best_auroc = val_metrics["auroc"]
            best_logloss = val_metrics["logloss"]
            best_epoch = epoch
            stale = 0
            rows = val_predictions
            temp_csv = output / ".val_predictions.csv.tmp"
            with temp_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", "label", "probability"])
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temp_csv, output / "val_predictions.csv")
        else:
            stale += 1
        checkpoint = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "best_auroc": best_auroc, "best_logloss": best_logloss, "best_epoch": best_epoch,
                      "stale_epochs": stale, "signature": signature, "rng_numpy": rng.bit_generator.state,
                      "rng_torch": torch.get_rng_state(), "val_metrics": val_metrics}
        atomic_save(latest_path, checkpoint)
        if improved:
            atomic_save(best_path, checkpoint)
        atomic_json(progress_path, {"status": "RUNNING",
                               "epoch_or_step": f"epoch={epoch}/{args.epochs}",
                               "checkpoint_path": str(latest_path), "best_epoch": best_epoch,
                               "best_validation_auroc": best_auroc, "stale_epochs": stale})
        print(f"{name} epoch={epoch}/{args.epochs} val_AUROC={val_metrics['auroc']:.4f} "
              f"val_SEN={val_metrics['sen']:.3f} val_SPE={val_metrics['spe']:.3f}", flush=True)
        if stale >= args.patience:
            break
        if STOP_REQUESTED:
            break
    if not best_path.is_file():
        raise RuntimeError("training stopped without a selected checkpoint")
    best_state = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"], strict=True)
    final_metrics, final_predictions = evaluate_validation(
        model, args.mode, args.pooling, val_rows, device, feature_root)
    final_metrics = calculate_metrics(np.asarray([int(row["label"]) for row in val_rows], dtype=np.float64),
                                      np.asarray([row["probability"] for row in final_predictions], dtype=np.float64))
    run_status = "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else "COMPLETE"
    atomic_json(output / "training.json", {"status": run_status, "selected_epoch": best_epoch,
                                            "epochs_run": min(args.epochs, max(start_epoch - 1, epoch)), "best_checkpoint": str(best_path),
                                            "best_checkpoint_sha256": sha256(best_path),
                                            "signature": signature, "val40": final_metrics,
                                            "elapsed_seconds": time.monotonic() - started,
                                            "val_predictions": final_predictions})
    atomic_json(progress_path, {"status": run_status, "epoch_or_step": "complete",
                           "checkpoint_path": str(best_path),
                           "best_epoch": best_epoch, "best_validation_auroc": best_auroc})
    print(json.dumps({"status": run_status, "name": name, "selected_epoch": best_epoch,
                      "val40": final_metrics, "best_checkpoint_sha256": sha256(best_path)},
                     ensure_ascii=False), flush=True)
    return 75 if STOP_REQUESTED else 0


if __name__ == "__main__":
    raise SystemExit(main())
