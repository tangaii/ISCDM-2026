"""Evaluate a merged val-only prediction CSV against the fixed val40 labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)

from experiment import dev_cases


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ece_10bin(labels: np.ndarray, probabilities: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    result = 0.0
    for index in range(10):
        left, right = edges[index], edges[index + 1]
        selected = (probabilities >= left) & (probabilities <= right if index == 9 else probabilities < right)
        if np.any(selected):
            result += float(selected.mean()) * abs(float(labels[selected].mean()) - float(probabilities[selected].mean()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    cases = dev_cases()
    val_cases = {case_id: row for case_id, row in cases.items() if row["split"] == "val"}
    with args.predictions.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["case_id"] for row in rows]
    if len(rows) != 40 or len(set(ids)) != 40 or set(ids) != set(val_cases):
        raise RuntimeError("prediction CSV does not contain exactly the fixed val40 cases")
    for row in rows:
        if row["status"] != "COMPLETE" or not (args.predictions.parent / row["scta_file"]).is_file():
            raise RuntimeError(f"incomplete val prediction row: {row['case_id']}")
    labels = np.asarray([val_cases[case_id]["label"] for case_id in ids], dtype=np.int64)
    probabilities = np.asarray([float(row["probability"]) for row in rows], dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise RuntimeError("val prediction probabilities are invalid")
    predicted = probabilities >= args.threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    safe = np.clip(probabilities, 1e-7, 1 - 1e-7)
    result = {
        "status": "COMPLETE",
        "split": "fixed val40; train158 development protocol",
        "n": len(rows),
        "threshold": args.threshold,
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, safe, labels=[0, 1])),
        "ece_10bin": ece_10bin(labels, probabilities),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
        "prediction_csv_sha256": sha256(args.predictions),
        "generator_sha256": rows[0]["generator_sha256"],
        "classifier_sha256": rows[0]["classifier_sha256"],
        "test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
