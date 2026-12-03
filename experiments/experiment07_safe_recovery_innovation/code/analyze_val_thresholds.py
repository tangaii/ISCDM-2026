#!/usr/bin/env python3
"""Select one Youden threshold on val40 and apply it unchanged to old Test200."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)


EXP = Path(__file__).resolve().parents[1]
CANDIDATES = {
    "R2_deltafusion_central": {
        "val": EXP / "runs/G5_diagnosis/classifiers/fusion_central/val_predictions.csv",
        "test": EXP / "runs/G5_diagnosis/test200_evaluation/R2_deltafusion_central/test_predictions_evaluated.csv",
    },
    "R4_deltafusion_fullscan_mil_robust": {
        "val": EXP / "runs/G5_diagnosis/classifiers/fusion_mil_robust/val_predictions.csv",
        "test": EXP / "runs/G5_diagnosis/test200_evaluation/R4_deltafusion_fullscan_mil_robust/test_predictions_evaluated.csv",
    },
}


def read_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return (np.asarray([int(row["label"]) for row in rows], dtype=np.int64),
            np.asarray([float(row["probability"]) for row in rows], dtype=np.float64))


def fixed_threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predictions = scores >= threshold
    tp = int(np.sum((labels == 1) & predictions))
    fp = int(np.sum((labels == 0) & predictions))
    fn = int(np.sum((labels == 1) & ~predictions))
    tn = int(np.sum((labels == 0) & ~predictions))
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "n": int(len(labels)), "threshold": float(threshold),
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "acc": float(accuracy_score(labels, predictions)),
        "sen": sensitivity, "spe": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def choose_youden_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    unique = np.unique(scores)
    candidates = [0.0, 1.0, 0.5]
    candidates.extend(float((left + right) / 2.0) for left, right in zip(unique[:-1], unique[1:]))
    evaluated = [(fixed_threshold_metrics(labels, scores, threshold), threshold)
                 for threshold in candidates]
    metrics, threshold = max(evaluated,
                             key=lambda item: (item[0]["sen"] + item[0]["spe"],
                                               -abs(item[1] - 0.5)))
    return threshold, metrics


def main() -> int:
    results = {}
    for name, paths in CANDIDATES.items():
        val_labels, val_scores = read_predictions(paths["val"])
        test_labels, test_scores = read_predictions(paths["test"])
        threshold, val_metrics = choose_youden_threshold(val_labels, val_scores)
        results[name] = {
            "threshold_source": "val40 Youden J, ties choose threshold closest to 0.5",
            "threshold_selected_on_val40": threshold,
            "val40_at_selected_threshold": val_metrics,
            "oldTest200_at_fixed_threshold_0_5": fixed_threshold_metrics(test_labels, test_scores, 0.5),
            "oldTest200_at_val_selected_threshold": fixed_threshold_metrics(test_labels, test_scores, threshold),
            "test_used_to_select_threshold": False,
        }
    output = EXP / "runs/G5_diagnosis/test200_evaluation/val_threshold_analysis.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps({"status": "COMPLETE_WITH_LIMITATIONS", "candidates": results},
                                    indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"status": "COMPLETE_WITH_LIMITATIONS", "output": str(output),
                      "thresholds": {name: value["threshold_selected_on_val40"]
                                     for name, value in results.items()}}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
