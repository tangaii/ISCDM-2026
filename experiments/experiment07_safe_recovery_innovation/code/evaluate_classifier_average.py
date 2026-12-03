#!/usr/bin/env python3
"""Evaluate one prespecified equal-probability average on permitted Test200."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)


def read_predictions(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["case_id"].removesuffix("_plain_0000"):
              float(row["dissection_probability"]) for row in rows}
    if len(result) != len(rows) or not np.isfinite(list(result.values())).all():
        raise ValueError(f"invalid or duplicated probability in {path}")
    return result


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = probabilities >= 0.5
    tp = int(np.sum((labels == 1) & predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & (~predicted)))
    tn = int(np.sum((labels == 0) & (~predicted)))
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "acc": float(accuracy_score(labels, predicted)),
        "sen": tp / max(tp + fn, 1), "spe": tn / max(tn + fp, 1),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "logloss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "confusion_matrix_tn_fp_fn_tp": [tn, fp, fn, tp],
    }


def paired_auc_delta(labels: np.ndarray, first: np.ndarray, second: np.ndarray,
                     seed: int = 1707, draws: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(draws):
        indices = rng.integers(0, len(labels), len(labels))
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size == 2:
            differences.append(roc_auc_score(sampled_labels, first[indices]) -
                               roc_auc_score(sampled_labels, second[indices]))
    return {"delta_auroc": float(roc_auc_score(labels, first) - roc_auc_score(labels, second)),
            "paired_bootstrap_ci95": [float(np.quantile(differences, 0.025)),
                                       float(np.quantile(differences, 0.975))],
            "seed": seed, "draws": draws}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.cases.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    baseline = read_predictions(args.baseline)
    candidate = read_predictions(args.candidate)
    identifiers = [row["id"] for row in rows]
    if len(identifiers) != 200 or len(set(identifiers)) != 200:
        raise ValueError("expected the fixed 200-case permitted development set")
    if set(identifiers) != set(baseline) or set(identifiers) != set(candidate):
        raise ValueError("prediction IDs do not match the fixed Test200 cohort")
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    baseline_values = np.asarray([baseline[identifier] for identifier in identifiers])
    candidate_values = np.asarray([candidate[identifier] for identifier in identifiers])
    average = 0.5 * (baseline_values + candidate_values)
    result = {
        "status": "COMPLETE",
        "evaluation_data": "old Test200 permitted development set",
        "ensemble": "single prespecified equal average of G1 and G4 probabilities",
        "threshold": 0.5,
        "cases": 200,
        "metrics": {"G1": metrics(labels, baseline_values),
                    "G4": metrics(labels, candidate_values),
                    "equal_average": metrics(labels, average)},
        "paired_auroc": {
            "average_minus_G1": paired_auc_delta(labels, average, baseline_values),
            "average_minus_G4": paired_auc_delta(labels, average, candidate_values),
        },
        "label_access": "only after both complete inference prediction files were fixed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
