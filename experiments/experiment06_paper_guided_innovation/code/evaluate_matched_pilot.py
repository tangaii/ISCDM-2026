"""Pool the fixed fold-1/2 diagnostic pilot predictions and paired AUC intervals."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUTPUT = RUNS / "G1_fold_safe_cv_kd/pooled_two_fold_metrics.json"


def read_predictions(paths: list[Path]) -> dict[str, dict[str, float]]:
    predictions = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                case_id = row.get("id", row.get("case_id"))
                if not case_id or case_id in predictions:
                    raise ValueError(f"missing or duplicate patient ID in {path}: {case_id}")
                predictions[case_id] = {
                    "label": int(row["label"]),
                    "probability": float(row["probability"]),
                }
    return predictions


def ece_10bin(labels: np.ndarray, probabilities: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    result = 0.0
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = (probabilities >= lower) & (
            probabilities <= upper if index == 9 else probabilities < upper
        )
        if selected.any():
            result += selected.mean() * abs(
                probabilities[selected].mean() - labels[selected].mean()
            )
    return float(result)


def summarize(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = probabilities >= 0.5
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)),
        "positive_n": int(labels.sum()),
        "threshold": 0.5,
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(labels, predicted)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "ece_10bin": ece_10bin(labels, probabilities),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }


def paired_auc_bootstrap(
    labels: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    iterations: int = 5000,
    seed: int = 2061201,
) -> dict:
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(iterations):
        sample = rng.integers(0, len(labels), len(labels))
        sampled_labels = labels[sample]
        if np.unique(sampled_labels).size < 2:
            continue
        differences.append(
            roc_auc_score(sampled_labels, left[sample])
            - roc_auc_score(sampled_labels, right[sample])
        )
    return {
        "delta_left_minus_right": float(roc_auc_score(labels, left) - roc_auc_score(labels, right)),
        "ci95": [float(value) for value in np.quantile(differences, [0.025, 0.975])],
        "n_boot": iterations,
        "valid_bootstrap": len(differences),
        "seed": seed,
    }


def main() -> None:
    folds = (1, 2)
    sources = {
        "R0_ncct_only": [
            RUNS / f"G4_cta_teacher_kd_controls/fold{fold}/ncct_only/test_predictions.csv"
            for fold in folds
        ],
        "R1_scta_only": [
            RUNS / f"G1_fold_safe_cv_controls/fold{fold}/scta_only/test_predictions.csv"
            for fold in folds
        ],
        "R2_fusion": [
            RUNS / f"G1_fold_safe_cv_controls/fold{fold}/fusion/test_predictions.csv"
            for fold in folds
        ],
        "R3_teacher_kd": [
            RUNS / f"G1_fold_safe_cv_kd/fold{fold}/student_predictions.csv"
            for fold in folds
        ],
    }
    records = {name: read_predictions(paths) for name, paths in sources.items()}
    common_ids = sorted(set.intersection(*(set(values) for values in records.values())))
    if len(common_ids) != 63:
        raise ValueError(f"expected 63 matched fold-1/2 patients, found {len(common_ids)}")
    labels = np.asarray([records["R0_ncct_only"][case_id]["label"] for case_id in common_ids])
    for model_records in records.values():
        model_labels = np.asarray([model_records[case_id]["label"] for case_id in common_ids])
        if not np.array_equal(labels, model_labels):
            raise ValueError("matched prediction sources disagree on patient labels")

    probabilities = {
        name: np.asarray([model_records[case_id]["probability"] for case_id in common_ids])
        for name, model_records in records.items()
    }
    output = {name: summarize(labels, values) for name, values in probabilities.items()}
    output["n"] = len(common_ids)
    output["folds"] = list(folds)
    output["generator_source"] = "G1 fold-safe outer-train-only CTA-GAN checkpoints"
    output["paired_auc_differences"] = {
        "R1_scta_only-R0_ncct_only": paired_auc_bootstrap(
            labels, probabilities["R1_scta_only"], probabilities["R0_ncct_only"]
        ),
        "R2_fusion-R0_ncct_only": paired_auc_bootstrap(
            labels, probabilities["R2_fusion"], probabilities["R0_ncct_only"], seed=2061202
        ),
        "R3_teacher_kd-R2_fusion": paired_auc_bootstrap(
            labels, probabilities["R3_teacher_kd"], probabilities["R2_fusion"], seed=2061203
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
