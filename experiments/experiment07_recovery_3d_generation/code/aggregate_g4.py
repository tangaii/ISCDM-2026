"""Aggregate strict outer-fold G4 predictions on eligible development patients."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aggregate_classification import bootstrap_auc, metrics
from experiment import E04, RUNS, dev_cases, excluded_train_ids, folds, write_csv, write_json
from common_utils import classification_metrics, train_only_youden


OUT = RUNS / "G4_fold_safe_cv"
EXPECTED = {case_id for case_id, row in dev_cases().items() if row["split"] == "train"}
EXCLUDED = excluded_train_ids()


def load_new(mode: str) -> pd.DataFrame:
    folder = "scta_only" if mode == "scta" else "fusion"
    rows = []
    for fold, _, held in folds(dev_cases()):
        path = OUT / f"fold{fold}" / folder / "test_predictions.csv"
        frame = pd.read_csv(path)
        if set(frame.id) != set(held) or len(frame) != len(held):
            raise RuntimeError(f"fold {fold} held predictions do not match the fixed outer fold")
        rows.append(frame.assign(fold=fold))
    merged = pd.concat(rows, ignore_index=True)
    if merged.id.duplicated().any() or set(merged.id) != EXPECTED:
        raise RuntimeError(f"G4 {mode} OOF coverage failure")
    return merged.sort_values("id").reset_index(drop=True)


def matched_history() -> pd.DataFrame:
    frame = pd.read_csv(E04 / "runs/G1_fold_safe_cv/oof_predictions.csv")
    frame = frame[~frame.id.isin(EXCLUDED)].copy()
    if set(frame.id) != EXPECTED:
        raise RuntimeError("historical OOF predictions do not match the eligible G4 cohort")
    return frame.sort_values("id").reset_index(drop=True)


def paired_auc_delta(labels, left, right, seed=41, draws=5000):
    labels = np.asarray(labels, dtype=np.int64)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    observed = float(roc_auc_score(labels, left) - roc_auc_score(labels, right))
    rng = np.random.default_rng(seed)
    values = []
    for indices in rng.integers(0, len(labels), size=(draws, len(labels))):
        sample = labels[indices]
        if np.unique(sample).size < 2:
            continue
        values.append(roc_auc_score(sample, left[indices]) - roc_auc_score(sample, right[indices]))
    return {"difference_left_minus_right": observed,
            "bootstrap_ci95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))]}


def grouped_metrics(frame: pd.DataFrame, column: str, group_name: str):
    grouped = []
    for key, sub in frame.groupby(group_name, dropna=False, observed=True):
        if sub.empty:
            continue
        labels = sub.label.to_numpy(dtype=np.int64)
        result = classification_metrics(labels, sub[column].to_numpy(dtype=np.float64), 0.5)
        if np.unique(labels).size < 2:
            result["auroc"] = None
        result["group"] = str(key)
        grouped.append(result)
    return grouped


def main():
    hist = matched_history()
    scta = load_new("scta")
    fusion = load_new("fusion")
    g2_scta = pd.read_csv(RUNS / "G2_domain_flexict/oof_predictions_scta.csv").set_index("id").loc[sorted(EXPECTED)].reset_index()
    g2_fusion = pd.read_csv(RUNS / "G2_domain_flexict/oof_predictions_fusion.csv").set_index("id").loc[sorted(EXPECTED)].reset_index()
    comparison = hist[["id", "label", "equipment", "spacing_z_nifti", "probability_r0", "probability_r1", "probability_r2"]].copy()
    comparison = comparison.merge(scta[["id", "fold", "probability"]].rename(columns={"probability": "g4_scta"}), on="id", validate="one_to_one")
    comparison = comparison.merge(fusion[["id", "probability"]].rename(columns={"probability": "g4_fusion"}), on="id", validate="one_to_one")
    comparison = comparison.merge(g2_scta[["id", "probability"]].rename(columns={"probability": "g2_scta"}), on="id", validate="one_to_one")
    comparison = comparison.merge(g2_fusion[["id", "probability"]].rename(columns={"probability": "g2_fusion"}), on="id", validate="one_to_one")
    write_csv(OUT / "oof_comparison.csv", comparison.to_dict("records"))

    models = {}
    probability_columns = {
        "e04_r0_ncct": "probability_r0", "e04_r1_scta": "probability_r1", "e04_r2_fusion": "probability_r2",
        "g2_a_scta_2epoch_generator": "g2_scta", "g2_b_fusion_2epoch_generator": "g2_fusion",
        "g4_c1_scta_8epoch_generator": "g4_scta", "g4_c2_fusion_8epoch_generator": "g4_fusion",
    }
    labels = comparison.label.to_numpy(dtype=np.int64)
    for name, column in probability_columns.items():
        probs = comparison[column].to_numpy(dtype=np.float64)
        model_metrics = metrics(comparison, probs)
        model_metrics["paired_auc_delta_vs_e04_r2"] = paired_auc_delta(labels, probs, comparison.probability_r2)
        model_metrics["threshold_0_5"] = classification_metrics(labels, probs, .5)
        threshold = float(train_only_youden(labels, probs))
        model_metrics["youden_threshold_development_only"] = threshold
        model_metrics["calibrated_threshold_metrics"] = classification_metrics(labels, probs, threshold)
        model_metrics["device_metrics_threshold_0_5"] = grouped_metrics(comparison.assign(p=probs), "p", "equipment")
        comparison["spacing_bin"] = pd.cut(comparison.spacing_z_nifti.astype(float), bins=[-np.inf, .8, 1.5, 2.5, np.inf],
                                             labels=["<0.8", "0.8-<1.5", "1.5-<2.5", ">=2.5"], right=False)
        model_metrics["spacing_metrics_threshold_0_5"] = grouped_metrics(comparison.assign(p=probs), "p", "spacing_bin")
        models[name] = model_metrics

    labels = comparison.label.to_numpy(dtype=np.int64)
    errors = {}
    for name, col in probability_columns.items():
        errors[name] = set(comparison.loc[(comparison[col] >= .5).astype(int) != labels, "id"])
    error_intersections = {}
    names = list(errors)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            error_intersections[f"{left}__{right}"] = {
                "intersection_n": len(errors[left] & errors[right]),
                "union_n": len(errors[left] | errors[right]),
                "shared_error_ids": sorted(errors[left] & errors[right]),
            }
    paired_comparisons = {
        "g4_c2_fusion_minus_e04_r0_ncct": paired_auc_delta(labels, comparison.g4_fusion, comparison.probability_r0),
        "g4_c2_fusion_minus_e04_r2_fusion": paired_auc_delta(labels, comparison.g4_fusion, comparison.probability_r2),
        "g4_c1_scta_minus_e04_r1_scta": paired_auc_delta(labels, comparison.g4_scta, comparison.probability_r1),
        "g4_c2_fusion_minus_g4_c1_scta": paired_auc_delta(labels, comparison.g4_fusion, comparison.g4_scta),
    }
    write_json(OUT / "oof_summary.json", {
        "status": "COMPLETE", "n": len(comparison), "positive_n": int(labels.sum()),
        "excluded_train_count": len(EXCLUDED),
        "fold_held_sizes": {str(fold): len(held) for fold, _, held in folds(dev_cases())},
        "generator_initialization": "official CTA-GAN checkpoint, patient-level pretraining roster not verifiable",
        "models": models,
        "paired_auc_comparisons": paired_comparisons,
        "error_intersections_threshold_0_5": error_intersections,
    })
    print(json.dumps({name: {key: value for key, value in row.items() if key in {"auroc", "auprc", "accuracy", "sensitivity", "specificity", "f1", "brier_score", "log_loss", "ece_10bin", "bootstrap_auc_ci95"}} for name, row in models.items()}, indent=2))


if __name__ == "__main__":
    main()
