"""Aggregate fold-isolated patient predictions and compare development references."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiment import E03, E04, RUNS, dev_cases, excluded_train_ids, folds, read_json, write_csv, write_json
from flexict_cv import classification_metrics
from common_utils import train_only_youden


def bootstrap_auc(labels, probabilities, seed=19, draws=4000):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = []
    for indices in rng.integers(0, len(labels), size=(draws, len(labels))):
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        values.append(roc_auc_score(sampled_labels, probabilities[indices]))
    if not values:
        return None
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def youden_threshold(labels, probabilities):
    # Use the project's fixed development-only tie breaking rule. It chooses
    # the threshold closest to 0.5 among equal Youden optima.
    return float(train_only_youden(np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64)))


def fold_records(mode):
    records = []
    for fold in range(1, 6):
        path = RUNS / "G2_domain_flexict" / f"fold{fold}" / ("scta_only" if mode == "scta" else "fusion") / "test_predictions.csv"
        frame = pd.read_csv(path)
        frame["fold"] = fold
        records.append(frame)
    merged = pd.concat(records, ignore_index=True)
    if merged.id.duplicated().any():
        raise RuntimeError(f"duplicate OOF IDs for {mode}")
    expected = {case_id for case_id, case in dev_cases().items() if case["split"] == "train"}
    if set(merged.id) != expected:
        raise RuntimeError(f"OOF coverage mismatch for {mode}: {len(merged)} vs {len(expected)}")
    return merged.sort_values("id").reset_index(drop=True)


def historical_reference():
    path = E04 / "runs/G1_fold_safe_cv/oof_predictions.csv"
    frame = pd.read_csv(path)
    return frame[~frame.id.isin(excluded_train_ids())].copy().sort_values("id").reset_index(drop=True)


def metrics(frame, probability):
    labels = frame.label.to_numpy(dtype=np.int64)
    values = np.asarray(probability, dtype=np.float64)
    result = classification_metrics(labels, values)
    result["bootstrap_auc_ci95"] = bootstrap_auc(labels, values)
    result["youden_threshold_development_only"] = youden_threshold(labels, values)
    threshold = result["youden_threshold_development_only"]
    calibrated = classification_metrics(labels, values, threshold=float(threshold))
    result["calibrated_threshold_metrics"] = calibrated
    return result


def main():
    out = RUNS / "G2_domain_flexict"
    out.mkdir(parents=True, exist_ok=True)
    historical = historical_reference()
    summary = {"n": len(historical), "excluded_train_count": len(excluded_train_ids()), "models": {}}
    for mode, column in (("scta", "probability"), ("fusion", "probability")):
        frame = fold_records(mode)
        write_csv(out / f"oof_predictions_{mode}.csv", frame.to_dict("records"))
        summary["models"][mode] = metrics(frame, frame[column].to_numpy())
    for name, column in (("e04_r0", "probability_r0"), ("e04_r1", "probability_r1"), ("e04_r2", "probability_r2")):
        summary["models"][name] = metrics(historical, historical[column].to_numpy())
    comparison = []
    scta = pd.read_csv(out / "oof_predictions_scta.csv").set_index("id")
    fusion = pd.read_csv(out / "oof_predictions_fusion.csv").set_index("id")
    ref = historical.set_index("id")
    for case_id in sorted(ref.index):
        comparison.append({
            "id": case_id,
            "label": int(ref.loc[case_id, "label"]),
            "e04_r0": float(ref.loc[case_id, "probability_r0"]),
            "e04_r1": float(ref.loc[case_id, "probability_r1"]),
            "e04_r2": float(ref.loc[case_id, "probability_r2"]),
            "g2_scta": float(scta.loc[case_id, "probability"]),
            "g2_fusion": float(fusion.loc[case_id, "probability"]),
        })
    write_csv(out / "oof_comparison.csv", comparison)
    write_json(out / "oof_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
