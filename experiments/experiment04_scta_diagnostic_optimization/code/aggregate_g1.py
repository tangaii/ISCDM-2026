#!/usr/bin/env python3
"""Merge completed strict-fold predictions and compute paired OOF metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
E04_DIR = CODE_DIR.parent
ROOT = E04_DIR.parents[1]
E03 = ROOT / "experiments/experiment03_aorta_generalization"
OUT = E04_DIR / "runs/G1_fold_safe_cv"

if str(ROOT / "experiments/experiment03_aorta_generalization/code") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT / "experiments/experiment03_aorta_generalization/code"))
from common_utils import classification_metrics, write_json  # noqa: E402


def bootstrap_metrics(labels: np.ndarray, values: dict[str, np.ndarray], seed: int = 104, n_boot: int = 2000) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    aucs = {name: [] for name in values}
    deltas = {(left, right): [] for left, right in (("R1", "R0"), ("R2", "R0"), ("R2", "R1"))}
    brier_deltas = {(left, right): [] for left, right in (("R1", "R0"), ("R2", "R0"), ("R2", "R1"))}
    for _ in range(n_boot):
        index = rng.integers(0, len(labels), len(labels))
        y = labels[index]
        if len(np.unique(y)) < 2:
            continue
        for name, prediction in values.items():
            aucs[name].append(float(roc_auc_score(y, prediction[index])))
        for left, right in deltas:
            deltas[(left, right)].append(aucs[left][-1] - aucs[right][-1])
            brier_deltas[(left, right)].append(float(np.mean((prediction_values[left][index] - y) ** 2) - np.mean((prediction_values[right][index] - y) ** 2)))
    ci = lambda xs: [float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))] if xs else [None, None]
    return {"n_boot": n_boot, "valid_bootstrap": len(aucs["R0"]), "auroc_ci95": {name: ci(vals) for name, vals in aucs.items()}, "paired_auroc_delta_ci95": {f"{left}-{right}": {"point": float(np.mean(values_delta)), "ci95": ci(values_delta)} for (left, right), values_delta in deltas.items()}, "paired_brier_delta_ci95": {f"{left}-{right}": {"point": float(np.mean(values_delta)), "ci95": ci(values_delta)} for (left, right), values_delta in brier_deltas.items()}}


def subgroup_table(frame: pd.DataFrame, column: str) -> dict[str, object]:
    output: dict[str, object] = {}
    for value, group in frame.groupby(column, dropna=False, sort=True):
        name = str(value)
        record: dict[str, object] = {"n": int(len(group)), "positive_n": int(group["label"].sum()), "negative_n": int((group["label"] == 0).sum())}
        for model, probability in (("R0", "probability_r0"), ("R1", "probability_r1"), ("R2", "probability_r2")):
            if group["label"].nunique() == 2:
                metrics = classification_metrics(group["label"].to_numpy(), group[probability].to_numpy(), 0.5)
                record[model] = {"auroc": metrics["auroc"], "sensitivity": metrics["sensitivity"], "specificity": metrics["specificity"], "fn": metrics["confusion_matrix_tn_fp_fn_tp"][2], "fp": metrics["confusion_matrix_tn_fp_fn_tp"][1]}
            else:
                prediction = (group[probability].to_numpy() >= 0.5).astype(int)
                labels = group["label"].to_numpy()
                record[model] = {"auroc": None, "sensitivity": None, "specificity": None, "fn": int(((labels == 1) & (prediction == 0)).sum()), "fp": int(((labels == 0) & (prediction == 1)).sum())}
        output[name] = record
    return output


def main() -> None:
    global prediction_values
    r0_path = E03 / "runs/G1_flexict_cv/seed0/oof_predictions_seed0.csv"
    r0 = pd.read_csv(r0_path).rename(columns={"probability": "probability_r0", "prediction": "prediction_r0"})
    r0["id"] = r0["id"].astype(str)
    fold_frames = []
    missing = []
    for fold in range(1, 6):
        path = OUT / f"fold{fold}" / "r1_scta_only/test_predictions.csv"
        path2 = OUT / f"fold{fold}" / "r2_ncct_scta_fusion/test_predictions.csv"
        if not path.is_file() or not path2.is_file():
            missing.append(fold)
            continue
        a = pd.read_csv(path)[["id", "probability"]].rename(columns={"probability": "probability_r1"})
        b = pd.read_csv(path2)[["id", "probability"]].rename(columns={"probability": "probability_r2"})
        fold_frames.append(a.merge(b, on="id", validate="one_to_one"))
    if missing:
        raise RuntimeError(f"G1 folds missing classifier predictions: {missing}")
    predictions = r0.merge(pd.concat(fold_frames, ignore_index=True), on="id", validate="one_to_one")
    if len(predictions) != 160 or predictions["id"].duplicated().any():
        raise RuntimeError("OOF merge did not produce 160 unique cases")
    for name in ("probability_r0", "probability_r1", "probability_r2"):
        predictions[name] = predictions[name].clip(0.0, 1.0)
    predictions["prediction_r1"] = (predictions["probability_r1"] >= 0.5).astype(int)
    predictions["prediction_r2"] = (predictions["probability_r2"] >= 0.5).astype(int)
    predictions.to_csv(OUT / "oof_predictions.csv", index=False)
    labels = predictions["label"].to_numpy(dtype=int)
    values = {"R0": predictions["probability_r0"].to_numpy(), "R1": predictions["probability_r1"].to_numpy(), "R2": predictions["probability_r2"].to_numpy()}
    prediction_values = values
    metrics = {name: classification_metrics(labels, values[name], 0.5) for name in values}
    bootstrap = bootstrap_metrics(labels, values)
    predictions["thickness_bin"] = pd.cut(predictions["spacing_z_nifti"], bins=[-np.inf, 0.5, 0.8, np.inf], labels=["<0.5mm", "0.5-0.8mm", ">=0.8mm"])
    error_analysis = {}
    for left, right in (("R0", "R1"), ("R0", "R2"), ("R1", "R2")):
        left_error = predictions[f"prediction_{left.lower()}"].ne(predictions["label"]) if left != "R0" else predictions["prediction_r0"].ne(predictions["label"])
        right_error = predictions[f"prediction_{right.lower()}"].ne(predictions["label"]) if right != "R0" else predictions["prediction_r0"].ne(predictions["label"])
        error_analysis[f"{left}_vs_{right}"] = {"left_only_error_ids": predictions.loc[left_error & ~right_error, "id"].tolist(), "right_only_error_ids": predictions.loc[right_error & ~left_error, "id"].tolist(), "both_error_ids": predictions.loc[left_error & right_error, "id"].tolist()}
    summary = {"status": "COMPLETE", "data_split": "160-case strict outer OOF", "n": 160, "models": {"R0": "E03 G1 NCCT-only classifier-only OOF reused verbatim", "R1": "fold-safe generator + sCTA-only FlexiCT", "R2": "fold-safe generator + NCCT+sCTA FlexiCT fusion"}, "metrics_threshold_0_5": metrics, "bootstrap": bootstrap, "error_analysis": error_analysis, "equipment": subgroup_table(predictions, "equipment"), "thickness": subgroup_table(predictions, "thickness_bin"), "source_contract": {"generator_outer_train_only": True, "outer_test_cta_opened": False, "outer_test_used_for_training_selection": False, "r0_is_classifier_only": True}}
    write_json(OUT / "per_fold_metrics.json", {"folds": [{"fold": fold, "r1": json.loads((OUT / f"fold{fold}/r1_scta_only/metrics.json").read_text()), "r2": json.loads((OUT / f"fold{fold}/r2_ncct_scta_fusion/metrics.json").read_text())} for fold in range(1, 6)]})
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "error_analysis.json", error_analysis)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
