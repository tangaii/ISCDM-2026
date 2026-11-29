#!/usr/bin/env python3
"""Align patient-level validation probabilities and summarize classifiers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common_utils import classification_metrics, maybe_bootstrap_auc, write_json

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]


def load_probability(path: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"id", "patient_group", "label", "probability"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"{path} missing {sorted(missing)}")
    frame = frame[["id", "patient_group", "label", "probability"]].copy()
    frame["prediction"] = (frame["probability"].astype(float) >= 0.5).astype(np.int64)
    frame["id"] = frame["id"].astype(str)
    frame = frame.rename(columns={"probability": f"{name}_probability", "prediction": f"{name}_prediction"})
    return frame


def summarize(name: str, frame: pd.DataFrame) -> dict:
    labels = frame["label"].to_numpy(dtype=np.int64)
    probabilities = frame[f"{name}_probability"].to_numpy(dtype=np.float64)
    metrics = classification_metrics(labels, probabilities, 0.5)
    metrics["bootstrap_auroc_95ci"] = maybe_bootstrap_auc(labels, probabilities, seed=3100 + len(name), n_boot=1000)
    return metrics


def main() -> None:
    paths = {
        "e02_seed0": PROJECT_ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/runs/seed0/val_case_probabilities.csv",
        "e02_seed1": PROJECT_ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/runs/seed1/val_case_probabilities.csv",
        "e03_g1_ensemble": EXP_DIR / "runs/G1_flexict_cv/seed0/val_5fold_ensemble_seed0.csv",
        "e03_g3_scta": EXP_DIR / "runs/G3_scta_only/val_case_probabilities.csv",
        "e03_g4_fusion": EXP_DIR / "runs/G4_ncct_scta_fusion/val_case_probabilities.csv",
    }
    merged = None
    for name, path in paths.items():
        part = load_probability(path, name)
        merged = part if merged is None else merged.merge(part, on=["id", "patient_group", "label"], how="inner", validate="one_to_one")
    if merged is None or len(merged) != 40 or merged["id"].nunique() != 40:
        raise RuntimeError("classification comparison does not align exactly 40 validation IDs")
    results = {}
    for name in paths:
        results[name] = summarize(name, merged)
    pairwise = {}
    names = list(paths)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            left_pred = merged[f"{left}_prediction"].to_numpy()
            right_pred = merged[f"{right}_prediction"].to_numpy()
            left_prob = merged[f"{left}_probability"].to_numpy(dtype=float)
            right_prob = merged[f"{right}_probability"].to_numpy(dtype=float)
            pairwise[f"{left}__vs__{right}"] = {
                "prediction_agreement": float(np.mean(left_pred == right_pred)),
                "mean_absolute_probability_difference": float(np.mean(np.abs(left_prob - right_prob))),
                "error_intersection_ids": merged.loc[(left_pred != merged["label"].to_numpy()) & (right_pred != merged["label"].to_numpy()), "id"].astype(str).tolist(),
                "left_error_ids": merged.loc[left_pred != merged["label"].to_numpy(), "id"].astype(str).tolist(),
                "right_error_ids": merged.loc[right_pred != merged["label"].to_numpy(), "id"].astype(str).tolist(),
            }
    metadata = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    metadata = metadata[metadata["split"].eq("val")][["id", "equipment", "sex", "age", "scan_coverage_mm"]].copy()
    subgroup_frame = merged.merge(metadata, on="id", how="left", validate="one_to_one")
    subgroups = {}
    for column in ("equipment", "sex"):
        subgroups[column] = {}
        for value, subset in subgroup_frame.groupby(column, dropna=False, observed=True):
            subgroups[column][str(value)] = {name: summarize(name, subset) for name in paths}
    output = {
        "status": "COMPLETE",
        "data_split": "40-case original val, all probability files aligned by id and patient_group",
        "models": results,
        "pairwise": pairwise,
        "subgroups": subgroups,
        "interpretation": "These 40-case comparisons are internal validation. They do not replace the 160-case G1 OOF result.",
    }
    write_json(EXP_DIR / "runs/classification_comparison.json", output)
    merged.to_csv(EXP_DIR / "runs/classification_comparison_per_case.csv", index=False)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
