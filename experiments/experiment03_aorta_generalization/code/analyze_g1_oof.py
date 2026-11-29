#!/usr/bin/env python3
"""Summarize fixed-threshold G1 OOF errors and patient subgroups."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]

from common_utils import classification_metrics, write_json  # noqa: E402


def summarize_groups(rows: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    groups = []
    for value, subset in rows.groupby(column, dropna=False, observed=True):
        metrics = classification_metrics(
            subset["label"].to_numpy(dtype=np.int64),
            subset["probability"].to_numpy(dtype=np.float64),
            0.5,
        )
        groups.append({"group": str(value), **metrics})
    return groups


def main() -> None:
    run_dir = EXP_DIR / "runs/G1_flexict_cv/seed0"
    predictions = pd.read_csv(run_dir / "oof_predictions_seed0.csv")
    metadata = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    metadata = metadata[metadata["split"].eq("train")].copy()
    folds = json.loads((EXP_DIR / "configs/g1_folds_seed0.json").read_text(encoding="utf-8"))
    case_to_fold = {
        str(case_id): int(fold["fold"])
        for fold in folds["folds"]
        for case_id in fold["test_ids"]
    }
    predictions["fold"] = predictions["id"].astype(str).map(case_to_fold)
    # The OOF file keeps equipment and spacing for traceability. Drop those
    # duplicate audit columns before joining the authoritative case table so
    # subgroup names remain stable and the merge stays one-to-one.
    prediction_join = predictions.drop(columns=["equipment", "spacing_z_nifti"], errors="ignore")
    merged = prediction_join.merge(metadata, on=["id", "patient_group", "label"], how="left", validate="one_to_one")
    if merged["fold"].isna().any() or merged["equipment"].isna().any():
        raise RuntimeError("OOF rows failed one-to-one metadata or fold alignment")
    errors = merged[merged["prediction"].ne(merged["label"])].copy()
    errors["error_type"] = np.where(errors["label"].eq(1), "false_negative", "false_positive")
    error_columns = ["id", "label", "probability", "prediction", "fold", "equipment", "spacing_z_nifti", "age", "sex"]
    error_records = errors[error_columns + ["error_type"]].sort_values(["error_type", "probability"]).to_dict("records")
    bins = [-np.inf, 50, 60, 70, 80, np.inf]
    merged["age_bin"] = pd.cut(merged["age"], bins=bins, right=False).astype(str)
    merged["coverage_bin"] = pd.qcut(merged["scan_coverage_mm"], q=4, duplicates="drop").astype(str)
    payload = {
        "status": "COMPLETE",
        "data_split": "160-case train OOF, fixed threshold 0.5",
        "n": int(len(merged)),
        "unique_ids": int(merged["id"].nunique()),
        "overall": classification_metrics(
            merged["label"].to_numpy(dtype=np.int64),
            merged["probability"].to_numpy(dtype=np.float64),
            0.5,
        ),
        "error_count": int(len(errors)),
        "false_positive_ids": errors.loc[errors["error_type"].eq("false_positive"), "id"].astype(str).tolist(),
        "false_negative_ids": errors.loc[errors["error_type"].eq("false_negative"), "id"].astype(str).tolist(),
        "error_cases": error_records,
        "subgroups": {
            "equipment": summarize_groups(merged, "equipment"),
            "sex": summarize_groups(merged, "sex"),
            "age_bin": summarize_groups(merged, "age_bin"),
            "scan_coverage_quartile": summarize_groups(merged, "coverage_bin"),
        },
        "fold_metrics": json.loads((run_dir / "summary_seed0.json").read_text(encoding="utf-8"))["folds"],
        "interpretation": "Subgroups are descriptive and are not independent external validation. AUROC is null when a subgroup has one label only.",
    }
    write_json(run_dir / "oof_diagnostics_seed0.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
