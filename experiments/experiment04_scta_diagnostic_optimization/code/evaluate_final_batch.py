#!/usr/bin/env python3
"""Evaluate already-produced final inference JSONs against the fixed val labels."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROOT = HERE.parents[2]
E03 = ROOT / "experiments/experiment03_aorta_generalization/code"
sys.path.insert(0, str(E03))
from common_utils import classification_metrics, maybe_bootstrap_auc, write_json  # noqa: E402


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-dir", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=("val",))
    args = parser.parse_args()
    table = pd.read_csv(ROOT / "selected_cases.csv")
    table = table[table["split"].eq(args.split)][["id", "label", "equipment", "spacing_z_nifti"]].copy()
    rows = []
    for path in sorted(args.json_dir.glob("CT*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"id": payload["case_id"], "probability": payload["dissection_probability"], "prediction": payload["binary_prediction_threshold_0_5"], "synthetic_cta": payload["synthetic_cta"], "inference_seconds": payload["inference_seconds"]})
    predictions = pd.DataFrame(rows).merge(table, on="id", validate="one_to_one")
    if len(predictions) != len(table):
        raise RuntimeError(f"inference count {len(predictions)} != fixed val count {len(table)}")
    metrics = classification_metrics(predictions["label"].to_numpy(), predictions["probability"].to_numpy(), 0.5)
    metrics["bootstrap_auroc_95ci"] = maybe_bootstrap_auc(predictions["label"].to_numpy(), predictions["probability"].to_numpy(), seed=404, n_boot=2000)
    predictions.to_csv(args.json_dir / "val_predictions_with_labels_for_evaluation.csv", index=False)
    result = {"status": "COMPLETE", "data_split": "40-case fixed val evaluation after NCCT-only batch inference", "n": len(predictions), "metrics_threshold_0_5": metrics, "mean_inference_seconds": float(predictions["inference_seconds"].mean()), "total_inference_seconds": float(predictions["inference_seconds"].sum()), "source_contract": "labels joined only after inference for evaluation", "equipment": {str(value): {"n": int(len(group)), "positive_n": int(group.label.sum()), "negative_n": int((group.label == 0).sum())} for value, group in predictions.groupby("equipment", dropna=False)}, "predictions_csv": str(args.json_dir / "val_predictions_with_labels_for_evaluation.csv")}
    write_json(args.json_dir / "val_evaluation.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
