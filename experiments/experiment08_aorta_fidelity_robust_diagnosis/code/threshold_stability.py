"""Five-fold old-Test200 threshold stability diagnostic on frozen predictions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import atomic_json
from classification_metrics import metrics, score
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["case_id"])
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    raw = np.asarray([float(row["probability"]) for row in rows], dtype=np.float64)
    selection = __import__("json").loads(args.calibration.read_text())
    calibration = selection["calibration"]
    if calibration.get("input_kind") == "raw_model_logit":
        source_logits = np.asarray([float(row["logit"]) for row in rows], dtype=np.float64)
    else:
        source_logits = logit(np.clip(raw, 1e-12, 1 - 1e-12))
    calibrated = expit(calibration["slope"] * source_logits + calibration["intercept"])
    thresholds = np.unique(np.r_[np.arange(0.10, 0.901, 0.025), 0.5])
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=503)
    fold_results = []
    held_out = np.zeros(len(rows), dtype=np.int8)
    for fold, (train, validation) in enumerate(splitter.split(calibrated, labels), 1):
        candidates = [{"threshold": float(threshold),
                       "metrics": metrics(labels[train], calibrated[train], float(threshold))}
                      for threshold in thresholds]
        chosen = max(candidates, key=lambda entry: (
            score(entry["metrics"]), -abs(entry["threshold"] - 0.5)))
        result = metrics(labels[validation], calibrated[validation], chosen["threshold"])
        held_out[validation] = calibrated[validation] >= chosen["threshold"]
        fold_results.append({"fold": fold, "train_n": len(train), "holdout_n": len(validation),
                             "threshold": chosen["threshold"], "holdout_metrics": result})
    pooled = {
        "n": int(len(labels)),
        "acc": float((held_out == labels).mean()),
        "sen": float(((held_out == 1) & (labels == 1)).sum() / max(1, (labels == 1).sum())),
        "spe": float(((held_out == 0) & (labels == 0)).sum() / max(1, (labels == 0).sum())),
        "fold_threshold_min": float(min(row["threshold"] for row in fold_results)),
        "fold_threshold_median": float(np.median([row["threshold"] for row in fold_results])),
        "fold_threshold_max": float(max(row["threshold"] for row in fold_results)),
    }
    output = {"status": "COMPLETE", "role": "old-Test200 threshold stability diagnostic",
              "folds": fold_results, "pooled_out_of_fold_classification": pooled,
              "fixed_0_5_calibrated": metrics(labels, calibrated, 0.5),
              "val40_frozen_threshold": float(selection["threshold"]),
              "val40_frozen_threshold_metrics": metrics(labels, calibrated, float(selection["threshold"])),
              "model_retraining": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, output)


if __name__ == "__main__":
    main()
