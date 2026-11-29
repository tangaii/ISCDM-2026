#!/usr/bin/env python3
"""Report fixed-0.5 and train-calibrated metrics for case-level CSV predictions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data import read_cases
from metrics import binary_metrics, youden_threshold


def read_predictions(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["id"]: float(row["probability"]) for row in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-predictions", type=Path, required=True)
    parser.add_argument("--train-calibration-predictions", type=Path, help="optional train-split probabilities for threshold calibration")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    val_cases = read_cases(("val",))
    val_probabilities = read_predictions(args.val_predictions)
    if set(val_probabilities) != {case.case_id for case in val_cases}:
        raise ValueError("validation prediction IDs must exactly match the 40-case validation set")
    labels = np.asarray([case.label for case in val_cases], dtype=np.int64)
    probabilities = np.asarray([val_probabilities[case.case_id] for case in val_cases], dtype=np.float64)
    if args.train_calibration_predictions:
        train_cases = read_cases(("train",))
        train_probabilities = read_predictions(args.train_calibration_predictions)
        if set(train_probabilities) != {case.case_id for case in train_cases}:
            raise ValueError("calibration predictions must cover train IDs and exclude validation/test IDs")
        threshold = youden_threshold(
            [case.label for case in train_cases],
            [train_probabilities[case.case_id] for case in train_cases],
        )
        threshold_source = "Youden-J maximization on train-split probabilities from the selected checkpoint; in-sample calibration, not OOF"
    else:
        threshold = 0.5
        threshold_source = "no train-split calibration probabilities supplied, so the reported comparison uses fixed 0.5"
    result = {
        "split": "val",
        "n_cases": len(val_cases),
        "threshold_source": threshold_source,
        "fixed_0_5": binary_metrics(labels, probabilities, 0.5),
        "train_calibrated": binary_metrics(labels, probabilities, threshold),
        "probability_summary": {
            "min": float(probabilities.min()),
            "p25": float(np.quantile(probabilities, 0.25)),
            "median": float(np.median(probabilities)),
            "p75": float(np.quantile(probabilities, 0.75)),
            "max": float(probabilities.max()),
        },
        "val_predictions": str(args.val_predictions),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
