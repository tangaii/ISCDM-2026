"""Compare raw, temperature-scaled and positive-Platt predictions by case ID."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from classification_metrics import metrics, score
from common import ROOT, cases, atomic_json, write_csv


def load(path: Path, split: str):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {row["id"]: int(row["label"]) for row in cases(split)}
    mapped = {row["case_id"]: row for row in rows}
    if set(mapped) != set(expected) or len(mapped) != len(rows):
        raise ValueError(f"case IDs differ from fixed {split} manifest in {path}")
    if any(int(mapped[key]["label"]) != label for key, label in expected.items()):
        raise ValueError(f"labels differ from fixed {split} manifest in {path}")
    logits = np.asarray([float(mapped[key]["logit"]) for key in expected], dtype=np.float64)
    labels = np.asarray(list(expected.values()), dtype=np.int64)
    identifiers = list(expected)
    return identifiers, labels, logits


def calibration_loss(parameters, logits, labels, intercept):
    if intercept:
        slope, offset = parameters
        if slope <= 0:
            return 1e9
        calibrated = slope * logits + offset
        penalty = 0.01 * ((slope - 1) ** 2 + offset**2)
    else:
        log_temperature = parameters[0]
        calibrated = logits * np.exp(-log_temperature)
        penalty = 0.01 * log_temperature**2
    return float(np.mean(np.logaddexp(0.0, calibrated) - labels * calibrated) + penalty)


def fit_temperature(logits, labels):
    result = minimize(calibration_loss, np.zeros(1), args=(logits, labels, False), method="Nelder-Mead",
                      options={"maxiter": 3000, "xatol": 1e-10})
    if not result.success:
        raise RuntimeError(f"temperature fit failed: {result.message}")
    return float(np.exp(result.x[0]))


def fit_platt(logits, labels):
    result = minimize(calibration_loss, np.asarray([1.0, 0.0]), args=(logits, labels, True),
                      method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-10})
    if not result.success or result.x[0] <= 0:
        raise RuntimeError(f"positive Platt fit failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


def choose_threshold(labels, probability):
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, probability])
    results = [(score(metrics(labels, probability, float(threshold))),
                -abs(float(threshold) - 0.5), float(threshold)) for threshold in candidates]
    return max(results)[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", nargs=3, metavar=("NAME", "VAL_CSV", "TEST_CSV"),
                        required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/calibration_comparison.json")
    args = parser.parse_args()
    report = {"status": "COMPLETE", "calibration_fit": "Val40 only",
              "old_test_role": "development ranking, not blind evaluation", "models": {}}
    patient_results = []
    for name, val_path, test_path in args.model:
        val_ids, y_val, val_logit = load(Path(val_path), "val")
        test_ids, y_test, test_logit = load(Path(test_path), "test")
        temperature = fit_temperature(val_logit, y_val)
        slope, intercept = fit_platt(val_logit, y_val)
        val_probabilities = {
            "raw": expit(val_logit),
            "temperature": expit(val_logit / temperature),
            "positive_platt": expit(slope * val_logit + intercept),
        }
        test_probabilities = {
            "raw": expit(test_logit),
            "temperature": expit(test_logit / temperature),
            "positive_platt": expit(slope * test_logit + intercept),
        }
        thresholds = {key: choose_threshold(y_val, values) for key, values in val_probabilities.items()}
        output = {"temperature": temperature, "positive_platt": {"slope": slope, "intercept": intercept},
                  "val40": {}, "old_test200": {}}
        for method in val_probabilities:
            output["val40"][method] = {"fixed_0_5": metrics(y_val, val_probabilities[method]),
                                       "threshold": thresholds[method],
                                       "frozen_threshold": metrics(y_val, val_probabilities[method],
                                                                    thresholds[method])}
            output["old_test200"][method] = {"fixed_0_5": metrics(y_test, test_probabilities[method]),
                                             "frozen_val40_threshold": metrics(
                                                 y_test, test_probabilities[method], thresholds[method])}
        output["raw_logit_auroc"] = float(roc_auc_score(y_test, test_logit))
        report["models"][name] = output
        for identifier, label, logit, probs in zip(test_ids, y_test, test_logit,
                                                    zip(*(test_probabilities[k] for k in test_probabilities))):
            patient_results.append({"case_id": identifier, "label": int(label), "model": name,
                                    "logit": float(logit), "raw_probability": float(probs[0]),
                                    "temperature_probability": float(probs[1]),
                                    "platt_probability": float(probs[2]),
                                    "platt_threshold": thresholds["positive_platt"],
                                    "platt_class": int(probs[2] >= thresholds["positive_platt"])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    write_csv(args.output.with_name("calibrated_patient_predictions.csv"), patient_results)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
