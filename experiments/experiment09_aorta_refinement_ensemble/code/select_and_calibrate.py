"""Finite Val40 blend, positive-slope Platt calibration, and a frozen threshold."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import ROOT, atomic_json, cases
from classification_metrics import metrics, score
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


def predictions(path, split):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    wanted = {row["id"]: int(row["label"]) for row in cases(split)}
    mapped = {row["case_id"]: row for row in rows}
    if set(mapped) != set(wanted):
        raise ValueError(f"prediction case IDs differ from {split} manifest for {path}")
    if any(int(mapped[key]["label"]) != label for key, label in wanted.items()):
        raise ValueError("prediction labels differ from the fixed case manifest")
    probabilities = {key: float(mapped[key]["probability"]) for key in wanted}
    logits = {key: float(mapped[key]["logit"]) if mapped[key].get("logit") else None
              for key in wanted}
    return probabilities, logits, wanted


def score_weights(weights, values, labels):
    probability = np.asarray(values).T @ weights
    return score(metrics(labels, probability))


def calibrate(calibration_logits, labels, input_kind):
    def nll(theta):
        slope, intercept = theta
        if slope <= 0:
            return 1e9
        pred = np.clip(slope * calibration_logits + intercept, -30, 30)
        return float((np.logaddexp(0, pred) - labels * pred).mean()
                     + 0.01 * ((slope - 1) ** 2 + intercept ** 2))
    fit = minimize(nll, [1.0, 0.0], method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-8})
    if not fit.success or fit.x[0] <= 0:
        raise ValueError("positive-slope calibration failed")
    return {"slope": float(fit.x[0]), "intercept": float(fit.x[1]),
            "input_kind": input_kind}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("NAME", "PREDICTIONS"), required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/G5_selection")
    parser.add_argument("--test", action="append", nargs=2, metavar=("NAME", "PREDICTIONS"))
    args = parser.parse_args()
    if not 1 <= len(args.candidate) <= 3:
        parser.error("choose one to three Val40 predictors")
    names = [name for name, _ in args.candidate]
    val_probabilities, val_logits, val_labels = [], [], None
    for name, source in args.candidate:
        values, logits, labels = predictions(Path(source), "val")
        if val_labels is not None and val_labels != labels:
            raise ValueError("Val40 candidate labels differ")
        val_labels = labels
        val_probabilities.append(np.asarray([values[key] for key in labels]))
        val_logits.append(np.asarray([logits[key] for key in labels], dtype=object))
    y_val = np.asarray(list(val_labels.values()), dtype=np.int64)
    if len(val_probabilities) == 1:
        weight_options = [np.ones(1)]
    elif len(val_probabilities) == 2:
        weight_options = [np.asarray([a, 1 - a]) for a in (0.25, 0.5, 0.75)]
    else:
        weight_options = [np.asarray([0.5, 0.25, 0.25]),
                          np.asarray([0.25, 0.5, 0.25]),
                          np.asarray([0.25, 0.25, 0.5])]
    table = []
    for weights in weight_options:
        probability = np.asarray(val_probabilities).T @ weights
        result = metrics(y_val, probability)
        raw_logits = (np.asarray(val_logits[0], dtype=np.float64)
                      if len(val_probabilities) == 1 and all(value is not None for value in val_logits[0])
                      else logit(np.clip(probability, 1e-12, 1 - 1e-12)))
        table.append({"weights": weights.tolist(), "metrics": result,
                      "raw_logit_auroc": float(roc_auc_score(y_val, raw_logits)),
                      "score": score(result)})
    chosen = max(table, key=lambda row: (row["score"],
                                          -sum(abs(w - 1 / len(names)) for w in row["weights"])))
    weights = np.asarray(chosen["weights"])
    raw = np.asarray(val_probabilities).T @ weights
    if len(val_probabilities) == 1 and all(value is not None for value in val_logits[0]):
        calibration_logits = np.asarray(val_logits[0], dtype=np.float64)
        calibration_input_kind = "raw_model_logit"
    else:
        calibration_logits = logit(np.clip(raw, 1e-12, 1 - 1e-12))
        calibration_input_kind = "logit_of_blended_probability"
    calibration = calibrate(calibration_logits, y_val, calibration_input_kind)
    calibrated = expit(calibration["slope"] * calibration_logits + calibration["intercept"])
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, calibrated])
    threshold_table = []
    for threshold in candidates:
        values = metrics(y_val, calibrated, float(threshold))
        threshold_table.append({"threshold": float(threshold), "metrics": values,
                                "score": score(values)})
    chosen_threshold = max(threshold_table,
                           key=lambda row: (row["score"], -abs(row["threshold"] - 0.5)))
    output = {"status": "COMPLETE", "selection_data": "Val40 only",
              "candidate_names": names, "blend_weights": weights.tolist(),
              "blend_search": table, "val40_raw_fixed_0_5": metrics(y_val, raw),
              "val40_raw_logit_auroc": float(roc_auc_score(y_val, calibration_logits)),
              "calibration": calibration, "val40_calibrated_fixed_0_5": metrics(y_val, calibrated),
              "threshold": chosen_threshold["threshold"],
              "val40_frozen_threshold_metrics": chosen_threshold["metrics"],
              "threshold_score": chosen_threshold["score"]}
    if args.test:
        supplied = dict(args.test)
        if set(supplied) != set(names):
            raise ValueError("provide one old-Test200 prediction file for every selected Val40 candidate")
        test_probabilities, test_logits, test_labels = [], [], None
        for name in names:
            values, logits, labels = predictions(Path(supplied[name]), "test")
            if test_labels is not None and labels != test_labels:
                raise ValueError("old-Test200 candidate labels differ")
            test_labels = labels
            test_probabilities.append(np.asarray([values[key] for key in labels]))
            test_logits.append(np.asarray([logits[key] for key in labels], dtype=object))
        y_test = np.asarray(list(test_labels.values()), dtype=np.int64)
        raw_test = np.asarray(test_probabilities).T @ weights
        if len(test_probabilities) == 1 and all(value is not None for value in test_logits[0]):
            test_calibration_logits = np.asarray(test_logits[0], dtype=np.float64)
        else:
            test_calibration_logits = logit(np.clip(raw_test, 1e-12, 1 - 1e-12))
        calibrated_test = expit(calibration["slope"] * test_calibration_logits
                                + calibration["intercept"])
        output["old_test200"] = {
            "evaluation_role": "permitted development tuning, not independent blind evaluation",
            "fixed_0_5": metrics(y_test, raw_test),
            "raw_logit_auroc": float(roc_auc_score(y_test, test_calibration_logits)),
            "calibrated_0_5": metrics(y_test, calibrated_test),
            "frozen_val40_threshold": metrics(y_test, calibrated_test, chosen_threshold["threshold"]),
            "test_labels_used_to_fit_calibration_or_threshold": False}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "selection.json", output)


if __name__ == "__main__":
    main()
