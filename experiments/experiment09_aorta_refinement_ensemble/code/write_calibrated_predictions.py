"""Save patient-level raw and frozen-calibrated predictions from a selection record."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from classification_metrics import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path,
                        help="selection.json or frozen system_config.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    calibration = selection["calibration"]
    threshold = float(selection.get("threshold", selection.get("frozen_threshold")))
    with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("patient prediction input is empty or has duplicate IDs")
    output_rows = []
    labels, probabilities, logits = [], [], []
    for row in rows:
        probability = float(row["probability"])
        raw_logit = float(row["logit"]) if row.get("logit") not in (None, "") else float(
            logit(np.clip(probability, 1e-12, 1 - 1e-12)))
        calibration_input = (raw_logit if calibration["input_kind"] == "raw_model_logit"
                             else float(logit(np.clip(probability, 1e-12, 1 - 1e-12))))
        calibrated = float(expit(float(calibration["slope"]) * calibration_input
                                 + float(calibration["intercept"])))
        label = int(row["label"])
        labels.append(label)
        probabilities.append(probability)
        logits.append(raw_logit)
        output_rows.append({**row, "raw_logit_auc_value": raw_logit,
                            "predicted_label_0_5": int(probability >= .5),
                            "calibrated_probability": calibrated,
                            "calibrated_predicted_label_0_5": int(calibrated >= .5),
                            "frozen_threshold": threshold,
                            "frozen_predicted_label": int(calibrated >= threshold)})
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    summary = {"n": len(rows), "raw_probability_metrics_0_5": metrics(y, p),
               "raw_logit_auroc": float(roc_auc_score(y, z)),
               "calibrated_probability_metrics_0_5": metrics(
                   y, [r["calibrated_probability"] for r in output_rows]),
               "calibrated_frozen_threshold_metrics": metrics(
                   y, [r["calibrated_probability"] for r in output_rows], threshold),
               "threshold": threshold, "calibration": calibration,
               "selection_data": selection.get("selection_data", selection.get("threshold_selection_split")),
               "rows": str(args.output.resolve())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
