"""Create the prespecified equal-probability ensemble for three matched seeds."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from classification_metrics import metrics
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {row["case_id"]: row for row in rows}
    if len(values) != len(rows):
        raise ValueError(f"duplicate patient rows in {path}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--predictions", nargs=3, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = [read_predictions(path) for path in args.predictions]
    identifiers = set(models[0])
    if any(set(model) != identifiers for model in models[1:]):
        raise ValueError("seed prediction case IDs differ")
    rows = []
    matrices = []
    for case_id in sorted(identifiers):
        source_rows = [model[case_id] for model in models]
        labels = {int(row["label"]) for row in source_rows}
        if len(labels) != 1:
            raise ValueError(f"label mismatch for {case_id}")
        probabilities = np.asarray([float(row["probability"]) for row in source_rows])
        logits = np.asarray([float(row["logit"]) for row in source_rows])
        mean_probability = float(probabilities.mean())
        row = {"case_id": case_id, "label": labels.pop(), "probability": mean_probability,
               "logit": float(logit(np.clip(mean_probability, 1e-12, 1 - 1e-12))),
               "seed503_probability": probabilities[0], "seed1208_probability": probabilities[1],
               "seed2026_probability": probabilities[2],
               "seed503_logit": logits[0], "seed1208_logit": logits[1], "seed2026_logit": logits[2],
               "equipment": source_rows[0]["equipment"],
               "hospital": source_rows[0]["hospital"], "spacing_z_mm": source_rows[0]["spacing_z_mm"]}
        rows.append(row)
        matrices.append((probabilities, logits))
    probabilities = np.asarray([row["probability"] for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    logits_by_seed = np.asarray([item[1] for item in matrices]).T
    probs_by_seed = np.asarray([item[0] for item in matrices])
    correct_ensemble = ((probabilities >= 0.5) == labels)
    complement = {}
    for index, seed in enumerate((503, 1208, 2026)):
        individual_correct = ((probs_by_seed[:, index] >= 0.5) == labels)
        complement[str(seed)] = {
            "ensemble_correct_seed_wrong": int((correct_ensemble & ~individual_correct).sum()),
            "ensemble_wrong_seed_correct": int((~correct_ensemble & individual_correct).sum())}
    auc_logit = [float(roc_auc_score(labels, logits_by_seed[i])) for i in range(3)]
    summary = {
        "status": "COMPLETE", "split": args.split, "n": len(rows),
        "weights": [1 / 3, 1 / 3, 1 / 3], "threshold": 0.5,
        "metrics": metrics(labels, probabilities),
        "seed_logit_auroc": {str(seed): auc_logit[i] for i, seed in enumerate((503, 1208, 2026))},
        "ensemble_probability_auroc": float(roc_auc_score(labels, probabilities)),
        "probability_correlation": np.corrcoef(probs_by_seed.T).tolist(),
        "error_complementarity_at_0_5": complement,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(__import__("json").dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
