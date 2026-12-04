"""Paired bootstrap summaries for fixed patient level generation or classification outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score


def generation_rows(path: Path, candidate: str):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            case_id = record["case_id"]
            if candidate in record.get("candidates", {}):
                value = record["candidates"][candidate]
            elif candidate == "G2-C" and "metrics" in record:
                value = record["metrics"]
            else:
                raise KeyError(f"candidate {candidate} is missing for {case_id}")
            rows[case_id] = value
    if not rows:
        raise ValueError(f"no generation rows in {path}")
    return rows


def classification_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {row["case_id"]: row for row in rows}
    if len(values) != len(rows) or not values:
        raise ValueError(f"invalid classification predictions {path}")
    return values


def interval(values):
    return {"mean": float(np.mean(values)), "ci95": [float(np.quantile(values, .025)),
                                                       float(np.quantile(values, .975))]}


def generation(a_name, a_path, b_name, b_path, output, n_boot, seed):
    a, b = generation_rows(a_path, a_name), generation_rows(b_path, b_name)
    ids = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise ValueError(f"generation case sets differ: {len(ids)}/{len(a)}/{len(b)}")
    keys = ["roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d"]
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    result = {"status": "COMPLETE", "kind": "generation", "n": len(ids),
              "bootstrap": n_boot, "seed": seed, "a": a_name, "b": b_name,
              "difference_definition": "A minus B, patient paired bootstrap"}
    for key in keys:
        diff = np.asarray([a[c][key] - b[c][key] for c in ids], dtype=np.float64)
        result[key] = {"paired_mean_difference": float(diff.mean()),
                       "bootstrap_difference": interval(diff[index].mean(axis=1))}
    # Include optional expanded ROI metrics when both files contain them.
    optional = sorted(set(a[ids[0]]) & set(b[ids[0]]) &
                     {key for key in a[ids[0]] if key.startswith(("roi_4mm_", "roi_dilated_"))})
    for key in optional:
        diff = np.asarray([a[c][key] - b[c][key] for c in ids], dtype=np.float64)
        result[key] = {"paired_mean_difference": float(diff.mean()),
                       "bootstrap_difference": interval(diff[index].mean(axis=1))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def classification(a_path, b_path, output, n_boot, seed):
    a, b = classification_rows(a_path), classification_rows(b_path)
    ids = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise ValueError(f"classification case sets differ: {len(ids)}/{len(a)}/{len(b)}")
    labels = np.asarray([int(a[c]["label"]) for c in ids], dtype=np.int64)
    if any(int(a[c]["label"]) != int(b[c]["label"]) for c in ids):
        raise ValueError("classification labels differ")
    pa = np.asarray([float(a[c]["probability"]) for c in ids])
    pb = np.asarray([float(b[c]["probability"]) for c in ids])
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n_boot:
        sample = rng.integers(0, len(ids), size=len(ids))
        if len(np.unique(labels[sample])) == 2:
            draws.append(sample)
    draw = np.asarray(draws)
    auc_a, auc_b, acc_a, acc_b = [], [], [], []
    for sample in draw:
        auc_a.append(roc_auc_score(labels[sample], pa[sample]))
        auc_b.append(roc_auc_score(labels[sample], pb[sample]))
        acc_a.append(accuracy_score(labels[sample], pa[sample] >= .5))
        acc_b.append(accuracy_score(labels[sample], pb[sample] >= .5))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "COMPLETE", "kind": "classification", "n": len(ids),
              "bootstrap": n_boot, "seed": seed,
              "difference_definition": "A minus B, patient paired bootstrap",
              "fixed_0_5": {"a": {"auroc": float(roc_auc_score(labels, pa)),
                                    "accuracy": float(accuracy_score(labels, pa >= .5))},
                            "b": {"auroc": float(roc_auc_score(labels, pb)),
                                  "accuracy": float(accuracy_score(labels, pb >= .5))},
                            "auroc_difference": interval(np.asarray(auc_a) - np.asarray(auc_b)),
                            "accuracy_difference": interval(np.asarray(acc_a) - np.asarray(acc_b))}}
    a_correct, b_correct = (pa >= .5) == labels, (pb >= .5) == labels
    result["error_complement"] = {"a_correct_b_wrong": int((a_correct & ~b_correct).sum()),
                                   "a_wrong_b_correct": int((~a_correct & b_correct).sum())}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("generation", "classification"), required=True)
    parser.add_argument("--a", nargs=2, required=True, metavar=("NAME", "PATH"))
    parser.add_argument("--b", nargs=2, required=True, metavar=("NAME", "PATH"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=9009)
    args = parser.parse_args()
    if args.kind == "generation":
        generation(args.a[0], Path(args.a[1]), args.b[0], Path(args.b[1]), args.output,
                   args.bootstrap, args.seed)
    else:
        classification(Path(args.a[1]), Path(args.b[1]), args.output, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
