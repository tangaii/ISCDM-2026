#!/usr/bin/env python3
"""Evaluate a frozen full-scan FlexiCT MIL classifier on one selected split."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PROJECT = EXP.parents[1]
sys.path.insert(0, str(HERE))
from train_window_mil import AttentionMIL, calculate_metrics, score_case


def load_rows(split: str) -> list[dict[str, str]]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["split"] == split and row["id"] not in {"CT202202080242", "CT202208040959"}]


def test_case_ids() -> list[str]:
    plain_dir = PROJECT / "训练验证" / "test" / "plain"
    case_ids = []
    suffixes = ("_plain_0000.nii.gz", "_plain_0000.nii")
    for path in sorted(plain_dir.iterdir()):
        if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
            continue
        for suffix in suffixes:
            if path.name.endswith(suffix):
                case_ids.append(path.name[:-len(suffix)])
                break
        else:
            raise ValueError(f"unexpected NCCT filename in test/plain: {path.name}")
    return case_ids


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    return calculate_metrics(labels, probabilities, bootstrap_draws=2000)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature-root", type=Path, default=EXP / "runs/G5_diagnosis/features")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    signature = checkpoint["signature"]
    classifier = AttentionMIL(int(signature["input_width"]), signature["pooling"]).to(device)
    classifier.load_state_dict(checkpoint["model"], strict=True)
    classifier.eval()
    if args.split == "test":
        case_ids = test_case_ids()
    else:
        with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
            case_ids = [row["id"] for row in csv.DictReader(stream)
                        if row["split"] == args.split and row["id"] not in {"CT202202080242", "CT202208040959"}]
    feature_root = args.feature_root.resolve() / args.split / "ncct"
    blind_predictions = []
    for index, case_id in enumerate(case_ids, 1):
        path = feature_root / f"{case_id}.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
        probability = score_case(classifier, path, signature["mode"], signature["pooling"], device)
        blind_predictions.append({"id": case_id, "probability": probability,
                                  "prediction": int(probability >= 0.5)})
        if index % 25 == 0 or index == len(case_ids):
            print(f"{args.split} classifier inference {index}/{len(case_ids)}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / f"{args.split}_predictions_blind.csv"
    temporary = predictions_path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(blind_predictions[0]))
        writer.writeheader()
        writer.writerows(blind_predictions)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, predictions_path)

    rows = load_rows(args.split)
    rows_by_id = {row["id"]: row for row in rows}
    if set(rows_by_id) != set(case_ids):
        raise ValueError("case manifest changed between inference and evaluation")
    rows = [rows_by_id[case_id] for case_id in case_ids]
    labels = [int(row["label"]) for row in rows]
    scores = [float(row["probability"]) for row in blind_predictions]
    predictions = [{**blind, "label": int(row["label"]), "hospital": row["hospital"],
                    "equipment": row["equipment"], "spacing_z_nifti": row["spacing_z_nifti"]}
                   for row, blind in zip(rows, blind_predictions)]
    label_array = np.asarray(labels, dtype=np.int64)
    score_array = np.asarray(scores, dtype=np.float64)
    groups = {"overall": np.ones(len(rows), dtype=bool)}
    for field in ("equipment", "hospital"):
        for value in sorted({row[field] for row in rows}):
            groups[f"{field}={value}"] = np.asarray([row[field] == value for row in rows])
    spacing = np.asarray([float(row["spacing_z_nifti"]) for row in rows])
    spacing_bins = [("<0.8", -np.inf, 0.8), ("0.8-<1.5", 0.8, 1.5),
                    ("1.5-<2.5", 1.5, 2.5), (">=2.5", 2.5, np.inf)]
    for label, lower, upper in spacing_bins:
        groups[f"spacing_z_nifti={label}"] = (spacing >= lower) & (spacing < upper)
    subgroup_metrics = {}
    for name, selection in groups.items():
        selected_labels = label_array[selection]
        if not len(selected_labels):
            continue
        selected_scores = score_array[selection]
        if np.unique(selected_labels).size == 2:
            subgroup_metrics[name] = metric_values(selected_labels, selected_scores)
        else:
            predictions_binary = selected_scores >= 0.5
            subgroup_metrics[name] = {"n": int(len(selected_labels)), "auroc": None,
                                      "acc": float(accuracy_score(selected_labels, predictions_binary)),
                                      "positive_count": int(selected_labels.sum())}
    summary = {"status": "COMPLETE", "split": args.split, "n": len(rows),
               "metrics_fixed_threshold_0_5": metric_values(label_array, score_array),
               "subgroups": subgroup_metrics, "threshold": 0.5,
               "checkpoint": str(args.checkpoint.resolve()), "signature": signature,
               "prediction_input": "NCCT-derived full-scan FlexiCT feature cache",
               "frozen_blind_predictions_csv": str(predictions_path.resolve()),
               "target_read_for_evaluation_after_inference": args.split == "test"}
    evaluated_predictions_path = args.output_dir / f"{args.split}_predictions_evaluated.csv"
    temporary = evaluated_predictions_path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, evaluated_predictions_path)
    metrics_path = args.output_dir / f"{args.split}_metrics.json"
    temp_metrics = metrics_path.with_suffix(".tmp")
    temp_metrics.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                            encoding="utf-8")
    os.replace(temp_metrics, metrics_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
