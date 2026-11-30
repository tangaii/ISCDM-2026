"""One-time frozen evaluation of the 200-case local external reference set."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from sklearn.metrics import roc_auc_score

from common_generation_metrics import generation_metrics
from common_utils import classification_metrics
from experiment import AUDIT, ROOT, RUNS, read_json, sha256, write_csv, write_json


def bootstrap_auc(labels, probabilities, seed=79, draws=5000):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = []
    for indices in rng.integers(0, len(labels), size=(draws, len(labels))):
        sampled = labels[indices]
        if np.unique(sampled).size < 2:
            continue
        values.append(roc_auc_score(sampled, probabilities[indices]))
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] if values else None


def bootstrap_metric_ci(labels, probabilities, threshold=0.5, seed=113, draws=5000):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    rng = np.random.default_rng(seed)
    names = ("auroc", "accuracy", "sensitivity", "specificity", "f1", "brier_score", "log_loss", "ece_10bin")
    values = {name: [] for name in names}
    for indices in rng.integers(0, len(labels), size=(draws, len(labels))):
        result = classification_metrics(labels[indices], probabilities[indices], threshold)
        for name in names:
            metric = result[name]
            if metric is not None:
                values[name].append(float(metric))
    return {name: [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
            if samples else None for name, samples in values.items()}


def generation_row(prediction, target, plain, spacing):
    overall = generation_metrics(prediction, target)
    # This is the same geometric central-box proxy used for G1 development,
    # explicitly labeled proxy rather than a segmentation-derived ROI.
    h, w = plain.shape[:2]
    width_h = min(h, round(120 / float(spacing[0])))
    width_w = min(w, round(120 / float(spacing[1])))
    hs, ws = (h - width_h) // 2, (w - width_w) // 2
    box = (slice(hs, hs + width_h), slice(ws, ws + width_w), slice(None))
    proxy = generation_metrics(prediction[box], target[box])
    return {
        "mae_hu": overall["mae_hu"], "psnr_db": overall["psnr_db"], "ssim_local_3d": overall["ssim_local_3d"],
        "proxy_mae_hu": proxy["mae_hu"], "proxy_psnr_db": proxy["psnr_db"], "proxy_ssim_local_3d": proxy["ssim_local_3d"],
        "enhancement_error_hu": float(np.mean(np.abs((prediction - plain) - (target - plain)), dtype=np.float64)),
        "mean_scta_minus_ncct_hu": float(np.mean(prediction - plain, dtype=np.float64)),
    }


def grouped(rows, key):
    result = {}
    for value in sorted({str(row[key]) for row in rows}):
        subset = [row for row in rows if str(row[key]) == value]
        labels = np.asarray([row["label"] for row in subset], dtype=np.int64)
        probs = np.asarray([row["probability"] for row in subset], dtype=np.float64)
        metrics = classification_metrics(labels, probs, 0.5)
        metrics["auroc_bootstrap_ci95"] = bootstrap_auc(labels, probs)
        if np.unique(labels).size < 2:
            metrics["auroc"] = None
        result[value] = {"n": len(subset), **metrics}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-frozen-evaluation", action="store_true")
    args = parser.parse_args()
    if not args.allow_frozen_evaluation:
        raise RuntimeError("external evaluation requires explicit post-freeze flag")
    config = read_json(args.config)
    if config.get("external_evaluation_status") != "FROZEN_PREDICTIONS_ONLY":
        raise RuntimeError("frozen config does not authorize post-freeze evaluation")
    if sha256(args.predictions) != config["submission"]["predictions_sha256"]:
        raise RuntimeError("prediction CSV changed after freeze")
    audit = read_json(AUDIT)
    test_cases = {row["id"]: row for row in audit["cases"] if row["split"] == "test"}
    with args.predictions.open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    if set(row["case_id"] for row in predictions) != set(test_cases) or len(predictions) != 200:
        raise RuntimeError("prediction CSV does not cover exactly the audited test set")
    labels_csv = ROOT / "selected_cases.csv"
    labels = {}
    with labels_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                labels[row["id"]] = int(row["label"])
    if set(labels) != set(test_cases):
        raise RuntimeError("test labels do not match audited cases")

    selected = {}
    with labels_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                selected[row["id"]] = row
    rows = []
    for item in predictions:
        case_id = item["case_id"]
        audit_case = test_cases[case_id]
        plain_path = ROOT / audit_case["plain"]["path"]
        enhance_path = ROOT / audit_case["enhance"]["path"]
        plain_image = nib.as_closest_canonical(nib.load(plain_path))
        target_image = nib.as_closest_canonical(nib.load(enhance_path))
        pred_image = nib.as_closest_canonical(nib.load(args.config.parent / "submission/scta" / item["scta_file"]))
        plain = np.asarray(plain_image.dataobj, dtype=np.float32)
        target = np.asarray(target_image.dataobj, dtype=np.float32)
        prediction = np.asarray(pred_image.dataobj, dtype=np.float32)
        if plain.shape != target.shape or prediction.shape != plain.shape or not np.allclose(plain_image.affine, pred_image.affine, atol=1e-5):
            raise RuntimeError(f"geometry mismatch for {case_id}")
        generation = generation_row(prediction, target, plain, audit_case["plain"]["canonical_spacing_mm"])
        age_text = selected[case_id]["age"].strip()
        age = float(age_text) if age_text else None
        age_bin = "unknown" if age is None else "<50" if age < 50 else "50-64" if age < 65 else "65-74" if age < 75 else ">=75"
        rows.append({"id": case_id, "label": labels[case_id], "probability": float(item["probability"]),
                     "equipment": audit_case["equipment"], "hospital": audit_case["hospital"],
                     "spacing_z_nifti": float(audit_case["spacing_z_nifti"]),
                     "age": age, "age_bin": age_bin, "sex": selected[case_id]["sex"],
                     **generation})

    rows.sort(key=lambda row: row["id"])
    write_csv(args.output.parent / "per_case.csv", rows)
    labels_array = np.asarray([row["label"] for row in rows], dtype=np.int64)
    probabilities = np.asarray([row["probability"] for row in rows], dtype=np.float64)
    metrics = classification_metrics(labels_array, probabilities, 0.5)
    metrics["bootstrap_ci95"] = bootstrap_metric_ci(labels_array, probabilities, 0.5)
    threshold = float(config["inference"]["calibrated_threshold_development_oof"])
    metrics["calibrated_threshold_development_oof"] = threshold
    metrics["calibrated_threshold_metrics"] = classification_metrics(labels_array, probabilities, threshold)
    metrics["calibrated_threshold_bootstrap_ci95"] = bootstrap_metric_ci(labels_array, probabilities, threshold, seed=127)
    metrics["tn_fp_fn_tp"] = metrics["confusion_matrix_tn_fp_fn_tp"]
    summary = {
        "status": "COMPLETE", "external_set": "test", "n": len(rows),
        "prediction_csv_sha256": sha256(args.predictions), "metrics_classification": metrics,
        "generation_means": {key: float(np.mean([row[key] for row in rows])) for key in
                              ("mae_hu", "psnr_db", "ssim_local_3d", "proxy_mae_hu", "proxy_psnr_db", "proxy_ssim_local_3d", "enhancement_error_hu", "mean_scta_minus_ncct_hu")},
        "by_equipment": grouped(rows, "equipment"), "by_hospital": grouped(rows, "hospital"),
        "by_age_bin": grouped(rows, "age_bin"), "by_sex": grouped(rows, "sex"),
        "by_spacing_bin": grouped([{**row, "spacing_bin": "<0.8" if row["spacing_z_nifti"] < .8 else "0.8-<1.5" if row["spacing_z_nifti"] < 1.5 else "1.5-<2.5" if row["spacing_z_nifti"] < 2.5 else ">=2.5"} for row in rows], "spacing_bin"),
        "protocol": "canonical RAS, HU clip [-1000,3000], PSNR data range 4000, 7^3 local 3D SSIM, equal case weighting",
        "test_references_read_after_prediction_freeze": True,
    }
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
