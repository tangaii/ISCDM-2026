#!/usr/bin/env python3
"""Evaluate the frozen G4 system on fixed old-Test200 CTA reference ROIs."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from cohort import excluded_case_ids

from metrics_chunked import generation_metrics_chunked, generation_metrics_roi_chunked


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
EXCLUDED = excluded_case_ids()
HU_MIN, HU_MAX = -1000.0, 3000.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def drop_file_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or not path.is_file():
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def case_id_from_path(path: Path) -> str:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name.removesuffix("_plain_0000")


def selected_rows() -> list[dict[str, str]]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["split"] == "test" and row["id"] not in EXCLUDED]


def evaluation_grid(ncct: nib.Nifti1Image):
    canonical = nib.as_closest_canonical(ncct)
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    shape = tuple(max(1, int(round((size - 1) * step / 2.0)) + 1)
                  for size, step in zip(canonical.shape, spacing))
    output_spacing = tuple(
        float((source_size - 1) * source_spacing / (target_size - 1))
        if source_size > 1 and target_size > 1 else float(source_spacing)
        for source_size, source_spacing, target_size in zip(canonical.shape, spacing, shape)
    )
    affine = canonical.affine.copy()
    directions = canonical.affine[:3, :3] / np.asarray(spacing)[None, :]
    affine[:3, :3] = directions * np.asarray(output_spacing)[None, :]
    return canonical, shape, affine, output_spacing


def load_resampled(image: nib.Nifti1Image, grid_shape: tuple[int, ...],
                   grid_affine: np.ndarray, order: int) -> np.ndarray:
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    float_image = nib.Nifti1Image(data, image.affine)
    resampled = resample_from_to(float_image, (grid_shape, grid_affine), order=order)
    return np.asarray(resampled.dataobj, dtype=np.float32)


def roi_bbox(roi: np.ndarray, halo: int = 3) -> tuple[slice, slice, slice]:
    occupied = [np.flatnonzero(roi.any(axis=tuple(index for index in range(3) if index != axis)))
                for axis in range(3)]
    if any(len(axis_indices) == 0 for axis_indices in occupied):
        raise ValueError("empty fixed reference ROI")
    return tuple(slice(max(0, int(axis.min()) - halo),
                       min(roi.shape[axis_number], int(axis.max()) + halo + 1))
                 for axis_number, axis in enumerate(occupied))


def load_prediction_index(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {}
    for row in rows:
        case_id = row.get("case_id", "").removesuffix("_plain_0000")
        model_version = row.get("model_version")
        if isinstance(model_version, str):
            model_version = json.loads(model_version)
        if not isinstance(model_version, dict):
            raise ValueError(f"missing model provenance for {case_id}")
        row["model_version"] = model_version
        if case_id in indexed:
            raise ValueError(f"duplicate prediction for {case_id}")
        indexed[case_id] = row
    return indexed


def evaluate_case(case_id: str, prediction_row: dict[str, str], mask_root: Path,
                  scta_root: Path, output_root: Path, compute_full: bool) -> dict:
    mask_path = mask_root / "test" / case_id / "aorta.nii.gz"
    qc_path = mask_path.parent / "qc.json"
    recorded_path = Path(prediction_row["synthetic_cta_path"]).resolve()
    if not recorded_path.is_relative_to(scta_root.resolve()):
        raise ValueError(f"synthetic CTA path is outside the selected output directory for {case_id}")
    scta_path = recorded_path
    target_path = PROJECT / "训练验证/test/enhance" / f"{case_id}_enhance.nii.gz"
    ncct_path = PROJECT / "训练验证/test/plain" / f"{case_id}_plain_0000.nii.gz"
    case_output = output_root / "case_metrics" / f"{case_id}.json"
    if not all(path.is_file() for path in (mask_path, qc_path, scta_path, target_path, ncct_path)):
        raise FileNotFoundError(f"missing G4 output or reference input for {case_id}")
    match = prediction_row.get("affine_match")
    if isinstance(match, str):
        match = match.lower() == "true"
    if not match or prediction_row.get("status") != "COMPLETE":
        raise ValueError(f"G4 inference geometry or status failed for {case_id}")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if qc.get("status") != "COMPLETE" or qc.get("qc_status") != "PASS":
        raise ValueError(f"reference mask for {case_id} has not passed QC")
    if case_output.is_file():
        try:
            saved = json.loads(case_output.read_text(encoding="utf-8"))
            expected_hashes = {
                "mask_sha256": sha256(mask_path), "scta_sha256": sha256(scta_path),
                "target_sha256": sha256(target_path), "ncct_sha256": sha256(ncct_path),
            }
            if saved.get("input_sha256") == expected_hashes:
                for path in (mask_path, scta_path, target_path, ncct_path):
                    drop_file_cache(path)
                return saved["metrics"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    started = time.monotonic()
    ncct = nib.as_closest_canonical(nib.load(str(ncct_path), mmap=True))
    target = nib.as_closest_canonical(nib.load(str(target_path), mmap=True))
    prediction = nib.as_closest_canonical(nib.load(str(scta_path), mmap=True))
    mask = nib.as_closest_canonical(nib.load(str(mask_path), mmap=True))
    canonical_ncct, grid_shape, grid_affine, grid_spacing = evaluation_grid(ncct)
    for image, name in ((target, "CTA"), (prediction, "sCTA"), (mask, "reference ROI")):
        if image.ndim != 3:
            raise ValueError(f"{name} is not three-dimensional for {case_id}")
    if (tuple(prediction.shape) != tuple(canonical_ncct.shape) or
            not np.allclose(prediction.affine, canonical_ncct.affine, rtol=0.0, atol=1e-5)):
        raise ValueError(f"synthetic CTA does not preserve NCCT space for {case_id}")

    roi_grid = load_resampled(mask, grid_shape, grid_affine, order=0) > 0.5
    if not roi_grid.any():
        raise ValueError(f"empty projected aortic ROI for {case_id}")
    slices = roi_bbox(roi_grid, halo=3)
    local_shape = tuple(part.stop - part.start for part in slices)
    local_affine = grid_affine.copy()
    local_affine[:3, 3] = (grid_affine @ np.asarray(
        [slices[0].start, slices[1].start, slices[2].start, 1.0]))[:3]
    target_roi_context = load_resampled(target, local_shape, local_affine, order=1)
    prediction_roi_context = load_resampled(prediction, local_shape, local_affine, order=1)
    roi_context = roi_grid[slices]
    roi_metrics = generation_metrics_roi_chunked(target_roi_context, prediction_roi_context,
                                                 roi_context, chunk_depth=24)
    metrics = {"case_id": case_id, **roi_metrics,
               "evaluation_shape_xyz": list(grid_shape),
               "evaluation_spacing_xyz_mm": list(grid_spacing),
               "roi_bbox_xyz": [[part.start, part.stop] for part in slices],
               "reference_roi_qc": "PASS"}
    if compute_full:
        target_grid = load_resampled(target, grid_shape, grid_affine, order=1)
        prediction_grid = load_resampled(prediction, grid_shape, grid_affine, order=1)
        metrics["whole_image"] = generation_metrics_chunked(target_grid, prediction_grid, chunk_depth=24)
        del target_grid, prediction_grid
    hashes = {"mask_sha256": sha256(mask_path), "scta_sha256": sha256(scta_path),
              "target_sha256": sha256(target_path), "ncct_sha256": sha256(ncct_path)}
    atomic_json(case_output, {"input_sha256": hashes, "metrics": metrics,
                              "evaluation_grid": "NCCT-derived RAS 2mm isotropic",
                              "hu_clip": [HU_MIN, HU_MAX], "psnr_dynamic_range_hu": HU_MAX-HU_MIN,
                              "ssim": "7x7x7 windows, valid reference-ROI centres, 3-voxel halo"})
    del ncct, target, prediction, mask, canonical_ncct
    del roi_grid, target_roi_context, prediction_roi_context, roi_context
    for path in (mask_path, scta_path, target_path, ncct_path):
        drop_file_cache(path)
    print(json.dumps({"case_id": case_id, "roi_mae_hu": metrics["roi_mae_hu"],
                      "roi_psnr_db": metrics["roi_psnr_db"],
                      "roi_ssim_local_3d": metrics["roi_ssim_local_3d"],
                      "elapsed_seconds": time.monotonic() - started}, ensure_ascii=False), flush=True)
    return metrics


def summarize_classifier(rows: list[dict], predictions: dict[str, dict[str, str]],
                         threshold: float = 0.5) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                                 f1_score, log_loss, roc_auc_score)

    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    probabilities = np.asarray([float(predictions[row["id"]]["dissection_probability"])
                                for row in rows], dtype=np.float64)
    predicted = probabilities >= threshold
    tp = int(np.sum((labels == 1) & predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & (~predicted)))
    tn = int(np.sum((labels == 0) & (~predicted)))
    rng = np.random.default_rng(1707)
    bootstrap_auc = []
    for _ in range(2000):
        indices = rng.integers(0, len(labels), len(labels))
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size == 2:
            bootstrap_auc.append(roc_auc_score(sampled_labels, probabilities[indices]))
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        selected = (probabilities >= lower) & (probabilities < lower + 0.1)
        if selected.any():
            ece += float(selected.mean() * abs(probabilities[selected].mean() - labels[selected].mean()))
    return {"n": len(rows), "auroc": float(roc_auc_score(labels, probabilities)),
            "auprc": float(average_precision_score(labels, probabilities)),
            "acc": float(accuracy_score(labels, predicted)), "sen": tp / max(tp + fn, 1),
            "spe": tn / max(tn + fp, 1), "f1": float(f1_score(labels, predicted, zero_division=0)),
            "brier": float(brier_score_loss(labels, probabilities)),
            "logloss": float(log_loss(labels, probabilities, labels=[0, 1])), "ece": ece,
            "auroc_bootstrap_ci95": [float(np.quantile(bootstrap_auc, 0.025)),
                                      float(np.quantile(bootstrap_auc, 0.975))],
            "threshold": float(threshold), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def select_threshold_on_val(path: Path) -> dict:
    from sklearn.metrics import roc_auc_score

    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 40:
        raise ValueError(f"G4 Val40 threshold selection requires exactly 40 rows, found {len(rows)}")
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    probabilities = np.asarray([float(row["probability"]) for row in rows], dtype=np.float64)
    if np.unique(labels).size != 2 or not np.isfinite(probabilities).all():
        raise ValueError("invalid G4 Val40 threshold predictions")
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    best_threshold = 0.5
    best_youden = -np.inf
    for threshold in candidates:
        predicted = probabilities >= threshold
        sensitivity = np.sum((labels == 1) & predicted) / np.sum(labels == 1)
        specificity = np.sum((labels == 0) & ~predicted) / np.sum(labels == 0)
        youden = sensitivity + specificity - 1.0
        if (youden > best_youden + 1e-12 or
                (abs(youden - best_youden) <= 1e-12 and
                 abs(threshold - 0.5) < abs(best_threshold - 0.5))):
            best_youden = float(youden)
            best_threshold = float(threshold)
    return {"threshold": best_threshold, "youden_j": best_youden,
            "val40_auroc": float(roc_auc_score(labels, probabilities)),
            "selection_data": "Val40 only"}


def classification_subgroups(rows: list[dict[str, str]],
                             predictions: dict[str, dict[str, str]]) -> dict:
    output = {}
    for field in ("equipment", "hospital"):
        groups = {}
        for row in rows:
            groups.setdefault(row.get(field, "unknown"), []).append(row)
        output[field] = {}
        for name, group in groups.items():
            labels = np.asarray([int(row["label"]) for row in group], dtype=np.int64)
            probabilities = np.asarray([float(predictions[row["id"]]["dissection_probability"])
                                        for row in group], dtype=np.float64)
            predicted = probabilities >= 0.5
            tp = int(np.sum((labels == 1) & predicted))
            fp = int(np.sum((labels == 0) & predicted))
            fn = int(np.sum((labels == 1) & (~predicted)))
            tn = int(np.sum((labels == 0) & (~predicted)))
            output[field][name] = {
                "n": len(group),
                "auroc": float(roc_auc_score(labels, probabilities)) if np.unique(labels).size == 2 else None,
                "acc": float(np.mean(predicted == labels)),
                "sen": tp / max(tp + fn, 1), "spe": tn / max(tn + fp, 1),
                "f1": float(f1_score(labels, predicted, zero_division=0)),
            }
    spacing_bands = {"<0.8mm": [], "0.8-<1.5mm": [], "1.5-<2.5mm": [], ">=2.5mm": []}
    for row in rows:
        spacing = float(row["spacing_z_nifti"])
        band = ("<0.8mm" if spacing < 0.8 else "0.8-<1.5mm" if spacing < 1.5
                else "1.5-<2.5mm" if spacing < 2.5 else ">=2.5mm")
        spacing_bands[band].append(row)
    output["z_spacing"] = {}
    for name, group in spacing_bands.items():
        if not group:
            continue
        labels = np.asarray([int(row["label"]) for row in group], dtype=np.int64)
        probabilities = np.asarray([float(predictions[row["id"]]["dissection_probability"])
                                    for row in group], dtype=np.float64)
        predicted = probabilities >= 0.5
        tp = int(np.sum((labels == 1) & predicted))
        fp = int(np.sum((labels == 0) & predicted))
        fn = int(np.sum((labels == 1) & (~predicted)))
        tn = int(np.sum((labels == 0) & (~predicted)))
        output["z_spacing"][name] = {
            "n": len(group),
            "auroc": float(roc_auc_score(labels, probabilities)) if np.unique(labels).size == 2 else None,
            "acc": float(np.mean(predicted == labels)),
            "sen": tp / max(tp + fn, 1), "spe": tn / max(tn + fp, 1),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
        }
    return output


def summarize_predictions_from_log(log_path: Path, output_path: Path,
                                   expected_models: dict[str, str],
                                   paired_reference_csv: Path | None,
                                   val_predictions: Path | None) -> dict:
    expected_rows = selected_rows()
    expected_ids = {row["id"] for row in expected_rows}
    predictions = {}
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") != "COMPLETE" or not row.get("case_id"):
                continue
            case_id = row["case_id"].removesuffix("_plain_0000")
            if case_id in predictions:
                raise ValueError(f"duplicate inference row for {case_id}")
            version = row.get("model_version", {})
            if any(version.get(key) != expected for key, expected in expected_models.items()):
                raise ValueError(f"checkpoint provenance mismatch for {case_id}")
            if not 0.0 <= float(row["dissection_probability"]) <= 1.0:
                raise ValueError(f"invalid probability for {case_id}")
            predictions[case_id] = row
    if set(predictions) != expected_ids:
        raise ValueError(f"expected exactly {len(expected_ids)} inference cases, found {len(predictions)}")

    result = {
        "status": "COMPLETE",
        "evaluation_data": "old Test200, official-authorized model development set",
        "threshold": 0.5,
        "model_sha256": expected_models,
        "metrics": summarize_classifier(expected_rows, predictions),
        "subgroups": classification_subgroups(expected_rows, predictions),
        "label_access": "read only after inference records were complete",
    }
    if val_predictions is not None:
        selection = select_threshold_on_val(val_predictions)
        result["threshold_selection_on_val40"] = selection
        result["classification_at_val40_selected_threshold"] = summarize_classifier(
            expected_rows, predictions, threshold=selection["threshold"])
    if paired_reference_csv is not None:
        reference = {}
        with paired_reference_csv.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                case_id = row.get("id", row.get("case_id", "")).removesuffix("_plain_0000")
                if not case_id or case_id in reference:
                    raise ValueError("invalid or duplicate paired reference prediction")
                reference[case_id] = float(row.get("probability", row.get("dissection_probability", "nan")))
        if set(reference) != expected_ids:
            raise ValueError("paired reference predictions do not match the fixed Test200 manifest")
        from sklearn.metrics import roc_auc_score

        labels = np.asarray([int(row["label"]) for row in expected_rows], dtype=np.int64)
        candidate = np.asarray([float(predictions[row["id"]]["dissection_probability"])
                                 for row in expected_rows], dtype=np.float64)
        baseline = np.asarray([reference[row["id"]] for row in expected_rows], dtype=np.float64)
        rng = np.random.default_rng(1707)
        differences = []
        for _ in range(2000):
            indices = rng.integers(0, len(labels), len(labels))
            if np.unique(labels[indices]).size == 2:
                differences.append(roc_auc_score(labels[indices], candidate[indices]) -
                                   roc_auc_score(labels[indices], baseline[indices]))
        result["paired_reference_comparison"] = {
            "reference_csv": str(paired_reference_csv),
            "candidate_minus_reference_auroc": result["metrics"]["auroc"] -
                                                float(roc_auc_score(labels, baseline)),
            "paired_bootstrap_seed": 1707,
            "paired_bootstrap_draws": len(differences),
            "paired_bootstrap_ci95": [float(np.quantile(differences, 0.025)),
                                       float(np.quantile(differences, 0.975))],
        }
    atomic_json(output_path, result)
    return result


def finalize_evaluation(case_ids: list[str], predictions: dict[str, dict[str, str]],
                        output_root: Path, expected_count: int) -> dict:
    case_metrics = []
    for case_id in case_ids:
        path = output_root / "case_metrics" / f"{case_id}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        case_metrics.append(json.loads(path.read_text(encoding="utf-8"))["metrics"])
    if len(case_metrics) != expected_count:
        raise ValueError(f"expected {expected_count} evaluated cases, found {len(case_metrics)}")
    rows = selected_rows()
    if set(predictions) != set(case_ids) or {row["id"] for row in rows} != set(case_ids):
        raise ValueError("prediction, evaluation, and fixed old Test200 manifests do not match")
    generation_summary = {
        "status": "COMPLETE", "evaluation_data": "old Test200 permitted development evaluation",
        "reference_roi": "fixed CTA-derived TotalSegmentator aorta proxy, reference-only, not true/false lumen labels",
        "official_equivalent": False, "hu_clip": [HU_MIN, HU_MAX],
        "psnr_dynamic_range_hu": HU_MAX-HU_MIN, "ssim_window": [7, 7, 7],
        "ssim_aggregation": "valid ROI-centred windows with full image context and 3-voxel halo",
        "case_aggregation": "patient-equal macro mean", "cases": len(case_metrics),
        "roi_mae_hu": float(np.mean([row["roi_mae_hu"] for row in case_metrics])),
        "roi_psnr_db": float(np.mean([row["roi_psnr_db"] for row in case_metrics])),
        "roi_ssim_local_3d": float(np.mean([row["roi_ssim_local_3d"] for row in case_metrics])),
        "whole_image_supplementary_case_equal_mean": {
            key: float(np.mean([row["whole_image"][key] for row in case_metrics]))
            for key in ("mae_hu", "psnr_db", "ssim_local_3d")
        } if all("whole_image" in row for row in case_metrics) else None,
    }
    classification = summarize_classifier(rows, predictions)
    result = {
        "status": "COMPLETE", "generation": generation_summary,
        "classification_threshold_0_5": classification,
        "classification_subgroups_threshold_0_5": classification_subgroups(rows, predictions),
        "generation_metrics_by_case": {row["case_id"]: row for row in case_metrics},
        "inference_predictions": "G4 Test200 live per-case inference records",
        "prediction_labels_were_read_only_after_inference": True,
    }
    atomic_json(output_root / "summary.json", result)
    destination = output_root / "case_metrics.csv"
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    fields = ["case_id", "roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d", "roi_voxel_count",
              "roi_ssim_window_centres", "whole_image"]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in case_metrics:
            writer.writerow({**row, "whole_image": json.dumps(row.get("whole_image"))})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    return result


def run_watch(log_path: Path, scta_root: Path, mask_root: Path, output_root: Path,
              expected_count: int, poll_seconds: float, expected_models: dict[str, str]) -> int:
    output_root.mkdir(parents=True, exist_ok=True)
    case_ids = {row["id"] for row in selected_rows()}
    completed = set()
    records_dir = output_root / "case_metrics"
    records_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"status": "WATCHING", "expected_cases": len(case_ids),
                      "prediction_log": str(log_path)}, ensure_ascii=False), flush=True)
    while True:
        predictions = {}
        if log_path.is_file():
            with log_path.open(encoding="utf-8", errors="replace") as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("status") != "COMPLETE" or not row.get("case_id"):
                        continue
                    case_id = row["case_id"].removesuffix("_plain_0000")
                    if case_id not in case_ids:
                        continue
                    version = row.get("model_version", {})
                    if any(version.get(key) != expected for key, expected in expected_models.items()):
                        raise ValueError(f"model checkpoint provenance changed for {case_id}")
                    if case_id in predictions:
                        raise ValueError(f"duplicate live inference record for {case_id}")
                    row["case_id"] = case_id
                    predictions[case_id] = row
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        for case_id in sorted(case_ids - completed):
            if case_id not in predictions:
                continue
            mask_path = mask_root / "test" / case_id / "aorta.nii.gz"
            qc_path = mask_path.parent / "qc.json"
            if not mask_path.is_file() or not qc_path.is_file():
                continue
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
            if qc.get("status") != "COMPLETE" or qc.get("qc_status") != "PASS":
                continue
            metrics = evaluate_case(case_id, predictions[case_id], mask_root, scta_root,
                                    output_root, compute_full=False)
            completed.add(case_id)
            print(json.dumps({"progress": f"{len(completed)}/{expected_count}",
                              "case_id": case_id, "roi_mae_hu": metrics["roi_mae_hu"]},
                             ensure_ascii=False), flush=True)
        if len(predictions) == expected_count and len(predictions) == len(case_ids):
            if len(completed) == expected_count:
                result = finalize_evaluation(sorted(case_ids), predictions, output_root, expected_count)
                print(json.dumps({"status": "COMPLETE",
                                  "generation": result["generation"],
                                  "classification": result["classification_threshold_0_5"]},
                                 ensure_ascii=False), flush=True)
                return 0
        time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-csv", type=Path)
    parser.add_argument("--scta-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path,
                        default=EXP / "runs/G0_recovery/aorta_roi_reference")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--full-image", action="store_true",
                        help="calculate supplementary full-image metrics for the frozen final candidate")
    parser.add_argument("--watch-inference-log", type=Path,
                        help="stream per-case ROI evaluation as inference and fixed reference masks complete")
    parser.add_argument("--classification-from-log", type=Path,
                        help="calculate classification metrics from completed NCCT-only inference records")
    parser.add_argument("--paired-reference-csv", type=Path,
                        help="optional matched Test200 probability CSV for paired AUROC comparison")
    parser.add_argument("--val-predictions", type=Path,
                        help="optional Val40 predictions used to select one fixed operating threshold")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--expected-generator-sha256")
    parser.add_argument("--expected-refiner-sha256", default="none")
    parser.add_argument("--expected-classifier-sha256")
    parser.add_argument("--expected-encoder-sha256")
    args = parser.parse_args()
    case_rows = selected_rows()
    if args.classification_from_log:
        expected_models = {
            "generator_sha256": args.expected_generator_sha256,
            "refiner_sha256": None if args.expected_refiner_sha256 == "none" else args.expected_refiner_sha256,
            "classifier_sha256": args.expected_classifier_sha256,
            "flexict_encoder_sha256": args.expected_encoder_sha256,
        }
        if not all(value is not None for key, value in expected_models.items()
                   if key != "refiner_sha256"):
            parser.error("classification mode requires expected SHA256 values for all model weights")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = summarize_predictions_from_log(
            args.classification_from_log, args.output_dir / "classification_summary.json",
            expected_models, args.paired_reference_csv, args.val_predictions)
        print(json.dumps({"status": result["status"], "metrics": result["metrics"],
                          "paired_reference_comparison": result.get("paired_reference_comparison")},
                         ensure_ascii=False), flush=True)
        return 0
    if args.watch_inference_log:
        expected_models = {
            "generator_sha256": args.expected_generator_sha256,
            "refiner_sha256": None if args.expected_refiner_sha256 == "none" else args.expected_refiner_sha256,
            "classifier_sha256": args.expected_classifier_sha256,
            "flexict_encoder_sha256": args.expected_encoder_sha256,
        }
        if not all(value is not None for key, value in expected_models.items()
                   if key != "refiner_sha256"):
            parser.error("watch mode requires expected SHA256 values for all four model weights")
        return run_watch(args.watch_inference_log, args.scta_root, args.mask_root,
                         args.output_dir, args.expected_count, args.poll_seconds, expected_models)
    if args.prediction_csv is None:
        parser.error("--prediction-csv is required unless --watch-inference-log is supplied")
    predictions = load_prediction_index(args.prediction_csv)
    if len(predictions) != 200:
        raise ValueError(f"old Test200 requires exactly 200 frozen predictions, found {len(predictions)}")
    expected_ids = {row["id"] for row in case_rows}
    if set(predictions) != expected_ids:
        raise ValueError("prediction Case IDs do not exactly match the old Test200 manifest")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in case_rows:
        evaluate_case(row["id"], predictions[row["id"]], args.mask_root,
                      args.scta_root, args.output_dir, args.full_image)
    all_metrics = finalize_evaluation(sorted(expected_ids), predictions, args.output_dir,
                                      expected_count=len(expected_ids))
    print(json.dumps(all_metrics, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
