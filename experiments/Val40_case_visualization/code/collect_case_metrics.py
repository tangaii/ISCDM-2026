#!/usr/bin/env python3
"""Collect verified V5/E16 G2 Val40 case metrics from frozen records."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/Val40_case_visualization"
EXP10 = ROOT / "experiments/experiment10_v5_cross_generator_joint_optimization"
EXP16 = ROOT / "experiments/experiment16_global_anchored_complementary_ensemble"
EXP17 = ROOT / "experiments/experiment17_frozen_inference_reliability"
sys.path.insert(0, str(EXP10 / "code/v5"))
import roi_e07_reference as e07_reference

EVAL = e07_reference.reference_module("evaluate_g4_test200")
METRICS = e07_reference.reference_module("metrics_chunked")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")


def load_replay() -> tuple[dict[str, dict], dict[str, dict]]:
    e16 = pd.read_csv(EXP16 / "runs/ensembles/val_predictions.csv")
    replay = json.loads((EXP17 / "results/research_candidate_replay.json").read_text())
    local = {row["case_id"]: row for row in replay["val40"]["cases"]}
    if len(e16) != 40 or len(local) != 40:
        raise ValueError("Expected exactly 40 E16 and E17 case records")
    return {row.case_id: row._asdict() for row in e16.itertuples(index=False)}, local


def verify_identity() -> dict:
    config_path = ROOT / "ISICDM2026/configs/final_system.json"
    manifest_path = ROOT / "ISICDM2026/audit/model_manifest.json"
    acceptance_path = ROOT / "ISICDM2026/audit/reproduction_acceptance.json"
    config = json.loads(config_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    acceptance = json.loads(acceptance_path.read_text())
    if config["system"] != "V5+E16 G2" or config["status"] != "FROZEN":
        raise ValueError("Formal package config is not the frozen V5+E16 G2 system")
    expected = {item["role"]: item["sha256"] for item in manifest["weights"]}
    checked = {}
    for item in config["weights"]:
        path = ROOT / "ISICDM2026" / item["path"]
        actual = sha256(path)
        if actual != item["sha256"] or actual != expected[item["role"]]:
            raise ValueError(f"Frozen weight hash mismatch for {item['role']}")
        checked[item["role"]] = actual
    if acceptance["status"] != "PASS" or acceptance["system"] != "V5+E16 G2":
        raise ValueError("Formal reproduction acceptance record failed")
    return {
        "system": config["system"],
        "status": config["status"],
        "config_sha256": sha256(config_path),
        "manifest_config_sha256": manifest["config_sha256"],
        "config_matches_manifest": sha256(config_path) == manifest["config_sha256"],
        "weight_sha256": checked,
        "classifier_formula": config["fusion"]["formula"],
        "threshold": config["fusion"]["threshold"],
        "v5": config["generator"],
        "reproduction_acceptance": acceptance["status"],
    }


def load_case_labels() -> pd.DataFrame:
    cases = e07_reference.cases("val")
    rows = [{"real_case_id": key, "label": int(record["label"]),
             "ncct_path": str(ncct), "cta_path": str(cta)}
            for key, ncct, cta, record in cases]
    frame = pd.DataFrame(rows)
    if len(frame) != 40 or frame.real_case_id.nunique() != 40:
        raise ValueError("The pinned E07 Val40 case selection did not resolve to 40 unique cases")
    counts = frame.label.value_counts().to_dict()
    if counts != {0: 20, 1: 20}:
        raise ValueError(f"Unexpected Val40 label counts {counts}")
    return frame.sort_values("real_case_id").reset_index(drop=True)


def spatial_check(case_id: str) -> dict:
    paths = [
        ROOT / "训练验证/val/plain" / f"{case_id}_plain_0000.nii.gz",
        ROOT / "训练验证/val/enhance" / f"{case_id}_enhance.nii.gz",
        EXP10 / "runs/G1_generation/output_dev" / f"{case_id}_enhance.nii.gz",
    ]
    images = [nib.load(str(path), mmap=True) for path in paths]
    same_shape = all(image.shape == images[0].shape for image in images[1:])
    affine_differences = [float(np.max(np.abs(image.affine - images[0].affine))) for image in images[1:]]
    qforms_match = all(image.get_qform(coded=True)[1] == images[0].get_qform(coded=True)[1]
                       and np.allclose(image.get_qform(), images[0].get_qform(), atol=1e-5, rtol=0)
                       for image in images[1:])
    sforms_match = all(image.get_sform(coded=True)[1] == images[0].get_sform(coded=True)[1]
                       and np.allclose(image.get_sform(), images[0].get_sform(), atol=1e-5, rtol=0)
                       for image in images[1:])
    return {
        "same_native_grid": bool(same_shape and all(x <= 1e-5 for x in affine_differences)
                                 and qforms_match and sforms_match),
        "shape_xyz": list(images[0].shape),
        "spacing_xyz_mm": list(map(float, images[0].header.get_zooms()[:3])),
        "max_affine_difference_mm": max(affine_differences),
        "qforms_match": bool(qforms_match),
        "sforms_match": bool(sforms_match),
    }


def collect_slice_metrics(case_id: str) -> tuple[list[dict], np.ndarray]:
    cache_path = EXP10 / "runs/e07_roi/roi_context/val" / f"{case_id}.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Pinned E07 context cache is missing for {case_id}")
    with np.load(cache_path, allow_pickle=False) as cache:
        target = cache["target"].astype(np.float32, copy=False)
        roi = cache["roi"].astype(bool, copy=False)
        local_affine = cache["local_affine"].astype(np.float64, copy=False)
        cache_signature = str(cache["signature"].item())
    source_ncct = ROOT / "训练验证/val/plain" / f"{case_id}_plain_0000.nii.gz"
    source_cta = ROOT / "训练验证/val/enhance" / f"{case_id}_enhance.nii.gz"
    reference_mask = EXP10 / "runs/e07_roi/reference_masks/val" / case_id / "aorta.nii.gz"
    pred_path = EXP10 / "runs/G1_generation/output_dev" / f"{case_id}_enhance.nii.gz"
    signature_record = json.loads(cache_signature)
    cached_sources = signature_record[1]
    current_sources = [[str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                       for path in (source_ncct, source_cta, reference_mask)]
    if cached_sources != current_sources:
        raise ValueError(f"E07 fixed ROI cache is stale or belongs to another input for {case_id}")
    prediction_image = nib.as_closest_canonical(nib.load(str(pred_path), mmap=True))
    prediction = EVAL.load_resampled(prediction_image, target.shape, local_affine, order=1)
    if not np.isfinite(prediction).all() or prediction.shape != roi.shape:
        raise ValueError(f"Invalid E07 resampled V5 prediction for {case_id}")
    clipped_target = np.clip(target, METRICS.HU_MIN, METRICS.HU_MAX)
    clipped_prediction = np.clip(prediction, METRICS.HU_MIN, METRICS.HU_MAX)
    error = clipped_prediction - clipped_target
    abs_error = np.abs(error)
    rows = []
    for z in range(roi.shape[2]):
        selected = roi[:, :, z]
        count = int(selected.sum())
        if count == 0:
            continue
        rows.append({
            "real_case_id": case_id,
            "e07_roi_slice_index": z,
            "roi_voxel_count": count,
            "roi_area_mm2": count * float(np.prod(np.asarray(np.linalg.norm(local_affine[:3, :3], axis=0)[:2]))),
            "slice_roi_mae_hu": float(abs_error[:, :, z][selected].mean()),
            "slice_signed_bias_hu": float(error[:, :, z][selected].mean()),
            "reference_cta_mean_hu": float(clipped_target[:, :, z][selected].mean()),
            "prediction_cta_mean_hu": float(clipped_prediction[:, :, z][selected].mean()),
            "cache_signature_sha256": hashlib.sha256(cache_signature.encode()).hexdigest(),
        })
    return rows, abs_error[roi]


def main() -> None:
    started = time.monotonic()
    OUT.joinpath("results").mkdir(parents=True, exist_ok=True)
    model_identity = verify_identity()
    labels = load_case_labels()
    e16_rows, replay = load_replay()
    v5 = pd.read_csv(EXP10 / "results/G1_V5_val/case_metrics.csv")
    qc = pd.read_csv(EXP10 / "results/G1_V5_val/case_qc.csv")
    summary = json.loads((EXP10 / "results/G1_V5_val/summary.json").read_text())
    if summary["status"] != "COMPLETE" or summary["models"]["candidate"]["cases"] != 40:
        raise ValueError("Existing V5 results are incomplete")
    if len(v5) != 40 or v5.case_id.nunique() != 40 or len(qc) != 40 or set(qc.qc) != {"PASS"}:
        raise ValueError("V5 case metrics or E07 ROI QC are incomplete")
    expected_means = {"roi_mae_hu": 125.473866, "roi_psnr_db": 29.604369, "roi_ssim_local_3d": 0.714809}
    actual_means = {key: float(v5[key].mean()) for key in expected_means}
    mean_differences = {key: abs(actual_means[key] - expected) for key, expected in expected_means.items()}
    if any(value > 1e-6 for value in mean_differences.values()):
        raise ValueError(f"V5 ROI means differ from the frozen reference: {actual_means}")
    labels = labels.set_index("real_case_id")
    mapping = {case_id: f"V{index:03d}" for index, case_id in enumerate(labels.index, start=1)}
    write_csv(OUT / "results/case_id_map_internal.csv", [
        {"anonymous_case_id": anon, "real_case_id": real}
        for real, anon in mapping.items()
    ])
    replay_max_difference = 0.0
    data_rows = []
    slice_rows = []
    all_roi_errors = []
    native_grid_checks = {}
    for real_id in labels.index:
        if real_id not in e16_rows or real_id not in replay:
            raise ValueError(f"Missing classifier probability for {real_id}")
        e16 = e16_rows[real_id]
        local = replay[real_id]
        if int(e16["label"]) != int(labels.loc[real_id, "label"]) or int(local["label"]) != int(labels.loc[real_id, "label"]):
            raise ValueError(f"Classifier labels differ from selected_cases.csv for {real_id}")
        if real_id not in set(v5.case_id) or real_id not in set(qc.case_id):
            raise ValueError(f"Missing V5 generation metric or ROI QC for {real_id}")
        v5_row = v5.loc[v5.case_id == real_id].iloc[0]
        seed_probs = json.loads(e16["seed_probabilities"])
        c503, c1208, c2026 = map(float, seed_probs)
        r503 = float(local["member_probabilities"]["503"])
        r1208 = float(local["member_probabilities"]["1208"])
        p_global = float(np.mean([c503, c1208, c2026], dtype=np.float64))
        p_local = float(np.mean([r503, r1208], dtype=np.float64))
        p_final = float(0.5 * p_global + 0.5 * p_local)
        replay_difference = max(abs(p_final - float(local["g2_probability"])),
                                abs(p_final - float(e16["G2_probability"])),
                                abs(p_global - float(e16["system_c_probability"])),
                                abs(p_local - float(e16["r1_probability"])))
        replay_max_difference = max(replay_max_difference, replay_difference)
        if replay_difference > 1e-6:
            raise ValueError(f"Frozen E16 G2 probability formula mismatch for {real_id}")
        label = int(labels.loc[real_id, "label"])
        prediction = int(p_final >= 0.5)
        grid = spatial_check(real_id)
        native_grid_checks[real_id] = grid
        if not grid["same_native_grid"]:
            raise ValueError(f"NCCT, reference CTA and V5 sCTA native geometry differ for {real_id}")
        data_rows.append({
            "case_id": mapping[real_id],
            "label": label,
            "class_name": "主动脉夹层" if label else "非主动脉夹层",
            "roi_mae_hu": float(v5_row.roi_mae_hu),
            "roi_psnr_db": float(v5_row.roi_psnr_db),
            "roi_ssim": float(v5_row.roi_ssim_local_3d),
            "full_mae_hu": float(v5_row.full_mae_hu),
            "full_psnr_db": float(v5_row.full_psnr_db),
            "full_ssim": float(v5_row.full_ssim_local_3d),
            "roi_voxel_count": int(v5_row.roi_voxel_count),
            "generation_spatial_consistency": "NCCT/CTA/sCTA同一原生空间",
            "grid_shape_xyz": "x".join(map(str, grid["shape_xyz"])),
            "spacing_xyz_mm": ",".join(f"{x:.6g}" for x in grid["spacing_xyz_mm"]),
            "p_c503": c503,
            "p_c1208": c1208,
            "p_c2026": c2026,
            "p_r503": r503,
            "p_r1208": r1208,
            "p_global": p_global,
            "p_local_aorta": p_local,
            "p_final": p_final,
            "predicted_label": prediction,
            "correct": prediction == label,
            "global_correct": int(p_global >= 0.5) == label,
            "local_correct": int(p_local >= 0.5) == label,
            "correct_class_confidence": p_final if label else 1 - p_final,
            "decision_margin": abs(p_final - 0.5),
            "branch_disagreement": abs(p_global - p_local),
            "confidence_gain_vs_global": (2 * label - 1) * (p_final - p_global),
            "E16_replay_formula_abs_difference": replay_difference,
        })
        per_slice, roi_errors = collect_slice_metrics(real_id)
        for item in per_slice:
            item["case_id"] = mapping[real_id]
            slice_rows.append(item)
        all_roi_errors.append(roi_errors.astype(np.float32, copy=False))

    frame = pd.DataFrame(data_rows)
    if frame.case_id.nunique() != 40 or frame.label.value_counts().to_dict() != {0: 20, 1: 20}:
        raise ValueError("Anonymized Val40 table failed 40-case/20+20 validation")
    if int(frame.correct.sum()) != 40:
        raise ValueError("The requested final E16 G2 system must reproduce 40/40 correct predictions")
    generation_ranks = {}
    for key, ascending in (("roi_mae_hu", True), ("roi_psnr_db", False), ("roi_ssim", False)):
        # Quality ranks are expressed in [0, 1], with higher always better.
        ranks = 1.0 - frame[key].rank(method="average", ascending=ascending, pct=True) + 1.0 / len(frame)
        generation_ranks[f"rank_{key}"] = ranks
    for key, ranks in generation_ranks.items():
        frame[key] = ranks
    frame["generation_score"] = frame[["rank_roi_mae_hu", "rank_roi_psnr_db", "rank_roi_ssim"]].mean(axis=1)
    frame["confidence_rank"] = 1.0 - frame.correct_class_confidence.rank(method="average", ascending=False, pct=True) + 1.0 / len(frame)
    frame["margin_difficulty_rank"] = frame.decision_margin.rank(method="average", ascending=True, pct=True)
    frame["disagreement_rank"] = 1.0 - frame.branch_disagreement.rank(method="average", ascending=False, pct=True) + 1.0 / len(frame)
    slice_frame = pd.DataFrame(slice_rows)
    slice_frame["area_eligible"] = slice_frame.roi_voxel_count >= 100
    chosen = {}
    for anon in frame.case_id:
        candidates = slice_frame[(slice_frame.case_id == anon) & slice_frame.area_eligible]
        if candidates.empty:
            candidates = slice_frame[slice_frame.case_id == anon]
        median_error = float(candidates.slice_roi_mae_hu.median())
        representative = candidates.iloc[(candidates.slice_roi_mae_hu - median_error).abs().argsort().iloc[0]]
        mechanism = candidates.sort_values("slice_roi_mae_hu", ascending=False).iloc[0]
        chosen[anon] = {
            "representative_e07_slice": int(representative.e07_roi_slice_index),
            "representative_slice_roi_mae_hu": float(representative.slice_roi_mae_hu),
            "representative_roi_voxels": int(representative.roi_voxel_count),
            "representative_reason": "主动脉ROI面积≥100体素，切片MAE最接近病例中位数",
            "mechanism_e07_slice": int(mechanism.e07_roi_slice_index),
            "mechanism_slice_roi_mae_hu": float(mechanism.slice_roi_mae_hu),
            "mechanism_roi_voxels": int(mechanism.roi_voxel_count),
            "mechanism_reason": "有效ROI面积内该病例切片MAE最高，仅作为局部误差示例",
        }
    for key, values in chosen.items():
        for column, value in values.items():
            frame.loc[frame.case_id == key, column] = value
    frame["representative_e07_slice"] = frame.representative_e07_slice.astype(int)
    frame["mechanism_e07_slice"] = frame.mechanism_e07_slice.astype(int)
    errors = np.concatenate(all_roi_errors)
    global_error_p99 = float(np.percentile(errors, 99))
    global_error_p995 = float(np.percentile(errors, 99.5))
    write_csv(OUT / "results/val40_case_metrics.csv", frame.to_dict("records"))
    write_csv(OUT / "results/case_slice_metrics.csv", slice_rows)
    association = {"n": 40, "overall": {}, "by_label": {}, "description": "Spearman ρ, two-sided p-value"}
    for metric in ("roi_mae_hu", "roi_psnr_db", "roi_ssim"):
        rho, pvalue = spearmanr(frame[metric], frame.correct_class_confidence)
        association["overall"][metric] = {"spearman_rho": float(rho), "p_value": float(pvalue), "n": 40}
        association["by_label"][metric] = {}
        for label, name in ((1, "主动脉夹层"), (0, "非主动脉夹层")):
            group = frame[frame.label == label]
            rho, pvalue = spearmanr(group[metric], group.correct_class_confidence)
            association["by_label"][metric][name] = {
                "spearman_rho": float(rho), "p_value": float(pvalue), "n": len(group)
            }
    (OUT / "results/association_analysis.json").write_text(
        json.dumps(association, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    selected_map = pd.DataFrame({"real_case_id": list(mapping), "case_id": list(mapping.values())})
    label_by_real = {real: int(labels.loc[real, "label"]) for real in labels.index}
    selected_map["label"] = selected_map.real_case_id.map(label_by_real)
    selected_map.to_csv(OUT / "results/case_id_map_internal.csv", index=False, encoding="utf-8-sig")
    elapsed = time.monotonic() - started
    audit = {
        "status": "PASS",
        "cohort": "Val40 only",
        "case_count": len(frame),
        "unique_case_count": int(frame.case_id.nunique()),
        "labels": frame.label.value_counts().sort_index().to_dict(),
        "source_split_logic": "Pinned E07 selected_cases.csv Val40 selection, duplicate exclusions retained",
        "generation_result_source": str(EXP10 / "results/G1_V5_val"),
        "generation_output_directory": str(EXP10 / "runs/G1_generation/output_dev"),
        "generation_reference_means": expected_means,
        "generation_actual_means": actual_means,
        "generation_mean_abs_differences": mean_differences,
        "all_reference_roi_qc_pass": True,
        "all_40_source_cta_scta_same_native_grid": all(item["same_native_grid"] for item in native_grid_checks.values()),
        "roi_protocol": "Pinned E07 local aorta proxy, fixed reference masks, canonical 2 mm evaluation grid, HU clip [-1000, 3000]",
        "generation_metrics_reused": True,
        "case_slice_metrics_recomputed": True,
        "global_roi_abs_error_p99_hu": global_error_p99,
        "global_roi_abs_error_p995_hu": global_error_p995,
        "classification_source": "E16 Val40 ensemble records + E17 verified candidate replay for E15 local member probabilities",
        "classification_formula_max_abs_difference": replay_max_difference,
        "classification_confusion": {"TP": int(((frame.label == 1) & frame.correct).sum()),
                                      "TN": int(((frame.label == 0) & frame.correct).sum()),
                                      "FP": int(((frame.label == 0) & ~frame.correct).sum()),
                                      "FN": int(((frame.label == 1) & ~frame.correct).sum())},
        "classification_metrics_referenced": json.loads((EXP16 / "results/val_metrics.json").read_text())["groups"]["G2"],
        "model_identity": model_identity,
        "official_final_submission_files": "read-only during this analysis",
        "test_cohorts_accessed": False,
        "training_or_parameter_search": False,
        "elapsed_seconds": elapsed,
        "slice_selection_rule": "exclude E07 ROI slices below 100 voxels when any eligible slice exists; representative closest to case median MAE; mechanism slice is eligible-slice maximum MAE",
        "anonymous_id_mapping": "results/case_id_map_internal.csv; presentation assets use only Sxx/Fxx labels",
        "native_grid_audit": native_grid_checks,
    }
    (OUT / "results/audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "rows": len(frame), "means": actual_means,
                      "error_p99_hu": global_error_p99, "elapsed_seconds": elapsed}, indent=2))


if __name__ == "__main__":
    main()
