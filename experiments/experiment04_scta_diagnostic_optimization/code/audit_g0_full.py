#!/usr/bin/env python3
"""Full-scan integrity and crop-coverage audit for the fixed train/val cohorts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
E04 = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "selected_cases.csv"
CROP_Z_MM = 224 * 1.5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_train_val_rows() -> list[dict[str, str]]:
    rows = []
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            split = row.get("split", "")
            if split not in {"train", "val"}:
                continue
            rows.append({key: row.get(key, "") for key in (
                "id", "patient_group", "split", "label", "equipment",
                "spacing_z_nifti", "scan_coverage_mm", "aorta_z_span_mm",
            )})
    return rows


def file_record(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "size_bytes": stat.st_size, "sha256": sha256(path)}


def inspect_nifti(path: Path) -> dict[str, object]:
    image = nib.load(str(path), mmap=True)
    raw = np.asarray(image.dataobj.get_unscaled())
    raw_min = float(np.nanmin(raw)) if raw.size else float("nan")
    raw_max = float(np.nanmax(raw)) if raw.size else float("nan")
    finite_n = int(np.isfinite(raw).sum())
    slope = float(image.dataobj.slope)
    intercept = float(image.dataobj.inter)
    physical_min = raw_min * slope + intercept
    physical_max = raw_max * slope + intercept
    if physical_min > physical_max:
        physical_min, physical_max = physical_max, physical_min
    canonical = nib.as_closest_canonical(image)
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    shape = tuple(int(value) for value in canonical.shape[:3])
    wanted_z = max(1, int(round(224 * 1.5 / spacing[2])))
    retained_z = min(shape[2], wanted_z)
    start_z = max((shape[2] - wanted_z) // 2, 0)
    affine = canonical.affine
    corners = np.array([
        affine @ np.array([i, j, k, 1.0])
        for i in (0, shape[0] - 1)
        for j in (0, shape[1] - 1)
        for k in (0, shape[2] - 1)
    ])
    si_span = float(corners[:, 2].max() - corners[:, 2].min() + spacing[2])
    result = {
        "path": str(path.relative_to(ROOT)),
        "shape_original": [int(value) for value in image.shape[:3]],
        "shape_canonical": list(shape),
        "spacing_original_mm": [float(value) for value in image.header.get_zooms()[:3]],
        "spacing_canonical_xyz_mm": list(spacing),
        "orientation_original": list(nib.aff2axcodes(image.affine)),
        "orientation_canonical": list(nib.aff2axcodes(canonical.affine)),
        "dtype_unscaled": str(raw.dtype),
        "scl_slope": slope,
        "scl_inter": intercept,
        "nonfinite_voxels": int(raw.size - finite_n),
        "physical_hu_min": float(physical_min),
        "physical_hu_max": float(physical_max),
        "si_coverage_voxel_extent_mm": si_span,
        "flexict_z_crop": {
            "capacity_mm": CROP_Z_MM,
            "native_z_voxels_requested": wanted_z,
            "native_z_voxels_retained": retained_z,
            "native_z_start": start_z,
            "retained_center_to_center_mm": float(max(retained_z - 1, 0) * spacing[2]),
            "retained_voxel_support_fraction": float(min(1.0, retained_z * spacing[2] / max(shape[2] * spacing[2], 1e-6))),
        },
        "affine": image.affine.tolist(),
        "qform_code": int(image.header["qform_code"]),
        "sform_code": int(image.header["sform_code"]),
    }
    del raw
    return result


def main() -> None:
    started = time.time()
    rows = read_train_val_rows()
    split_rows = {split: [row for row in rows if row["split"] == split] for split in ("train", "val")}
    all_ids = [row["id"] for row in rows]
    groups = [row["patient_group"] for row in rows]
    if len(all_ids) != len(set(all_ids)) or len(groups) != len(set(groups)):
        raise RuntimeError("duplicate train/val IDs or patient groups")
    if len(split_rows["train"]) != 160 or len(split_rows["val"]) != 40:
        raise RuntimeError("expected exactly 160 train and 40 validation cases")

    cases = []
    paths = []
    for row in rows:
        split = row["split"]
        case_id = row["id"]
        ncct = ROOT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"
        cta = ROOT / "训练验证" / split / "enhance" / f"{case_id}_enhance.nii.gz"
        if not ncct.is_file() or not cta.is_file():
            raise FileNotFoundError(f"missing paired volume for {split}/{case_id}")
        case = {"id": case_id, "split": split, "label": int(row["label"]), "equipment": row["equipment"], "metadata_slice_thickness_mm": float(row["spacing_z_nifti"]), "metadata_scan_coverage_mm": float(row["scan_coverage_mm"]), "metadata_aorta_z_span_mm": float(row["aorta_z_span_mm"]), "ncct": str(ncct), "cta": str(cta)}
        cases.append(case)
        paths.extend((ncct, cta))

    # Stream file hashes separately from NIfTI decoding so cache/source identity is reproducible.
    file_hashes = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(file_record, path): path for path in paths}
        for index, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            file_hashes[str(path.relative_to(ROOT))] = future.result()
            if index % 40 == 0 or index == len(futures):
                print(f"source hashes {index}/{len(futures)}", flush=True)

    volumes = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(inspect_nifti, Path(case[key])): (case["id"], key) for case in cases for key in ("ncct", "cta")}
        for index, future in enumerate(as_completed(futures), start=1):
            case_id, modality = futures[future]
            volumes[f"{case_id}:{modality}"] = future.result()
            if index % 40 == 0 or index == len(futures):
                print(f"full-volume scans {index}/{len(futures)}", flush=True)

    geometry_errors = []
    for case in cases:
        p = volumes[f"{case['id']}:ncct"]
        q = volumes[f"{case['id']}:cta"]
        if p["shape_original"] != q["shape_original"] or not np.allclose(p["affine"], q["affine"], atol=1e-4):
            geometry_errors.append({"id": case["id"], "shape_ncct": p["shape_original"], "shape_cta": q["shape_original"], "affine_max_abs": float(np.max(np.abs(np.asarray(p["affine"]) - np.asarray(q["affine"]))))})
        case["actual_scan_si_coverage_mm"] = p["si_coverage_voxel_extent_mm"]
        case["actual_z_crop"] = p["flexict_z_crop"]
        case["nifti_spacing_z_mm"] = p["spacing_canonical_xyz_mm"][2]

    coverage = {}
    device_tables = {}
    thickness_bins = {"<0.5mm": [], "0.5-0.8mm": [], ">=0.8mm": []}
    for split, group in split_rows.items():
        selected = [case for case in cases if case["split"] == split]
        spans = np.asarray([case["metadata_aorta_z_span_mm"] for case in selected], dtype=float)
        actual_scans = np.asarray([case["actual_scan_si_coverage_mm"] for case in selected], dtype=float)
        over = int(np.sum(spans > CROP_Z_MM))
        coverage[split] = {
            "cases": len(selected), "metadata_span_over_336mm_n": over, "metadata_span_over_336mm_fraction": over / len(selected),
            "metadata_aorta_span_mm_median": float(np.median(spans)), "metadata_aorta_span_mm_max": float(spans.max()),
            "nifti_affine_si_scan_coverage_mm_median": float(np.median(actual_scans)), "nifti_affine_si_scan_coverage_mm_max": float(actual_scans.max()),
            "mean_center_crop_retained_voxel_support_fraction": float(np.mean([case["actual_z_crop"]["retained_voxel_support_fraction"] for case in selected])),
            "aorta_span_semantics": "selected_cases.csv metadata; no voxel aortic mask was independently available to verify anatomical coverage",
        }
    for case in cases:
        equipment = case["equipment"] or "unknown"
        device_tables.setdefault(case["split"], {}).setdefault(equipment, {"n": 0, "positive_n": 0, "negative_n": 0})
        item = device_tables[case["split"]][equipment]
        item["n"] += 1
        item["positive_n"] += int(case["label"] == 1)
        item["negative_n"] += int(case["label"] == 0)
        thickness = case["metadata_slice_thickness_mm"]
        key = "<0.5mm" if thickness < 0.5 else "0.5-0.8mm" if thickness < 0.8 else ">=0.8mm"
        thickness_bins[key].append(case)
    thickness_tables = {key: {split: {"n": sum(item["split"] == split for item in items), "positive_n": sum(item["split"] == split and item["label"] == 1 for item in items), "negative_n": sum(item["split"] == split and item["label"] == 0 for item in items)} for split in ("train", "val")} for key, items in thickness_bins.items()}

    checkpoint_paths = [
        ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/source/output/Hd/model/netG_A2B_45_32.6358_0.939.pth",
        ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/formal_run/checkpoints/best.pt",
        ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/weights/FlexiCT-3D.pth",
        ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt",
        ROOT / "experiments/experiment03_aorta_generalization/runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt",
        ROOT / "experiments/experiment04_scta_diagnostic_optimization/runs/G3_ctagan_refine/G2-C/checkpoints/fixed_epoch2.pt",
        ROOT / "experiments/experiment03_aorta_generalization/runs/G4_ncct_scta_fusion/final.pt",
    ]
    checkpoints = [{"path": str(path.relative_to(ROOT)), "exists": path.is_file(), "size_bytes": path.stat().st_size if path.is_file() else None, "sha256": sha256(path) if path.is_file() else None} for path in checkpoint_paths]
    manifest_path = ROOT / "experiments/experiment03_aorta_generalization/configs/g1_folds_seed0.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_lists = [item["test_ids"] for item in manifest["folds"]]
    manifest_check = {"path": str(manifest_path.relative_to(ROOT)), "sha256": sha256(manifest_path), "folds": len(test_lists), "fold_sizes": [len(values) for values in test_lists], "test_id_union_n": len(set(value for values in test_lists for value in values)), "test_duplicate_n": sum(map(len, test_lists)) - len(set(value for values in test_lists for value in values)), "covers_train160": set(value for values in test_lists for value in values) == {case["id"] for case in cases if case["split"] == "train"}}
    upstream_cache_hashes = {}
    for cache in sorted((E04 / "runs/G1_fold_safe_cv").glob("fold*/cache/metadata.json")):
        item = json.loads(cache.read_text(encoding="utf-8"))
        upstream_cache_hashes[str(cache.relative_to(ROOT))] = {"metadata_sha256": sha256(cache), "generator_checkpoint_sha256": item.get("generator_checkpoint_sha256"), "has_source_content_hashes": bool(item.get("source_hashes") or item.get("source_fingerprints")), "has_preprocess_fingerprint": bool(item.get("preprocessing_fingerprint") or item.get("preprocess_config_sha256")), "has_code_fingerprint": bool(item.get("code_sha256") or item.get("source_code_sha256"))}

    result = {
        "status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.time() - started,
        "scope": {"train_n": 160, "val_n": 40, "test_images_read": False, "test_labels_used": False},
        "id_group_checks": {"train_ids_unique": True, "val_ids_unique": True, "train_val_id_intersection_n": 0, "train_val_patient_group_intersection_n": 0},
        "paired_geometry_mismatches": geometry_errors,
        "volume_count": len(volumes), "source_file_hash_count": len(file_hashes), "source_file_hashes": file_hashes, "full_nifti_audits": volumes,
        "coverage": coverage, "device_strata": device_tables, "slice_thickness_strata": thickness_tables,
        "fixed_fold_manifest": manifest_check, "checkpoint_hashes": checkpoints, "existing_g1_cache_fingerprint_audit": upstream_cache_hashes,
        "external_generator_provenance": {"paper": "Generative Adversarial Network-based Noncontrast CT Angiography for Aorta and Carotid Arteries, Radiology 2023", "official_repo": "https://github.com/ying-fu/CTA-GAN", "commit": "a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c", "checkpoint_sha256": checkpoints[0]["sha256"], "limitations": "Published paper cohort is external, but official checkpoint does not provide patient-level training identifiers; exact non-overlap with this project cannot be proven."},
        "source_contract": {"classifier_uses_scta": True, "e03_entry_classifier": "E02 NCCT-only", "e04_entry_classifier": "E03 FusionClassifier with NCCT and sCTA branches"},
        "metric_protocol": {"hu_clip": [-1000, 3000], "psnr_data_range": 4000, "ssim": "7x7x7 local 3-D SSIM", "aggregation": "equal case mean", "classification_threshold": 0.5},
    }
    if geometry_errors:
        result["status"] = "COMPLETE_WITH_LIMITATIONS"
    out = E04 / "runs/G0_audit/audit_full.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "nifti_files": len(volumes), "file_hashes": len(file_hashes), "geometry_errors": len(geometry_errors), "coverage": coverage, "output": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
