#!/usr/bin/env python3
"""Reproducible data, checkpoint, preprocessing, and coverage audit for E04."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP04 = ROOT / "experiments/experiment04_scta_diagnostic_optimization"
E03 = ROOT / "experiments/experiment03_aorta_generalization"
CSV = ROOT / "selected_cases.csv"
TARGET_SHAPE_DHW = (224, 160, 160)
TARGET_SPACING = 1.5

sys.path.insert(0, str(E03 / "code"))
from common_utils import preprocess_canonical_array, preprocess_ncct  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_stats(path: Path) -> dict:
    image = nib.load(str(path), mmap=True)
    # Header checks are exhaustive. Intensity checks use a deterministic sparse
    # voxel sample to avoid materializing multi-gigabyte NIfTI arrays.
    dataobj = image.dataobj
    if len(image.shape) == 3:
        # Sparse voxel probes keep the audit bounded while still checking the
        # actual scaled NIfTI values for NaN/Inf and intensity range.
        data = np.asarray(dataobj[::64, ::64, ::64], dtype=np.float32)
    else:
        data = np.asarray(dataobj, dtype=np.float32)
    finite = np.isfinite(data)
    slope_inter = image.header.get_slope_inter()
    out = {
        "shape": list(image.shape),
        "zooms": [float(x) for x in image.header.get_zooms()[:3]],
        "affine": np.asarray(image.affine, dtype=float).round(6).tolist(),
        "orientation": "".join(nib.aff2axcodes(image.affine)),
        "scl_slope": None if slope_inter is None or slope_inter[0] is None else float(slope_inter[0]),
        "scl_inter": None if slope_inter is None or slope_inter[1] is None else float(slope_inter[1]),
        "dtype": str(image.get_data_dtype()),
        "finite_fraction_sampled": float(finite.mean()),
        "intensity_sample_slices": int(data.shape[2]) if data.ndim == 3 else None,
    }
    if finite.any():
        values = np.asarray(data[finite], dtype=np.float32)
        out.update({"min": float(values.min()), "max": float(values.max()), "mean": float(values.mean()), "std": float(values.std())})
    else:
        out.update({"min": None, "max": None, "mean": None, "std": None})
    return out


def xlsx_manifest(path: Path) -> dict:
    result = {"path": str(path), "sha256": sha256(path), "sheets": []}
    with zipfile.ZipFile(path) as zf:
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_ns = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
        rel_map = {item.attrib["Id"]: item.attrib["Target"] for item in rels.findall("r:Relationship", rel_ns)}
        for sheet in workbook.findall("m:sheets/m:sheet", ns):
            target = rel_map.get(sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"), "")
            if target.startswith("/"):
                target = target[1:]
            if not target.startswith("xl/"):
                target = "xl/" + target
            root = ET.fromstring(zf.read(target))
            dimension = root.find("m:dimension", ns)
            result["sheets"].append({"name": sheet.attrib.get("name"), "dimension": None if dimension is None else dimension.attrib.get("ref")})
    return result


def checkpoint_record(path: Path, role: str, leakage: str) -> dict:
    rec = {"path": str(path), "exists": path.is_file(), "role": role, "leakage_risk": leakage}
    if path.is_file():
        rec["bytes"] = path.stat().st_size
        rec["sha256"] = sha256(path)
        try:
            state = __import__("torch").load(str(path), map_location="cpu", weights_only=False)
            rec["keys"] = sorted(str(k) for k in state.keys()) if isinstance(state, dict) else []
            if isinstance(state, dict):
                for key in ("epoch", "epochs_completed", "best_epoch", "variant", "official_checkpoint", "train_cases", "val_cases"):
                    if key in state:
                        value = state[key]
                        rec[key] = value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
            cfg = path.parent.parent / "config.json"
            if cfg.is_file():
                rec["config"] = json.loads(cfg.read_text(encoding="utf-8"))
        except Exception as exc:
            rec["load_error"] = repr(exc)
    return rec


def source_contract() -> dict:
    classifier_files = [E03 / "code/flexict_cv.py", E03 / "code/scta_classify.py", E03 / "final_selection/infer_ncct_to_cta.py"]
    text = "\n".join(p.read_text(encoding="utf-8") for p in classifier_files)
    return {
        "e03_scta_classifier_has_scta_branch": "class SctaClassifier" in text and "class FusionClassifier" in text,
        "e03_final_entry_uses_scta_classifier": "SctaClassifier" in (E03 / "final_selection/infer_ncct_to_cta.py").read_text(encoding="utf-8"),
        "e03_final_entry_factual_note": "E03 entry loads E02 NCCT-only" if "G2_FlexiCT3D_seed0_best.pt" in (E03 / "final_selection/infer_ncct_to_cta.py").read_text(encoding="utf-8") else "",
        "e04_required_contract": "NCCT -> generator -> sCTA -> classifier",
    }


def main() -> None:
    out = EXP04 / "runs/G0_audit"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(CSV)
    train_val = table[table["split"].isin(["train", "val"])].copy()
    ids = train_val["id"].astype(str)
    audit = {
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"train_cases": int((table.split == "train").sum()), "val_cases": int((table.split == "val").sum()), "test_rows_seen_for_schema_only": int((table.split == "test").sum()), "test_labels_used": False},
        "id_checks": {"unique_train_val": bool(ids.is_unique), "patient_group_unique": bool(train_val["patient_group"].astype(str).is_unique), "duplicate_ids": ids[ids.duplicated()].tolist()},
        "paired_geometry": {"checked": 0, "mismatches": []},
        "nifti_audit": [],
        "coverage": {"crop_capacity_mm": TARGET_SHAPE_DHW[0] * TARGET_SPACING, "train": {}, "val": {}},
        "preprocess_equivalence": {},
        "checkpoints": [],
        "xlsx": xlsx_manifest(ROOT / "主动脉配准数据400例_标签.xlsx"),
        "source_contract": source_contract(),
        "protocol": {"generation_clip_hu": [-1000.0, 3000.0], "generation_psnr_data_range_hu": 4000.0, "generation_ssim_window": [7, 7, 7], "case_weighting": "case mean of per-volume metrics", "classification_threshold": 0.5},
        "cache_policy": "E04 cache metadata must include source IDs, source/checkpoint SHA256, preprocessing configuration, and code hash",
    }
    sample_paths = []
    for split in ("train", "val"):
        rows = train_val[train_val.split.eq(split)].reset_index(drop=True)
        split_stats = {"cases": len(rows), "source_coverage_mm": [], "aorta_z_span_mm": [], "aorta_span_over_crop_n": 0, "source_span_over_crop_n": 0, "retained_ratio_mean": None}
        for _, row in rows.iterrows():
            case_id = str(row.id)
            plain = ROOT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"
            cta = ROOT / "训练验证" / split / "enhance" / f"{case_id}_enhance.nii.gz"
            if not plain.is_file() or not cta.is_file():
                audit["paired_geometry"]["mismatches"].append({"id": case_id, "plain_exists": plain.is_file(), "cta_exists": cta.is_file()})
                continue
            p = nib.load(str(plain), mmap=True)
            q = nib.load(str(cta), mmap=True)
            audit["paired_geometry"]["checked"] += 1
            if p.shape != q.shape or not np.allclose(p.affine, q.affine, atol=1e-4):
                audit["paired_geometry"]["mismatches"].append({"id": case_id, "plain_shape": list(p.shape), "cta_shape": list(q.shape), "affine_max_abs": float(np.max(np.abs(p.affine - q.affine)))})
            if len(audit["nifti_audit"]) < 12:
                audit["nifti_audit"].append({"split": split, "id": case_id, "plain": finite_stats(plain), "cta": finite_stats(cta)})
                if len(sample_paths) < 2:
                    sample_paths.append((plain, split, case_id))
            source_mm = float(row.get("scan_coverage_mm", np.nan))
            aorta_mm = float(row.get("aorta_z_span_mm", np.nan))
            if np.isfinite(source_mm):
                split_stats["source_coverage_mm"].append(source_mm)
            if np.isfinite(aorta_mm):
                split_stats["aorta_z_span_mm"].append(aorta_mm)
            if np.isfinite(aorta_mm) and aorta_mm > audit["coverage"]["crop_capacity_mm"]:
                split_stats["aorta_span_over_crop_n"] += 1
            if np.isfinite(source_mm) and source_mm > audit["coverage"]["crop_capacity_mm"]:
                split_stats["source_span_over_crop_n"] += 1
        for key in ("source_coverage_mm", "aorta_z_span_mm"):
            values = np.asarray(split_stats[key], dtype=float)
            split_stats[key] = {"n": int(values.size), "min": float(values.min()) if values.size else None, "median": float(np.median(values)) if values.size else None, "max": float(values.max()) if values.size else None, "values": values.round(3).tolist()}
        aorta_values = np.asarray(split_stats["aorta_z_span_mm"]["values"], dtype=float)
        split_stats["retained_ratio_mean"] = float(np.mean(np.minimum(1.0, audit["coverage"]["crop_capacity_mm"] / np.maximum(aorta_values, 1e-6)))) if aorta_values.size else None
        audit["coverage"][split] = split_stats
    for path, split, case_id in sample_paths[:2]:
        image = nib.as_closest_canonical(nib.load(str(path), mmap=True))
        source = np.asarray(image.dataobj, dtype=np.float32)
        spacing = tuple(float(x) for x in image.header.get_zooms()[:3])
        a = preprocess_ncct(path)[0]
        b = preprocess_canonical_array(source, spacing)
        audit["preprocess_equivalence"][f"{split}:{case_id}"] = {"shape": list(a.shape), "max_abs": float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32)))), "mean_abs": float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))}

    refs = [
        (ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/formal_run/checkpoints/best.pt", "E02 CTA-GAN full-train generator", "HIGH: trained with all 160 train CTAs"),
        (E03 / "runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt", "E03 G2-B full-train refinement", "HIGH: initialized from E02 all-train generator"),
        (ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/source/output/Hd/model/netG_A2B_45_32.6358_0.939.pth", "official external CTA-GAN generator initialization", "LOW: external source checkpoint, no project case provenance"),
        (ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/weights/FlexiCT-3D.pth", "official external FlexiCT backbone", "LOW: pretrained source provenance recorded"),
        (ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt", "E02 NCCT classifier", "MEDIUM: trained on project train cases, valid only as reference"),
    ]
    audit["checkpoints"] = [checkpoint_record(*item) for item in refs]
    folds = E03 / "configs/g1_folds_seed0.json"
    audit["fold_manifest"] = {"path": str(folds), "exists": folds.is_file(), "sha256": sha256(folds) if folds.is_file() else None}
    if folds.is_file():
        payload = json.loads(folds.read_text(encoding="utf-8"))
        all_test = [x for fold in payload["folds"] for x in fold["test_ids"]]
        audit["fold_manifest"].update({"folds": len(payload["folds"]), "test_union_n": len(set(all_test)), "test_duplicate_n": len(all_test) - len(set(all_test)), "covers_train160": set(all_test) == set(table[table.split.eq("train")].id.astype(str))})
    audit["status"] = "COMPLETE"
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# G0 DATA_AND_METRIC_AUDIT", "", "状态：COMPLETE", "", f"- 训练/验证病例：{audit['scope']['train_cases']}/{audit['scope']['val_cases']}。test 仅保留清单行数用于 schema 审计，未读取 test 影像，未使用 test 标签。", f"- 配对检查：{audit['paired_geometry']['checked']}，几何不匹配：{len(audit['paired_geometry']['mismatches'])}。", f"- FlexiCT 中心裁剪物理容量：{audit['coverage']['crop_capacity_mm']:.1f} mm。", f"- train 主动脉跨度超过容量：{audit['coverage']['train']['aorta_span_over_crop_n']}/{audit['coverage']['train']['cases']}。val：{audit['coverage']['val']['aorta_span_over_crop_n']}/{audit['coverage']['val']['cases']}。", f"- 预处理两入口抽样最大绝对差：{max((x['max_abs'] for x in audit['preprocess_equivalence'].values()), default=float('nan')):.6g}。", "- 生成指标协议：HU 截断 [-1000, 3000]，PSNR data_range=4000 HU，7³ 局部 SSIM，按病例汇总。", "- E02/E03 生成器 checkpoint 具有全训练集上游使用风险。E04 fold-safe 生成器只能从外部官方 generator 初始化。", "- E03 final inference 入口引用 E02 NCCT-only classifier。E04 将使用独立的双模态分类入口并做 sCTA 梯度依赖检查。", "", "完整机器可读审计见 `audit.json`。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "output": str(out / "audit.json"), "paired_checked": audit["paired_geometry"]["checked"], "coverage": {k: audit["coverage"][k]["aorta_span_over_crop_n"] for k in ("train", "val")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
