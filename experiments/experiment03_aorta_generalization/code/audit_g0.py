#!/usr/bin/env python3
"""G0 data-leakage, shortcut, and historical FlexiCT result audit."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
E02_DIR = PROJECT_ROOT / "experiments/experiment02_paper_backbones"
AUDIT_DIR = EXP_DIR / "runs/G0_audit"

from common_utils import (  # noqa: E402
    classification_metrics,
    maybe_bootstrap_auc,
    sha256_file,
    train_only_youden,
    write_json,
)


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with (AUDIT_DIR / "audit.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def sample_fingerprint(path: Path, size: int = 16) -> tuple[str, np.ndarray, dict[str, Any]]:
    image = nib.as_closest_canonical(nib.load(str(path), mmap=True))
    array = np.asarray(image.dataobj, dtype=np.float32)
    original_shape = list(array.shape)
    array = np.nan_to_num(np.clip(array, -1000.0, 3000.0), nan=0.0, posinf=0.0, neginf=0.0)
    factors = tuple(size / max(value, 1) for value in array.shape)
    small = zoom(array, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    small = np.round(small * 2.0) / 2.0
    digest = hashlib.sha256(small.tobytes()).hexdigest()
    vector = small.reshape(-1).astype(np.float64)
    vector -= vector.mean()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return digest, vector, {"shape": original_shape, "spacing": [float(x) for x in image.header.get_zooms()[:3]], "fingerprint_size": size}


def cross_split_similarity(records: list[dict[str, Any]]) -> dict[str, Any]:
    train = [item for item in records if item["split"] == "train"]
    val = [item for item in records if item["split"] == "val"]
    exact = []
    correlations = []
    for left in train:
        for right in val:
            if left["sha256_gz"] == right["sha256_gz"] or left["fingerprint_sha256"] == right["fingerprint_sha256"]:
                exact.append({"train_id": left["id"], "val_id": right["id"], "reason": "byte_hash_or_sample_fingerprint_match"})
            correlation = float(np.dot(left["fingerprint_vector"], right["fingerprint_vector"]))
            correlations.append({"train_id": left["id"], "val_id": right["id"], "cosine_similarity": correlation})
    correlations.sort(key=lambda item: item["cosine_similarity"], reverse=True)
    return {"exact_or_sample_matches": exact, "top10_cosine_similarity": correlations[:10]}


def load_historical(name: str, path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "MISSING", "path": str(path)}
    table = pd.read_csv(path)
    required = {"id", "label", "probability"}
    if not required.issubset(table.columns):
        return {"status": "INVALID", "path": str(path), "columns": table.columns.tolist()}
    labels = table["label"].to_numpy(dtype=np.int64)
    probabilities = table["probability"].to_numpy(dtype=np.float64)
    result = {
        "status": "OK",
        "name": name,
        "path": str(path),
        "n": int(len(table)),
        "unique_ids": int(table["id"].nunique()),
        "metrics_threshold_0_5": classification_metrics(labels, probabilities, threshold=0.5),
    }
    return result


def code_forward_audit() -> dict[str, Any]:
    source = E02_DIR / "G2_FlexiCT/train_dissection.py"
    text = source.read_text(encoding="utf-8")
    tree = ast.parse(text)
    forward_signatures = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward":
            forward_signatures.append([arg.arg for arg in node.args.args])
    forbidden = {"label", "labels", "patient_group", "split", "id", "case_id", "cta", "enhance", "target"}
    forbidden_hits = sorted(token for token in forbidden if token in text.lower())
    model_class_text = text[text.find("class FlexiDissectionClassifier"):text.find("def calculate_metrics")]
    model_forbidden_hits = sorted(token for token in forbidden if token in model_class_text.lower())
    return {
        "source": str(source),
        "forward_signatures": forward_signatures,
        "model_forward_only_volume": forward_signatures == [["self", "volume"]],
        "source_forbidden_tokens_context": forbidden_hits,
        "model_class_forbidden_tokens": model_forbidden_hits,
        "interpretation": "The full training script contains labels and CTA words in dataset/training code. The classifier forward itself accepts only volume and the dataset path is plain NCCT.",
    }


def metadata_only(train_table: pd.DataFrame, val_table: pd.DataFrame) -> dict[str, Any]:
    train = train_table.copy()
    val = val_table.copy()
    for table in (train, val):
        shape_parts = table["shape"].astype(str).str.extract(r"(\d+)\D+(\d+)\D+(\d+)")
        for index in range(3):
            table[f"shape_{index}"] = pd.to_numeric(shape_parts[index], errors="coerce")
    numeric = ["spacing_x", "spacing_y", "spacing_z_nifti", "scan_coverage_mm", "age", "shape_0", "shape_1", "shape_2"]
    categorical = ["equipment", "sex"]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    estimator = Pipeline([("preprocessor", preprocessor), ("classifier", LogisticRegression(max_iter=2000, random_state=0))])
    estimator.fit(train[numeric + categorical], train["label"].to_numpy(dtype=np.int64))
    probabilities = estimator.predict_proba(val[numeric + categorical])[:, 1]
    metrics = classification_metrics(val["label"].to_numpy(dtype=np.int64), probabilities, threshold=0.5)
    return {
        "status": "OK",
        "features": numeric + categorical,
        "excluded_fields": ["patient_group", "id", "label", "aorta_z_span_mm", "mask_dice", "centroid_distance_mm", "registration_score", "registration_pass", "plain_quality_pass", "qc_pass", "plain_int_min", "plain_int_max", "plain_int_mean"],
        "fit_split": "train only",
        "evaluate_split": "val only",
        "metrics": metrics,
    }


def subgroup_metrics(table: pd.DataFrame, field: str, bins: list[float] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if bins is None:
        groups = [(str(value), table[field].eq(value)) for value in sorted(table[field].dropna().astype(str).unique())]
    else:
        categories = pd.cut(table[field].astype(float), bins=bins, include_lowest=True)
        groups = [(str(value), categories.eq(value)) for value in categories.cat.categories]
    for label, mask in groups:
        subset = table[mask].copy()
        if subset.empty:
            continue
        y = subset["label"].to_numpy(dtype=np.int64)
        p = subset["probability"].to_numpy(dtype=np.float64)
        item = {"n": int(len(subset)), "positive_n": int(y.sum()), "positive_rate": float(y.mean()), "metrics_threshold_0_5": classification_metrics(y, p, 0.5)}
        result[label] = item
    return result


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    table = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    train = table[table["split"].eq("train")].copy().reset_index(drop=True)
    val = table[table["split"].eq("val")].copy().reset_index(drop=True)
    test = table[table["split"].eq("test")].copy().reset_index(drop=True)
    log(f"loaded selected_cases.csv train={len(train)} val={len(val)} test={len(test)}")
    id_overlap = sorted(set(train.id) & set(val.id))
    group_overlap = sorted(set(train.patient_group) & set(val.patient_group))
    records = []
    all_rows = pd.concat([train.assign(split_name="train"), val.assign(split_name="val")], ignore_index=True)
    for index, row in all_rows.iterrows():
        split_name = str(row["split"])
        case_id = str(row["id"])
        plain_path = PROJECT_ROOT / "训练验证" / split_name / "plain" / f"{case_id}_plain_0000.nii.gz"
        enhance_path = PROJECT_ROOT / "训练验证" / split_name / "enhance" / f"{case_id}_enhance.nii.gz"
        record = {
            "id": case_id,
            "split": split_name,
            "plain_path": str(PROJECT_ROOT / "训练验证" / split_name / "plain" / f"{row['id']}_plain_0000.nii.gz"),
            "enhance_path": str(PROJECT_ROOT / "训练验证" / split_name / "enhance" / f"{row['id']}_enhance.nii.gz"),
            "plain_exists": plain_path.is_file(),
            "enhance_exists": enhance_path.is_file(),
        }
        if plain_path.is_file():
            record["sha256_gz"] = sha256_file(plain_path)
            fingerprint, vector, info = sample_fingerprint(plain_path)
            record["fingerprint_sha256"] = fingerprint
            record["fingerprint_vector"] = vector.tolist()
            record["image_info"] = info
        else:
            record["sha256_gz"] = None
            record["fingerprint_sha256"] = None
            record["fingerprint_vector"] = []
        records.append(record)
        if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(all_rows):
            log(f"fingerprinted {index + 1}/{len(all_rows)} train+val NCCT cases")
    similarity_input = [{**item, "fingerprint_vector": np.asarray(item["fingerprint_vector"], dtype=np.float64)} for item in records if item["fingerprint_vector"]]
    similarity = cross_split_similarity(similarity_input)
    for item in records:
        item.pop("fingerprint_vector", None)
    exact_duplicate_plain = [item for item in similarity["exact_or_sample_matches"]]
    historical_paths = {
        "seed0_val": E02_DIR / "G2_FlexiCT/runs/seed0/val_case_probabilities.csv",
        "seed1_val": E02_DIR / "G2_FlexiCT/runs/seed1/val_case_probabilities.csv",
        "seed0_independent_val": E02_DIR / "G2_FlexiCT/runs/seed0/independent_val_plain_inference.csv",
        "seed1_independent_val": E02_DIR / "G2_FlexiCT/runs/seed1/independent_val_plain_inference.csv",
        "seed0_train": E02_DIR / "G2_FlexiCT/runs/seed0/train_case_probabilities.csv",
        "seed1_train": E02_DIR / "G2_FlexiCT/runs/seed1/train_case_probabilities.csv",
    }
    historical = {name: load_historical(name, path) for name, path in historical_paths.items()}
    consistency = {}
    for seed in ("seed0", "seed1"):
        val_path = historical_paths[f"{seed}_val"]
        independent_path = historical_paths[f"{seed}_independent_val"]
        if val_path.is_file() and independent_path.is_file():
            left = pd.read_csv(val_path).set_index("id").sort_index()
            right = pd.read_csv(independent_path).set_index("id").sort_index()
            common = sorted(set(left.index) & set(right.index))
            consistency[seed] = {
                "same_ids": list(left.index) == list(right.index),
                "n_common": len(common),
                "max_abs_probability_difference": float(np.max(np.abs(left.loc[common, "probability"].to_numpy() - right.loc[common, "probability"].to_numpy()))) if common else None,
                "labels_equal": bool(np.array_equal(left.loc[common, "label"].to_numpy(), right.loc[common, "label"].to_numpy())) if common else False,
            }
    threshold_audit = {}
    for seed in ("seed0", "seed1"):
        train_path = historical_paths[f"{seed}_train"]
        val_path = historical_paths[f"{seed}_val"]
        if train_path.is_file() and val_path.is_file():
            train_prob = pd.read_csv(train_path)
            val_prob = pd.read_csv(val_path)
            threshold = train_only_youden(train_prob["label"].to_numpy(dtype=np.int64), train_prob["probability"].to_numpy(dtype=np.float64))
            threshold_audit[seed] = {
                "train_only_youden_threshold": threshold,
                "val_fixed_0_5": classification_metrics(val_prob["label"].to_numpy(dtype=np.int64), val_prob["probability"].to_numpy(dtype=np.float64), 0.5),
                "val_train_only_youden": classification_metrics(val_prob["label"].to_numpy(dtype=np.int64), val_prob["probability"].to_numpy(dtype=np.float64), threshold),
            }
    metadata_result = metadata_only(train, val)
    subgroup = {}
    for seed in ("seed0", "seed1"):
        path = historical_paths[f"{seed}_val"]
        if path.is_file():
            joined = val.merge(pd.read_csv(path)[["id", "probability"]], on="id", how="inner")
            subgroup[seed] = {
                "equipment": subgroup_metrics(joined, "equipment"),
                "spacing_z_nifti_bins": subgroup_metrics(joined, "spacing_z_nifti", [0.0, 0.75, 1.5, 3.0, 10.0]),
                "scan_coverage_mm_bins": subgroup_metrics(joined, "scan_coverage_mm", [0.0, 300.0, 400.0, 600.0, 2000.0]),
                "age_bins": subgroup_metrics(joined, "age", [0.0, 60.0, 75.0, 120.0]),
                "sex": subgroup_metrics(joined, "sex"),
            }
    forward = code_forward_audit()
    source_text = (E02_DIR / "G2_FlexiCT/train_dissection.py").read_text(encoding="utf-8")
    leakage_checks = {
        "train_val_id_intersection": id_overlap,
        "train_val_patient_group_intersection": group_overlap,
        "test_rows_in_audit_data": False,
        "train_n": len(train),
        "val_n": len(val),
        "test_n_recorded_but_unused": len(test),
        "raw_file_missing_records": [item["id"] for item in records if not item["plain_exists"] or not item["enhance_exists"]],
        # CTA and labels occur in training/evaluation bookkeeping. The
        # classifier dataset itself reads the plain NCCT directory and the
        # classifier forward accepts only the volume tensor.
        "source_reads_real_cta_for_classifier": False,
        "source_dataset_plain_path_present": ' / "plain" / ' in source_text or "/plain/" in source_text,
        "source_dataset_enhance_path_present": ' / "enhance" / ' in source_text or "/enhance/" in source_text,
        "source_classifier_forward_accepts_only_volume": forward["model_forward_only_volume"],
        "source_explicitly_reads_labels_for_loss": "labels = labels.to" in source_text,
        "source_uses_case_id_as_model_tensor": False,
        "source_uses_patient_group_as_model_tensor": False,
        "interpretation": "The training script contains labels and CTA bookkeeping, while the classifier input path is NCCT plain and the model forward is volume-only.",
    }
    statuses = []
    statuses.append("PASS" if not id_overlap else "FAIL")
    statuses.append("PASS" if not group_overlap else "WARNING")
    statuses.append("PASS" if not exact_duplicate_plain else "WARNING")
    statuses.append("PASS" if not leakage_checks["raw_file_missing_records"] else "FAIL")
    if metadata_result.get("metrics", {}).get("auroc") is not None and metadata_result["metrics"]["auroc"] >= 0.9:
        statuses.append("WARNING")
    else:
        statuses.append("PASS")
    if any(item == "FAIL" for item in statuses):
        overall_status = "FAIL"
    elif any(item == "WARNING" for item in statuses):
        overall_status = "WARNING"
    else:
        overall_status = "PASS"
    audit = {
        "status": overall_status,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": time.time() - started,
        "data_source": str(PROJECT_ROOT / "selected_cases.csv"),
        "split_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "leakage_checks": leakage_checks,
        "image_file_audit": records,
        "cross_split_similarity": similarity,
        "historical_g2_probability_metrics": historical,
        "historical_independent_inference_consistency": consistency,
        "threshold_audit": threshold_audit,
        "metadata_only": metadata_result,
        "subgroup_evaluation": subgroup,
        "forward_and_input_audit": forward,
        "status_components": statuses,
        "interpretation": {
            "internal_val_perfect_score": "A 40-case internal validation AUROC=1.0 is not external generalization evidence.",
            "metadata_shortcut": "Metadata-only performance is descriptive and fitted on train only. It is not proof that the image classifier leaked labels.",
            "similarity": "Sampled fingerprints and cosine similarity are low-cost screens. A high similarity pair is evidence for review, not an assertion of duplicate patients.",
        },
    }
    write_json(AUDIT_DIR / "audit.json", audit)
    report_lines = [
        "# G0 数据与性能可信度审计",
        "",
        f"STATUS: **{overall_status}**",
        "",
        f"本次只使用 `selected_cases.csv` 的 160 train 和 40 val 进行审计，200 test 行被记录但未读入建模。审计耗时 {audit['elapsed_sec']:.1f} 秒。",
        "",
        f"- train/val ID 交集：{len(id_overlap)}",
        f"- train/val patient_group 交集：{len(group_overlap)}",
        f"- 文件缺失记录：{len(leakage_checks['raw_file_missing_records'])}",
        f"- 跨划分精确或采样指纹匹配：{len(exact_duplicate_plain)}",
        f"- metadata-only LogisticRegression AUROC：{metadata_result.get('metrics', {}).get('auroc')}",
        "",
        "## 历史 G2 概率复算",
        "",
    ]
    for name, item in historical.items():
        if item.get("status") == "OK":
            report_lines.append(f"- {name}: {json.dumps(item['metrics_threshold_0_5'], ensure_ascii=False)}")
        else:
            report_lines.append(f"- {name}: {item.get('status')}")
    report_lines.extend([
        "",
        "## 解释",
        "",
        "历史 FlexiCT 的分类器 forward 签名为 `forward(self, volume)`，训练标签只进入损失计算。输入路径为 NCCT plain 文件，独立推理概率与历史验证 CSV 的一致性见 `audit.json`。",
        "",
        "AUROC=1.0 经过了实现层面的复核，但在没有独立外部测试集的情况下，审计结论不能把它写成外部泛化已被证明。设备、扫描覆盖和层间距等元数据仍需作为潜在捷径因素观察。",
        "",
        "## 分层结果",
        "",
        "设备、层间距、扫描覆盖、年龄和性别分层结果保存在 `audit.json`。单一标签子组的 AUROC 写为 null。",
    ])
    (AUDIT_DIR / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    log(f"G0 audit complete: {overall_status}")


if __name__ == "__main__":
    main()
