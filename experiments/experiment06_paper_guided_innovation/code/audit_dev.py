"""Audit only train/val paired NIfTI files for Experiment06.

The audit deliberately does not enumerate or read the local test split.  It
records source hashes, canonical RAS geometry, HU ranges and the two known
duplicate pairs so every later cache can be fingerprinted.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "runs/G0_foundation/audit.json"
DUPLICATES = {"CT202202080242", "CT202208040959"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(path: Path) -> dict:
    image = nib.load(str(path), mmap=True)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError(f"invalid NIfTI geometry: {path}")
    canonical = nib.as_closest_canonical(image)
    values = np.asarray(canonical.dataobj)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite voxels: {path}")
    finite = values.astype(np.float32, copy=False)
    percentiles = np.percentile(finite, [0.1, 1, 50, 99, 99.9]).tolist()
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "shape_xyz": list(map(int, canonical.shape)),
        "canonical_spacing_mm": [float(v) for v in canonical.header.get_zooms()[:3]],
        "canonical_affine": np.asarray(canonical.affine, dtype=float).round(6).tolist(),
        "raw_min": float(finite.min()),
        "raw_max": float(finite.max()),
        "raw_mean": float(finite.mean()),
        "raw_percentiles": percentiles,
        "fraction_below_minus_1000": float(np.mean(finite < -1000.0)),
        "fraction_above_3000": float(np.mean(finite > 3000.0)),
    }


def main() -> None:
    # E05 already performed the full byte-level development audit.  Reuse that
    # immutable record when present so this run does not decompress roughly
    # 200 large paired volumes again.  The E06 record filters out test cases,
    # adds labels, and records the provenance of the reused source audit.
    historical = ROOT / "experiments/experiment05_external_generalization/runs/G0_audit/audit.json"
    if historical.exists():
        source = json.loads(historical.read_text(encoding="utf-8"))
        selected = {}
        with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] in {"train", "val"}:
                    selected[row["id"]] = row
        records = []
        for record in source["cases"]:
            if record["split"] not in {"train", "val"}:
                continue
            row = selected[record["id"]]
            item = dict(record)
            item["label"] = int(row["label"])
            item["sex"] = row.get("sex", "")
            item["age"] = row.get("age", "")
            item["eligible"] = bool(record["eligible"])
            records.append(item)
        eligible_train = [r for r in records if r["split"] == "train" and r["eligible"]]
        eligible_val = [r for r in records if r["split"] == "val" and r["eligible"]]
        if len(records) != 200 or len(eligible_train) != 158 or len(eligible_val) != 40:
            raise RuntimeError("historical development audit has unexpected counts")
        result = {
            "status": "COMPLETE",
            "scope": ["train", "val"],
            "test_read": False,
            "generated_by": str(Path(__file__).relative_to(ROOT)),
            "reused_historical_audit": str(historical.relative_to(ROOT)),
            "historical_audit_sha256": sha256(historical),
            "cases": records,
            "summary": {
                "all_pairs": len(records),
                "eligible_train": len(eligible_train),
                "eligible_val": len(eligible_val),
                "excluded": [r["id"] for r in records if not r["eligible"]],
                "raw_hu_stats_source": "E05 byte-level audit, unchanged source files",
            },
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_name(f".{OUT.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, OUT)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
        return
    selected = {}
    with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] in {"train", "val"}:
                selected[row["id"]] = row
    records = []
    for case_id, row in sorted(selected.items()):
        split = row["split"]
        plain_path = ROOT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"
        enhance_path = ROOT / "训练验证" / split / "enhance" / f"{case_id}_enhance.nii.gz"
        if not plain_path.exists() or not enhance_path.exists():
            raise FileNotFoundError(f"missing paired development files for {case_id}")
        plain = summarize(plain_path)
        enhance = summarize(enhance_path)
        same_shape = plain["shape_xyz"] == enhance["shape_xyz"]
        same_affine = np.allclose(plain["canonical_affine"], enhance["canonical_affine"], atol=1e-4)
        duplicate = plain["sha256"] == enhance["sha256"] or case_id in DUPLICATES
        records.append({
            "id": case_id,
            "split": split,
            "patient_group": row["patient_group"],
            "label": int(row["label"]),
            "hospital": row.get("hospital", ""),
            "equipment": row.get("equipment", ""),
            "sex": row.get("sex", ""),
            "age": row.get("age", ""),
            "spacing_z_nifti": float(row.get("spacing_z_nifti", plain["canonical_spacing_mm"][2])),
            "plain": plain,
            "enhance": enhance,
            "paired_shape_pass": same_shape,
            "paired_affine_pass": same_affine,
            "duplicate_plain_enhance": duplicate,
            "eligible": bool(same_shape and same_affine and not duplicate),
        })
    if len(records) != 200:
        raise RuntimeError(f"expected 200 development pairs, found {len(records)}")
    eligible_train = [r for r in records if r["split"] == "train" and r["eligible"]]
    eligible_val = [r for r in records if r["split"] == "val" and r["eligible"]]
    if len(eligible_train) != 158 or len(eligible_val) != 40:
        raise RuntimeError(f"unexpected eligible counts train={len(eligible_train)} val={len(eligible_val)}")
    result = {
        "status": "COMPLETE",
        "scope": ["train", "val"],
        "test_read": False,
        "generated_by": str(Path(__file__).relative_to(ROOT)),
        "cases": records,
        "summary": {
            "all_pairs": len(records),
            "eligible_train": len(eligible_train),
            "eligible_val": len(eligible_val),
            "excluded": [r["id"] for r in records if not r["eligible"]],
            "raw_hu_min": float(min(r["plain"]["raw_min"] for r in records)),
            "raw_hu_max": float(max(r["plain"]["raw_max"] for r in records)),
            "raw_below_minus_1000_fraction_mean": float(np.mean([r["plain"]["fraction_below_minus_1000"] for r in records])),
            "raw_above_3000_fraction_mean": float(np.mean([r["plain"]["fraction_above_3000"] for r in records])),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(f".{OUT.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
