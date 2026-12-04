"""Score native sCTA with the pinned E07 functions and fixed case manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
E07 = ROOT.parent / "experiment07_safe_recovery_innovation"
E09 = ROOT.parent / "experiment09_aorta_refinement_ensemble"
ROI_ROOT = E07 / "runs/G0_recovery/aorta_roi_reference"
VENDOR = ROOT / "vendor/ISICDM-2026-Challenge-4"
sys.path.append(str(E07 / "code"))

from evaluate_g4_test200 import atomic_json, drop_file_cache, evaluation_grid, load_resampled, roi_bbox
from metrics_chunked import generation_metrics_chunked, generation_metrics_roi_chunked


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stamp(path):
    st = path.stat()
    return [str(path.resolve()), st.st_size, st.st_mtime_ns]


def manifest(split):
    with (ROOT / "configs/case_manifest.csv").open() as stream:
        rows = sorted((row for row in csv.DictReader(stream) if row["split"] == split),
                      key=lambda row: row["id"])
    expected = {"train": 158, "val": 40, "test": 200}[split]
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(f"incorrect cohort manifest for {split}")
    return rows


def canonical_image(path):
    # Resampling uses the E07 implementation, including NIfTI slope/intercept.
    return nib.as_closest_canonical(nib.load(str(path), mmap=True))


def native_check(source, image):
    if image.shape != source.shape or not np.allclose(image.affine, source.affine, atol=1e-5, rtol=0):
        raise ValueError("native NCCT and prediction physical grids differ")


def local_reference(target, mask, affine):
    indices = roi_bbox(mask, halo=3)
    local_affine = affine.copy()
    local_affine[:3, 3] = nib.affines.apply_affine(affine, [s.start for s in indices])
    local_mask = mask[indices].copy()
    return local_mask, local_affine, load_resampled(target, local_mask.shape, local_affine, 1)


def reference(row, source, full, expand):
    identifier, split = row["id"], row["split"]
    mask_path = ROI_ROOT / split / identifier / "aorta.nii.gz"
    qc = json.loads(mask_path.with_name("qc.json").read_text())
    if qc["status"] != "COMPLETE" or qc["qc_status"] != "PASS":
        raise ValueError(f"fixed ROI failed QC {identifier}")
    target_path = Path(row["source_cta"])
    _, shape, affine, spacing = evaluation_grid(source)
    target = canonical_image(target_path)
    target = nib.Nifti1Image(np.asarray(target.dataobj, dtype=np.float32), target.affine)
    mask = canonical_image(mask_path)
    native_check(target, mask)
    roi = load_resampled(mask, shape, affine, 0) > 0.5
    local = local_reference(target, roi, affine)
    dilated = local_reference(target, distance_transform_edt(~roi, sampling=spacing) <= 4., affine) if expand else None
    whole = (shape, affine, load_resampled(target, shape, affine, 1)) if full else None
    drop_file_cache(target_path)
    drop_file_cache(mask_path)
    return local, dilated, whole


def score(prediction, context):
    local, dilated, whole = context
    out = {}
    for spec, prefix in ((local, "roi_"), (dilated, "roi_4mm_")):
        if spec is not None:
            roi, affine, target = spec
            generated = load_resampled(prediction, roi.shape, affine, 1)
            if not np.isfinite(generated).all():
                raise ValueError("nonfinite generation")
            metrics = generation_metrics_roi_chunked(target, generated, roi)
            out.update({prefix + field.removeprefix("roi_"): value for field, value in metrics.items()})
    if whole is not None:
        shape, affine, target = whole
        generated = load_resampled(prediction, shape, affine, 1)
        metrics = generation_metrics_chunked(target, generated)
        out.update({"full_" + field: value for field, value in metrics.items()})
    return out


def cached_case(directory, row, model_signature, inputs):
    identifier = row["id"]
    source, target = Path(row["source_ncct"]), Path(row["source_cta"])
    mask = ROI_ROOT / row["split"] / identifier / "aorta.nii.gz"
    signature = {"models": model_signature, "evaluation": "E07 native 2mm RAS 4000 HU 7x7x7",
                 "inputs": [stamp(p) for p in (source, target, mask, *inputs)]}
    path = directory / "case" / f"{identifier}.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous["signature"] == signature:
            return path, signature, previous
    return path, signature, None


def finish_case(path, signature, row, metrics, start, **extra):
    atomic_json(path, {"case_id": row["id"], "label": int(row["label"]),
                       "signature": signature, "metrics": metrics,
                       "seconds": monotonic() - start, **extra})


def aggregate(stage, split, directory, candidates):
    rows = manifest(split)
    result = {"stage": stage, "cohort": split, "expected": len(rows), "candidates": {}}
    patient_rows = []
    for row in rows:
        path = directory / "case" / f"{row['id']}.json"
        if not path.is_file():
            continue
        obj = json.loads(path.read_text())
        if obj["case_id"] != row["id"] or set(obj["metrics"]) != set(candidates):
            raise ValueError(f"inconsistent case record {path}")
        for name, scores in obj["metrics"].items():
            patient_rows.append({"case_id": row["id"], "label": int(row["label"]), "candidate": name,
                                 **scores, "case_seconds": obj["seconds"]})
    result["status"] = "COMPLETE" if len(patient_rows) == len(rows) * len(candidates) else "PARTIAL"
    for candidate in candidates:
        split_rows = [row for row in patient_rows if row["candidate"] == candidate]
        exclude = {"case_id", "label", "candidate", "case_seconds"}
        means = {k: float(np.mean([row[k] for row in split_rows])) for k in split_rows[0]
                 if k not in exclude and not k.endswith(("count", "centres"))} if split_rows else {}
        result["candidates"][candidate] = {"n": len(split_rows), "metrics": means,
                                           "sum_case_seconds": sum(row["case_seconds"] for row in split_rows)}
    if patient_rows:
        temporary = directory / ".case_metrics.csv"
        with temporary.open("w", newline="") as stream:
            fields = list(dict.fromkeys(key for row in patient_rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(patient_rows)
        os.replace(temporary, directory / "case_metrics.csv")
    atomic_json(directory / "summary.json", result)
    print(json.dumps(result), flush=True)
