"""Validate frozen NCCT-only predictions against test/plain and recovered history."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parent.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate(output_dir: Path, model_id: str, expected_count: int) -> dict:
    plain_dir = PROJECT / "训练验证/test/plain"
    inputs = {
        path.name.removesuffix("_plain_0000.nii.gz"): path
        for path in plain_dir.glob("*_plain_0000.nii.gz")
    }
    rows = read_rows(output_dir / "predictions.csv")
    row_ids = [row["case_id"] for row in rows]
    if len(inputs) != expected_count or len(rows) != expected_count:
        raise RuntimeError(f"expected {expected_count} inputs and rows, got {len(inputs)} and {len(rows)}")
    if len(set(row_ids)) != expected_count or set(row_ids) != set(inputs):
        raise RuntimeError("test/plain IDs and prediction IDs do not match exactly")

    e05 = read_rows(EXP / "recovery/historical_predictions/e05/predictions.csv")
    e06 = read_rows(EXP / "recovery/historical_predictions/e06/predictions.csv")
    history = [
        {row["case_id"]: row["plain_sha256"] for row in e05},
        {row["case_id"]: row["plain_sha256"] for row in e06},
    ]
    if any(set(hashes) != set(inputs) for hashes in history):
        raise RuntimeError("historical prediction IDs differ from test/plain")

    generated_count = len(list(output_dir.glob("*_scta.nii.gz")))
    if generated_count != expected_count:
        raise RuntimeError(f"expected {expected_count} generated NIfTI files, got {generated_count}")
    historical_matches = [0, 0]
    geometry_checked = 0
    for row in rows:
        case_id = row["case_id"]
        probability = float(row["probability"])
        threshold = float(row["threshold"])
        elapsed = float(row["inference_seconds"])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError(f"invalid probability for {case_id}")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise RuntimeError(f"invalid threshold for {case_id}")
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f"invalid inference time for {case_id}")
        if int(row["predicted_label"]) != int(probability >= threshold) or row["status"] != "COMPLETE":
            raise RuntimeError(f"invalid status or label for {case_id}")
        if row["plain_sha256"] != sha256(inputs[case_id]):
            raise RuntimeError(f"input SHA256 mismatch for {case_id}")
        for index, hashes in enumerate(history):
            if row["plain_sha256"] == hashes[case_id]:
                historical_matches[index] += 1

        generated = output_dir / row["scta_file"]
        if not generated.is_file():
            raise RuntimeError(f"missing generated volume for {case_id}")
        source_image = nib.load(str(inputs[case_id]))
        output_image = nib.load(str(generated))
        if source_image.shape != output_image.shape or not np.allclose(source_image.affine, output_image.affine, atol=1e-5):
            raise RuntimeError(f"shape or affine mismatch for {case_id}")
        output_values = np.asarray(output_image.dataobj, dtype=np.float32)
        if not np.isfinite(output_values).all():
            raise RuntimeError(f"non-finite sCTA values for {case_id}")
        if output_values.min() < -1000.01 or output_values.max() > 3000.01:
            raise RuntimeError(f"sCTA HU range is outside [-1000, 3000] for {case_id}")
        for get_form in ("get_qform", "get_sform"):
            source_form = getattr(source_image, get_form)()
            output_form = getattr(output_image, get_form)()
            if (source_form is None) != (output_form is None):
                raise RuntimeError(f"{get_form} mismatch for {case_id}")
            if source_form is not None and not np.allclose(source_form, output_form, atol=1e-5):
                raise RuntimeError(f"{get_form} mismatch for {case_id}")
        geometry_checked += 1

    if historical_matches != [expected_count, expected_count]:
        raise RuntimeError(f"historical plain SHA matches are incomplete: {historical_matches}")

    result = {
        "status": "COMPLETE",
        "model_id": model_id,
        "input_split": "test/plain only",
        "test_enhance_or_labels_accessed": False,
        "input_n": len(inputs),
        "prediction_rows": len(rows),
        "unique_prediction_ids": len(set(row_ids)),
        "generated_scta_nifti": generated_count,
        "input_id_coverage_exact": True,
        "historical_plain_sha256_match_e05": historical_matches[0],
        "historical_plain_sha256_match_e06": historical_matches[1],
        "shape_affine_qform_sform_checked": geometry_checked,
        "finite_and_hu_range_checked_after_reload": geometry_checked,
        "probability_and_label_rows_checked": len(rows),
        "predictions_sha256": sha256(output_dir / "predictions.csv"),
        "generator_sha256": rows[0]["generator_sha256"],
        "classifier_sha256": rows[0]["classifier_sha256"],
        "official_schema": "OFFICIAL_SCHEMA_UNVERIFIED",
    }
    result_path = EXP / "recovery" / f"{model_id.lower()}_test200_validation.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--expected-count", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(validate(args.output_dir, args.model_id, args.expected_count), indent=2))


if __name__ == "__main__":
    main()
