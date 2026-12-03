#!/usr/bin/env python3
"""Package complete NCCT-only inference outputs for the challenge submission."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import nibabel as nib
import numpy as np


def case_id(path: Path) -> str:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    if name.endswith("_plain_0000"):
        name = name[:-len("_plain_0000")]
    return name


def input_files(input_dir: Path) -> list[Path]:
    files = sorted([*input_dir.glob("*.nii.gz"), *input_dir.glob("*.nii")])
    if not files:
        raise FileNotFoundError(f"no NIfTI files found in {input_dir}")
    ids = [case_id(path) for path in files]
    if len(set(ids)) != len(ids):
        raise ValueError("input directory contains duplicate Case IDs")
    return files


def inference_records(inference_dir: Path,
                      predictions: dict[str, dict[str, str]]) -> dict[str, dict]:
    records = {}
    record_paths = sorted((inference_dir / "case_records").glob("*.json"))
    if not record_paths:
        for identifier, row in predictions.items():
            affine_match = row.get("affine_match", "").lower() == "true"
            records[identifier] = {
                "case_id": identifier,
                "status": row.get("status"),
                "affine_match": affine_match,
                "synthetic_cta_path": row.get("synthetic_cta_path"),
            }
        return records
    for path in record_paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        identifier = str(record.get("case_id", ""))
        if not identifier or identifier in records:
            raise ValueError("inference records contain an empty or duplicate Case ID")
        if record.get("status") != "COMPLETE" or record.get("affine_match") is not True:
            raise ValueError(f"inference record {identifier} is incomplete or has changed geometry")
        records[identifier] = record
    return records


def prediction_rows(inference_dir: Path) -> dict[str, dict[str, str]]:
    rows = {}
    for path in sorted(inference_dir.glob("predictions_shard_*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                identifier = row.get("case_id", "").removesuffix("_plain_0000")
                if not identifier or identifier in rows or row.get("status") != "COMPLETE":
                    raise ValueError("prediction shards contain an invalid or duplicate case")
                rows[identifier] = row
    if not rows:
        raise FileNotFoundError(f"no prediction CSV files found in {inference_dir}")
    return rows


def verify_geometry(input_path: Path, output_path: Path) -> None:
    source = nib.load(str(input_path), mmap=True)
    output = nib.load(str(output_path), mmap=True)
    same_shape = tuple(source.shape) == tuple(output.shape)
    same_affine = np.allclose(source.affine, output.affine, rtol=0.0, atol=1e-5)
    del source, output
    if not same_shape or not same_affine:
        raise ValueError(f"CTA geometry does not match the NCCT input {input_path.name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sources = {case_id(path): path for path in input_files(args.input_dir)}
    predictions = prediction_rows(args.inference_dir)
    records = inference_records(args.inference_dir, predictions)
    expected_ids = set(sources)
    if set(records) != expected_ids or set(predictions) != expected_ids:
        raise ValueError("input NIfTI, completed inference, and prediction IDs must match exactly")

    scta_root = (args.inference_dir / "scta").resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.output_dir / "synthetic_cta.zip"
    temporary_archive = archive_path.with_suffix(".zip.tmp")
    rows = []
    with ZipFile(temporary_archive, "w", compression=ZIP_STORED, allowZip64=True) as archive:
        for identifier in sorted(expected_ids):
            record = records[identifier]
            generated_path = Path(record["synthetic_cta_path"]).resolve()
            if not generated_path.is_relative_to(scta_root) or not generated_path.is_file():
                raise ValueError(f"synthetic CTA for {identifier} is missing from the inference directory")
            verify_geometry(sources[identifier], generated_path)
            archive.write(generated_path, arcname=f"{identifier}.nii.gz")
            row = predictions[identifier]
            probability = float(row["dissection_probability"])
            predicted_label = int(row["predicted_label"])
            threshold = float(row.get("threshold", "0.5"))
            if not 0.0 <= probability <= 1.0 or predicted_label not in (0, 1):
                raise ValueError(f"invalid classification output for {identifier}")
            if predicted_label != int(probability >= threshold):
                raise ValueError(f"predicted label and frozen threshold disagree for {identifier}")
            rows.append({"Case ID": identifier, "Prediction": predicted_label,
                         "Probability": f"{probability:.10g}"})
    os.replace(temporary_archive, archive_path)

    csv_path = args.output_dir / "predictions.csv"
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Case ID", "Prediction", "Probability"])
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_csv, csv_path)
    print(json.dumps({"status": "COMPLETE", "cases": len(rows),
                      "synthetic_cta_zip": str(archive_path),
                      "classification_csv": str(csv_path),
                      "nifti_geometry_verified": True,
                      "hu_values_preserved": True,
                      "official_schema": "OFFICIAL_SCHEMA_UNVERIFIED"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
