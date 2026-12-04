"""Validate and optionally package NCCT-only sCTA and patient predictions."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import nibabel as nib
import numpy as np


DEFAULT_SCHEMA = {
    "archive_name": "synthetic_cta.zip",
    "csv_name": "predictions.csv",
    "case_id_column": "Case ID",
    "prediction_column": "Prediction",
    "probability_column": "Probability",
    "archive_suffix": ".nii.gz",
}


def case_id(path: Path) -> str:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name.removesuffix("_plain_0000")


def read_predictions(path: Path):
    rows = {}
    for csv_path in sorted(path.glob("predictions_shard_*.csv")):
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                identifier = row.get("case_id", "").removesuffix("_plain_0000")
                if not identifier or identifier in rows or row.get("status") != "COMPLETE":
                    raise ValueError(f"invalid or duplicate prediction row in {csv_path}")
                rows[identifier] = row
    if not rows:
        raise FileNotFoundError(f"no prediction shards found under {path}")
    return rows


def read_records(path: Path):
    records = {}
    for record_path in sorted((path / "case_records").glob("*.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        identifier = str(record.get("case_id", ""))
        if not identifier or identifier in records or record.get("status") != "COMPLETE":
            raise ValueError(f"invalid inference record {record_path}")
        records[identifier] = record
    if not records:
        raise FileNotFoundError(f"no case records found under {path}")
    return records


def verify_geometry(source_path: Path, output_path: Path):
    source = nib.load(str(source_path), mmap=True)
    output = nib.load(str(output_path), mmap=True)
    same = (source.shape == output.shape and np.allclose(source.affine, output.affine, rtol=0, atol=1e-5)
            and output.dataobj.slope == 1.0 and output.dataobj.inter == 0.0)
    del source, output
    if not same:
        raise ValueError(f"shape, affine or HU slope differs for {source_path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--config-sha256")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    schema = dict(DEFAULT_SCHEMA)
    if args.schema:
        schema.update(json.loads(args.schema.read_text(encoding="utf-8")))
    sources = {}
    for path in sorted([*args.input_dir.glob("*.nii.gz"), *args.input_dir.glob("*.nii")]):
        identifier = case_id(path)
        if identifier in sources:
            raise ValueError(f"duplicate input case {identifier}")
        sources[identifier] = path
    predictions = read_predictions(args.inference_dir)
    records = read_records(args.inference_dir)
    if set(sources) != set(predictions) or set(sources) != set(records):
        raise ValueError("input, inference records and prediction shards have different case sets")
    rows = []
    archive_cases = []
    for identifier in sorted(sources):
        record = records[identifier]
        if args.config_sha256 and record.get("config_sha256") != args.config_sha256:
            raise ValueError(f"config identity differs for {identifier}")
        output = Path(record["synthetic_cta_path"]).resolve()
        scta_root = (args.inference_dir / "scta").resolve()
        if not output.is_relative_to(scta_root) or not output.is_file():
            raise ValueError(f"sCTA output is outside the inference directory for {identifier}")
        verify_geometry(sources[identifier], output)
        probability = float(predictions[identifier]["dissection_probability"])
        predicted = int(predictions[identifier]["predicted_label"])
        threshold = float(predictions[identifier].get("threshold", .5))
        if not 0 <= probability <= 1 or predicted != int(probability >= threshold):
            raise ValueError(f"prediction and threshold disagree for {identifier}")
        archive_cases.append((identifier, output))
        rows.append({schema["case_id_column"]: identifier,
                     schema["prediction_column"]: predicted,
                     schema["probability_column"]: f"{probability:.10g}"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.validate_only:
        archive_path = args.output_dir / schema["archive_name"]
        temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
        with ZipFile(temporary, "w", compression=ZIP_STORED, allowZip64=True) as archive:
            for identifier, output in archive_cases:
                archive.write(output, arcname=identifier + schema["archive_suffix"])
        os.replace(temporary, archive_path)
        csv_path = args.output_dir / schema["csv_name"]
        temporary_csv = csv_path.with_suffix(csv_path.suffix + ".tmp")
        with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_csv, csv_path)
    print(json.dumps({"status": "COMPLETE", "validate_only": args.validate_only,
                      "cases": len(rows), "schema": schema,
                      "nifti_geometry_hu_verified": True}, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
