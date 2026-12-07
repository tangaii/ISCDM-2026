"""Build the official ZIP64 CTA archive and frozen three-column CSV."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
import zipfile

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "code"))
import infer

CASE_ID = re.compile(r"[A-Za-z0-9_-]{1,96}")


def load_complete_records(run_dir, manifest):
    run_dir = Path(run_dir)
    rows = []
    for expected in manifest["records"]:
        case_id = expected["case_id"]
        receipt_path = run_dir / "cases" / f"{case_id}.json"
        image_path = run_dir / "scta" / f"{case_id}_enhance.nii.gz"
        if not receipt_path.is_file() or not image_path.is_file():
            raise ValueError(f"missing completed case artifact for {case_id}")
        receipt = infer.read_json(receipt_path)
        if (receipt.get("status") != "COMPLETE"
                or receipt.get("input_sha256") != expected["sha256"]
                or receipt.get("config_sha256") != manifest["config_sha256"]
                or receipt.get("generation_status") != "COMPLETE"
                or receipt.get("classification_status") != "COMPLETE"
                or receipt.get("fallback_status") != "NONE"):
            raise ValueError(f"case receipt identity/status mismatch for {case_id}")
        if infer.sha256(image_path) != receipt.get("scta_sha256"):
            raise ValueError(f"NIfTI SHA256 mismatch for {case_id}")
        infer.generation_backend.drop(image_path)
        if not CASE_ID.fullmatch(case_id):
            raise ValueError(f"invalid case ID {case_id}")
        rows.append((case_id, image_path, receipt))
    if len(rows) != 80 or len({row[0] for row in rows}) != 80:
        raise ValueError("submission must contain exactly 80 unique cases")
    return rows


def make_csv(rows, destination):
    output = []
    for case_id, _, receipt in rows:
        probability = float(receipt["p_final"])
        label = int(receipt["predicted_label"])
        if not 0 <= probability <= 1 or label != int(probability >= 0.5):
            raise ValueError(f"invalid final probability or threshold result for {case_id}")
        output.append({"case_id": case_id, "predicted_label": label,
                       "probability": format(probability, ".17g")})
    infer.atomic_csv(destination, output)


def make_zip(rows, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for case_id, path, _ in rows:
            archive.write(path, arcname=f"{case_id}_enhance.nii.gz")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    for _, path, _ in rows:
        infer.generation_backend.drop(path)
    infer.generation_backend.drop(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--submission-dir", type=Path, default=PACKAGE_ROOT / "submission")
    args = parser.parse_args()
    manifest = infer.read_json(PACKAGE_ROOT / "audit/input_manifest.json")
    if manifest.get("status") != "FROZEN_AUTHORIZED_TEST80":
        raise ValueError("frozen official Test80 manifest is unavailable")
    rows = load_complete_records(args.run_dir, manifest)
    args.submission_dir.mkdir(parents=True, exist_ok=True)
    make_csv(rows, args.submission_dir / "predictions.csv")
    make_zip(rows, args.submission_dir / "synthetic_CTA.zip")
    print(json.dumps({"status":"PACKAGED","cases":len(rows),
                      "zip":str(args.submission_dir/"synthetic_CTA.zip"),
                      "csv":str(args.submission_dir/"predictions.csv")},ensure_ascii=False))


if __name__ == "__main__":
    main()
