"""Validate all official NIfTI, CSV and ZIP64 submission artifacts."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "code"))
import infer
import nibabel as nib
import numpy as np
from scipy.special import expit


def validate(run_dir, submission_dir, input_dir):
    run_dir = Path(run_dir)
    submission_dir = Path(submission_dir)
    input_dir = Path(input_dir).resolve(strict=True)
    manifest = infer.read_json(PACKAGE_ROOT / "audit/input_manifest.json")
    if len(manifest.get("records", [])) != 80:
        raise ValueError("input manifest does not describe 80 cases")
    cases = {row["case_id"]: row for row in manifest["records"]}
    if len(cases) != 80:
        raise ValueError("input manifest has duplicate case IDs")
    config = infer.read_json(PACKAGE_ROOT / "configs/final_system.json")
    expected_weights = {item["role"]: item["sha256"] for item in config["weights"]
                        if item["role"] in ("C-503", "C-1208", "C-2026", "R-503", "R-1208")}
    csv_path = submission_dir / "predictions.csv"
    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["case_id", "predicted_label", "probability"]:
            raise ValueError("CSV header differs from the required three-column format")
        predictions = list(reader)
    if len(predictions) != 80 or len({row["case_id"] for row in predictions}) != 80:
        raise ValueError("CSV must have exactly one row for each of 80 cases")
    if [row["case_id"] for row in predictions] != sorted(cases):
        raise ValueError("CSV case IDs are missing, duplicated or not deterministically sorted")
    for row in predictions:
        probability = float(row["probability"])
        label = int(row["predicted_label"])
        receipt = infer.read_json(run_dir / "cases" / f"{row['case_id']}.json")
        c_names = ("C-503", "C-1208", "C-2026")
        r_names = ("R-503", "R-1208")
        z_c = receipt.get("z_c", {})
        z_r = receipt.get("z_r", {})
        if set(z_c) != set(c_names) or set(z_r) != set(r_names):
            raise ValueError(f"missing classifier member logits for {row['case_id']}")
        if receipt.get("weight_sha256") != expected_weights:
            raise ValueError(f"classifier weight identity differs for {row['case_id']}")
        p_c = float(np.mean(np.asarray([expit(np.float64(z_c[name])) for name in c_names], dtype=np.float64)))
        p_r = float(np.mean(np.asarray([expit(np.float64(z_r[name])) for name in r_names], dtype=np.float64)))
        p_final = float(np.float64(0.5) * np.float64(p_c) + np.float64(0.5) * np.float64(p_r))
        if (receipt.get("generation_status") != "COMPLETE"
                or receipt.get("classification_status") != "COMPLETE"
                or receipt.get("fallback_status") != "NONE"
                or receipt.get("input_sha256") != cases[row["case_id"]]["sha256"]
                or receipt.get("scta_sha256") is None
                or int(receipt.get("prior", {}).get("mask_voxels", 0)) < 32
                or receipt.get("prior_sha256") != receipt.get("prior", {}).get("cache", {}).get("sha256")
                or receipt.get("p_c") != p_c or receipt.get("p_r") != p_r
                or receipt.get("p_final") != p_final):
            raise ValueError(f"case receipt provenance or fixed fusion differs for {row['case_id']}")
        if (not np.isfinite(probability) or not 0 <= probability <= 1 or label not in (0, 1)
                or label != int(probability >= 0.5)
                or probability != float(receipt["p_final"])
                or label != int(receipt["predicted_label"])):
            raise ValueError(f"CSV probability/label differs from case receipt for {row['case_id']}")
    expected_names = {f"{case}_enhance.nii.gz" for case in cases}
    zip_path = submission_dir / "synthetic_CTA.zip"
    actual_names = set()
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = archive.infolist()
        if len(members) != 80 or len({item.filename for item in members}) != 80:
            raise ValueError("ZIP must contain exactly 80 uniquely named files")
        for member in members:
            name = member.filename
            if name != Path(name).name or name not in expected_names:
                raise ValueError(f"invalid ZIP member path {name!r}")
            case_id = name.removesuffix("_enhance.nii.gz")
            receipt = infer.read_json(run_dir / "cases" / f"{case_id}.json")
            input_path = input_dir / f"{case_id}{infer.INPUT_SUFFIX}"
            if not input_path.is_file() or infer.sha256(input_path) != cases[case_id]["sha256"]:
                raise ValueError(f"input identity differs for {case_id}")
            infer.generation_backend.drop(input_path)
            original = nib.load(str(input_path), mmap=True)
            with tempfile.NamedTemporaryFile(prefix=f"{case_id}.", suffix=".nii.gz", dir=run_dir, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                digest = hashlib.sha256()
                with archive.open(member, "r") as stream:
                    while block := stream.read(8 * 1024 * 1024):
                        temporary.write(block)
                        digest.update(block)
            try:
                if temporary_path.stat().st_size != member.file_size or digest.hexdigest() != receipt["scta_sha256"]:
                    raise ValueError(f"ZIP member SHA256 or size differs for {case_id}")
                generated = nib.load(str(temporary_path), mmap=True)
                infer.verify_native(original, generated)
                hu, _ = infer.load_volume(temporary_path)
                if not np.isfinite(hu).all():
                    raise ValueError(f"nonfinite generated HU values for {case_id}")
                del hu
            finally:
                infer.generation_backend.drop(temporary_path)
                temporary_path.unlink(missing_ok=True)
                infer.generation_backend.drop(input_path)
            actual_names.add(name)
    infer.generation_backend.drop(zip_path)
    if actual_names != expected_names:
        raise ValueError("ZIP members do not match the Test80 input queue")
    result = {
        "status":"PASS", "final_state":"SUBMISSION_RESULTS_READY", "cases":80,
        "generation_completed":80, "classification_completed":80,
        "normal_classifier_member_forwards":400, "fallback_cases":0,
        "csv_rows":len(predictions), "zip_members":len(actual_names),
        "nifti_shape_affine_qform_sform_hu":"PASS", "csv_threshold_and_probabilities":"PASS",
        "zip_stream_sha256":"PASS", "zip_crc":"PASS",
        "zip_sha256":infer.sha256(zip_path), "zip_size_bytes":zip_path.stat().st_size,
        "csv_sha256":infer.sha256(csv_path), "csv_size_bytes":csv_path.stat().st_size,
    }
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--submission-dir',type=Path,default=PACKAGE_ROOT/'submission')
    parser.add_argument('--result-json',type=Path)
    args=parser.parse_args()
    result=validate(args.run_dir,args.submission_dir,args.input_dir)
    if args.result_json:
        infer.atomic_json(args.result_json,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
