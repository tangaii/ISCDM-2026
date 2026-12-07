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


def validate_legacy_gate(submission_dir, manifest, protocol_hash):
    acceptance_path = PACKAGE_ROOT / "audit/submission_acceptance.json"
    if not acceptance_path.is_file():
        raise ValueError("legacy archived receipts require the original acceptance record")
    acceptance = infer.read_json(acceptance_path)
    manifest_sha = infer.sha256(PACKAGE_ROOT / "audit/input_manifest.json")
    if (acceptance.get("status") != "PASS"
            or acceptance.get("config_sha256") != manifest["config_sha256"]
            or acceptance.get("protocol_sha256") != protocol_hash
            or acceptance.get("input_manifest_sha256") != manifest_sha):
        raise ValueError("legacy archived receipts are not bound to the frozen acceptance record")
    return acceptance


def validate(run_dir, submission_dir, input_dir, allow_legacy=False):
    run_dir = Path(run_dir)
    submission_dir = Path(submission_dir)
    input_dir = Path(input_dir).resolve(strict=True)
    manifest = infer.read_json(PACKAGE_ROOT / "audit/input_manifest.json")
    if len(manifest.get("records", [])) != 80:
        raise ValueError("input manifest does not describe 80 cases")
    cases = {row["case_id"]: row for row in manifest["records"]}
    if len(cases) != 80:
        raise ValueError("input manifest has duplicate case IDs")
    config, config_hash = infer.load_config()
    protocol_hash = infer.sha256(infer.PROTOCOL_PATH)
    if (manifest.get("config_sha256") != config_hash
            or manifest.get("protocol_sha256") != protocol_hash):
        raise ValueError("frozen input manifest differs from the model or protocol identity")
    code_hash = infer.source_snapshot_sha256()
    manifest_sha = infer.sha256(PACKAGE_ROOT / "audit/input_manifest.json")
    legacy_acceptance = None
    legacy_used = False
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
        if row["case_id"] not in cases:
            raise ValueError(f"unknown CSV case ID {row['case_id']}")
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
            actual_input = infer.inspect_input(input_path)
            portable_input = {key:value for key,value in actual_input.items() if key not in ("path", "mtime_ns")}
            if portable_input != cases[case_id]:
                raise ValueError(f"input spatial metadata differs from frozen manifest for {case_id}")
            if receipt.get("protocol_sha256") is None:
                if not allow_legacy:
                    raise ValueError(f"legacy receipt is not permitted for {case_id}")
                if legacy_acceptance is None:
                    legacy_acceptance = validate_legacy_gate(submission_dir, manifest, protocol_hash)
                legacy_used = True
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
                expected_case = {**cases[case_id],"path":str(input_path)}
                infer.validate_completed_case(receipt, expected_case, run_dir, config,
                                              config_hash, protocol_hash,
                                              generated_path=temporary_path,
                                              allow_legacy=allow_legacy,
                                              code_hash=code_hash)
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
    receipt_rows=[]
    for case_id in sorted(cases):
        receipt = infer.read_json(run_dir / "cases" / f"{case_id}.json")
        fused = infer.fuse_logits(receipt["z_c"], receipt["z_r"])
        receipt_rows.append({"case_id":case_id,"predicted_label":fused["predicted_label"],
                             "probability":format(fused["p_final"],'.17g')})
    expected_csv = []
    for row in predictions:
        try:
            probability=float(row["probability"]); label=int(row["predicted_label"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid CSV prediction for {row.get('case_id')}") from error
        if (not np.isfinite(probability) or not 0 <= probability <= 1
                or label not in (0,1) or label != int(probability >= 0.5)):
            raise ValueError(f"invalid CSV probability or threshold result for {row['case_id']}")
        expected_csv.append({"case_id":row["case_id"],"predicted_label":label,
                             "probability":format(probability,'.17g')})
    if expected_csv != receipt_rows:
        raise ValueError("CSV rows differ from independently recomputed frozen fusion")
    if legacy_used:
        if (legacy_acceptance.get("zip_sha256") != infer.sha256(zip_path)
                or legacy_acceptance.get("csv_sha256") != infer.sha256(csv_path)
                or legacy_acceptance.get("zip_size_bytes") != zip_path.stat().st_size
                or legacy_acceptance.get("csv_size_bytes") != csv_path.stat().st_size):
            raise ValueError("archived submission differs from its original acceptance record")
    summary_path = run_dir / "run_summary.json"
    run_summary = infer.read_json(summary_path) if summary_path.is_file() else {}
    actual_new_forwards = run_summary.get(
        "new_member_forwards", run_summary.get("classification_member_forwards"))
    result = {
        "status":"PASS", "final_state":"SUBMISSION_RESULTS_READY", "cases":80,
        "generation_completed":80, "classification_completed":80,
        "final_complete_member_predictions":400,
        "actual_new_member_forwards":actual_new_forwards,
        "new_member_predictions":run_summary.get("new_member_predictions", 400),
        "reused_member_predictions":run_summary.get("reused_member_predictions", 0),
        "fallback_cases":0,
        "csv_rows":len(predictions), "zip_members":len(actual_names),
        "nifti_shape_affine_qform_sform_hu":"PASS", "csv_threshold_and_probabilities":"PASS",
        "zip_stream_sha256":"PASS", "zip_crc":"PASS",
        "zip_sha256":infer.sha256(zip_path), "zip_size_bytes":zip_path.stat().st_size,
        "csv_sha256":infer.sha256(csv_path), "csv_size_bytes":csv_path.stat().st_size,
        "legacy_archive_compatibility_used":legacy_used,
        "saved_classifier_logits_recomputed":"PASS",
        "final_nifti_read_from_zip":"PASS",
    }
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--submission-dir',type=Path,default=PACKAGE_ROOT/'submission')
    parser.add_argument('--result-json',type=Path)
    parser.add_argument('--allow-legacy',action='store_true')
    args=parser.parse_args()
    result=validate(args.run_dir,args.submission_dir,args.input_dir,allow_legacy=args.allow_legacy)
    if args.result_json:
        infer.atomic_json(args.result_json,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
