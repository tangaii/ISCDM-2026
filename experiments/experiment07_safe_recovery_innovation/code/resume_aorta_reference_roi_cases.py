#!/usr/bin/env python3
"""Resume missing fixed Val40 reference ROIs in isolated per-case processes."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
OUTPUT_ROOT = EXP / "runs/G0_recovery/aorta_roi_reference"
QUEUE_ROOT = EXP / "runs/G0_recovery/aorta_roi_val40_case_queue"
BUILDER = EXP / "code/build_aorta_reference_roi.py"
EXCLUDED = {"CT202202080242", "CT202208040959"}


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def selected_val_ids() -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        return sorted(row["id"] for row in rows if row["split"] == "val" and row["id"] not in EXCLUDED)


def qc_record(case_id: str) -> dict | None:
    qc_path = OUTPUT_ROOT / "val" / case_id / "qc.json"
    mask_path = OUTPUT_ROOT / "val" / case_id / "aorta.nii.gz"
    if not qc_path.is_file() or not mask_path.is_file():
        return None
    try:
        record = json.loads(qc_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if record.get("status") != "COMPLETE":
        return None
    return record


def write_status(case_ids: list[str], status: str, current_case: str | None = None) -> dict:
    records = {case_id: qc_record(case_id) for case_id in case_ids}
    completed = [record for record in records.values() if record]
    qc_pass = sum(record.get("qc_status") == "PASS" for record in completed)
    summary = {
        "status": status,
        "split": "val",
        "role": "reference",
        "requested_cases": len(case_ids),
        "completed_cases": len(completed),
        "failed_cases": len(case_ids) - len(completed),
        "qc_pass_cases": qc_pass,
        "qc_review_cases": len(completed) - qc_pass,
        "segmenter": "TotalSegmentator 2.11.0 total task roi_subset=aorta",
        "reference_only": True,
        "official_true_false_lumen_label": False,
        "model_input_path": False,
        "fast_3mm_model": True,
        "output_root": str(OUTPUT_ROOT),
        "current_case": current_case,
    }
    atomic_json(QUEUE_ROOT / "progress.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    args = parser.parse_args()
    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    case_ids = selected_val_ids()
    for index, case_id in enumerate(case_ids, 1):
        saved = qc_record(case_id)
        if saved and saved.get("qc_status") == "PASS":
            write_status(case_ids, "IN_PROGRESS")
            continue

        write_status(case_ids, "IN_PROGRESS", case_id)
        case_progress = QUEUE_ROOT / f"{case_id}.json"
        command = [
            sys.executable, str(BUILDER), "--split", "val", "--role", "reference",
            "--case-id", case_id, "--device", args.device, "--fast",
            "--output-root", str(OUTPUT_ROOT), "--progress-path", str(case_progress),
            "--skip-summary",
        ]
        started = time.monotonic()
        result = subprocess.run(command, cwd=PROJECT, check=False)
        record = qc_record(case_id)
        print(json.dumps({
            "case_id": case_id,
            "case_index": index,
            "case_count": len(case_ids),
            "return_code": result.returncode,
            "qc_status": record.get("qc_status") if record else None,
            "elapsed_seconds": time.monotonic() - started,
        }, ensure_ascii=False), flush=True)
        if result.returncode != 0 or not record or record.get("qc_status") != "PASS":
            write_status(case_ids, "PARTIAL", case_id)
            return result.returncode or 1
        write_status(case_ids, "IN_PROGRESS")

    summary = write_status(case_ids, "COMPLETE")
    summary.pop("current_case", None)
    atomic_json(OUTPUT_ROOT / "val_summary.json", summary)
    atomic_json(OUTPUT_ROOT / "val_progress.json", summary)
    atomic_json(QUEUE_ROOT / "progress.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["completed_cases"] == len(case_ids) and summary["qc_pass_cases"] == len(case_ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
