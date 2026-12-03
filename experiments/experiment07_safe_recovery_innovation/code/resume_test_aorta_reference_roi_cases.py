#!/usr/bin/env python3
"""Build fixed CTA-derived reference aorta masks for old Test200, one case per process."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from cohort import excluded_case_ids


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
OUTPUT_ROOT = EXP / "runs/G0_recovery/aorta_roi_reference"
QUEUE_ROOT = EXP / "runs/G0_recovery/aorta_roi_test200_case_queue"
BUILDER = Path(__file__).with_name("build_aorta_reference_roi.py")
EXCLUDED = excluded_case_ids()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def selected_test_ids() -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == "test" and row["id"] not in EXCLUDED)


def completed_case(case_id: str) -> dict | None:
    case_root = OUTPUT_ROOT / "test" / case_id
    qc_path = case_root / "qc.json"
    mask_path = case_root / "aorta.nii.gz"
    if not qc_path.is_file() or not mask_path.is_file():
        return None
    try:
        record = json.loads(qc_path.read_text(encoding="utf-8"))
        if record.get("status") == "COMPLETE" and record.get("qc_status") == "PASS":
            return record
    except (OSError, json.JSONDecodeError):
        return None
    return None


def write_progress(case_ids: list[str], status: str, current_case: str | None = None,
                  shard_index: int = 0, shard_count: int = 1) -> dict:
    records = [completed_case(case_id) for case_id in case_ids]
    completed = [record for record in records if record]
    assigned_ids = case_ids[shard_index::shard_count]
    shard_payload = {
        "status": status,
        "split": "test",
        "role": "reference",
        "requested_cases": len(assigned_ids),
        "completed_cases": sum(record is not None for record in
                                (completed_case(case_id) for case_id in assigned_ids)),
        "qc_pass_cases": sum(completed_case(case_id) is not None for case_id in assigned_ids),
        "segmenter": "TotalSegmentator 2.11.0 total task roi_subset=aorta",
        "reference_only": True,
        "official_true_false_lumen_label": False,
        "model_input_path": False,
        "fast_3mm_model": True,
        "resampling_threads": 1,
        "current_case": current_case,
        "shard_index": shard_index,
        "shard_count": shard_count,
    }
    shard_path = QUEUE_ROOT / f"progress_shard_{shard_index:03d}.json"
    lock_path = QUEUE_ROOT / "progress.lock"
    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        atomic_json(shard_path, shard_payload)

        failed = 0
        for case_id in case_ids:
            if completed_case(case_id):
                continue
            qc_path = OUTPUT_ROOT / "test" / case_id / "qc.json"
            if qc_path.is_file():
                try:
                    qc = json.loads(qc_path.read_text(encoding="utf-8"))
                    failed += int(qc.get("status") == "FAILED" or
                                  (qc.get("status") == "COMPLETE" and qc.get("qc_status") != "PASS"))
                except (OSError, json.JSONDecodeError):
                    pass

        active_cases = []
        shard_states = []
        for index in range(shard_count):
            path = QUEUE_ROOT / f"progress_shard_{index:03d}.json"
            if not path.is_file():
                continue
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            shard_states.append(saved)
            if saved.get("current_case"):
                active_cases.append(saved["current_case"])

        pending = len(case_ids) - len(completed) - failed
        all_complete = pending == 0 and failed == 0 and len(completed) == len(case_ids)
        overall = {
            "status": "COMPLETE" if all_complete else status,
            "split": "test",
            "role": "reference",
            "requested_cases": len(case_ids),
            "completed_cases": len(completed),
            "failed_cases": failed,
            "pending_cases": pending,
            "qc_pass_cases": len(completed),
            "segmenter": "TotalSegmentator 2.11.0 total task roi_subset=aorta",
            "reference_only": True,
            "official_true_false_lumen_label": False,
            "model_input_path": False,
            "fast_3mm_model": True,
            "resampling_threads": 1,
            "current_cases": active_cases,
            "shards": shard_states,
        }
        atomic_json(QUEUE_ROOT / "progress.json", overall)
        if all_complete:
            atomic_json(OUTPUT_ROOT / "test_summary.json", overall)
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    return shard_payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0,
                        help="optional bounded first batch, zero processes all remaining cases")
    args = parser.parse_args()
    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    case_ids = selected_test_ids()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard index must be in [0, shard count)")
    assigned_ids = case_ids[args.shard_index::args.shard_count]
    processed = 0
    for index, case_id in enumerate(assigned_ids, 1):
        saved = completed_case(case_id)
        if saved:
            continue
        write_progress(case_ids, "IN_PROGRESS", case_id, args.shard_index, args.shard_count)
        progress_path = QUEUE_ROOT / f"{case_id}.json"
        command = [
            sys.executable, str(BUILDER), "--split", "test", "--role", "reference",
            "--case-id", case_id, "--device", args.device, "--fast",
            "--output-root", str(OUTPUT_ROOT), "--progress-path", str(progress_path),
            "--skip-summary",
        ]
        started = time.monotonic()
        result = subprocess.run(command, cwd=PROJECT, check=False)
        record = completed_case(case_id)
        print(json.dumps({
            "case_id": case_id,
            "case_index": index,
            "case_count": len(assigned_ids),
            "return_code": result.returncode,
            "qc_status": record.get("qc_status") if record else None,
            "elapsed_seconds": time.monotonic() - started,
        }, ensure_ascii=False), flush=True)
        if result.returncode != 0 or not record:
            write_progress(case_ids, "PARTIAL", case_id, args.shard_index, args.shard_count)
            continue
        processed += 1
        if args.limit and processed >= args.limit:
            write_progress(case_ids, "PARTIAL", shard_index=args.shard_index,
                           shard_count=args.shard_count)
            return 0

    all_complete = all(completed_case(case_id) for case_id in case_ids)
    summary = write_progress(case_ids, "COMPLETE" if all_complete else "IN_PROGRESS",
                             shard_index=args.shard_index, shard_count=args.shard_count)
    summary.pop("current_case", None)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
