#!/usr/bin/env python3
"""Drop clean page-cache pages for completed NCCT-to-sCTA inference cases."""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path


STOP_REQUESTED = False


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def advise_drop(path: Path) -> int:
    if not path.is_file() or not hasattr(os, "posix_fadvise"):
        return 0
    size = path.stat().st_size
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)
    return size


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--reference-roi-mask-root", type=Path,
                        help="release cache only for QC-passed fixed reference masks and matching NCCT/CTA inputs")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    offset = 0
    released_cases = set()
    first_poll = True
    while not STOP_REQUESTED:
        if args.reference_roi_mask_root is not None:
            mask_root = args.reference_roi_mask_root.resolve()
            input_root = args.input_root.resolve()
            for qc_path in mask_root.glob("*/qc.json"):
                case_id = qc_path.parent.name
                if case_id in released_cases:
                    continue
                try:
                    qc = json.loads(qc_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                mask_path = qc_path.parent / "aorta.nii.gz"
                if (qc.get("status") != "COMPLETE" or qc.get("qc_status") != "PASS"
                        or not mask_path.is_file()):
                    continue
                source_paths = (
                    input_root / f"{case_id}_plain_0000.nii.gz",
                    args.output_root.resolve() / f"{case_id}_enhance.nii.gz",
                    mask_path,
                )
                if any(not path.resolve().is_relative_to(root)
                       for path, root in ((source_paths[0], input_root),
                                          (source_paths[1], args.output_root.resolve()),
                                          (source_paths[2], mask_root))):
                    raise ValueError("refusing page-cache release outside the explicitly configured inputs")
                released = sum(advise_drop(path) for path in source_paths)
                released_cases.add(case_id)
                print(json.dumps({"event": "reference_roi_case_page_cache_advised",
                                  "completed_cases_seen": len(released_cases),
                                  "bytes_advised": released}, ensure_ascii=False), flush=True)
            if len(released_cases) >= args.expected_count:
                print(json.dumps({"status": "COMPLETE", "released_cases": len(released_cases)},
                                 ensure_ascii=False), flush=True)
                return 0
            time.sleep(args.poll_seconds)
            continue
        try:
            with args.log.open(encoding="utf-8", errors="replace") as stream:
                stream.seek(offset)
                lines = stream.readlines()
                offset = stream.tell()
        except FileNotFoundError:
            lines = []
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            case_id = record.get("case_id")
            if record.get("status") != "COMPLETE" or not case_id or case_id in released_cases:
                continue
            ncct = Path(record["ncct_path"])
            scta = Path(record["synthetic_cta_path"])
            if not ncct.is_relative_to(args.input_root.resolve()):
                raise ValueError("refusing to advise page-cache release outside the NCCT input directory")
            if not scta.is_relative_to(args.output_root.resolve()):
                raise ValueError("refusing to advise page-cache release outside the sCTA output directory")
            if not first_poll:
                time.sleep(2.0)
            released_bytes = advise_drop(ncct) + advise_drop(scta)
            released_cases.add(case_id)
            print(json.dumps({"event": "completed_case_cache_advised",
                              "completed_cases": len(released_cases),
                              "bytes_advised": released_bytes}, ensure_ascii=False), flush=True)
            if len(released_cases) >= args.expected_count:
                return 0
        first_poll = False
        time.sleep(max(args.poll_seconds, 0.5))
    print(json.dumps({"event": "stopped", "completed_cases": len(released_cases)},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
