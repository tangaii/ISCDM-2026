#!/usr/bin/env python3
"""Drop page cache only for source NIfTIs read by the experiment cache job."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]


def main() -> int:
    if not hasattr(os, "posix_fadvise"):
        raise RuntimeError("posix_fadvise is unavailable")
    cache_root = EXP / "runs/G1_baseline/cache"
    released, missing, failures = 0, 0, []
    started = time.monotonic()
    for cache_path in cache_root.glob("*/[a-z]*/**/*.npy"):
        if cache_path.name.endswith(".tmp.npy"):
            continue
        split = cache_path.parent.parent.name
        modality = cache_path.parent.name
        case_id = cache_path.stem
        suffix = "_plain_0000.nii.gz" if modality == "plain" else "_enhance.nii.gz"
        source = ROOT / "训练验证" / split / modality / f"{case_id}{suffix}"
        if not source.is_file():
            missing += 1
            continue
        try:
            descriptor = os.open(source, os.O_RDONLY)
            try:
                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
                released += 1
            finally:
                os.close(descriptor)
        except OSError as exc:
            failures.append({"path": str(source), "error": str(exc)})
    result = {"status": "COMPLETE" if not failures else "COMPLETE_WITH_LIMITATIONS",
              "source_files_processed": released, "source_files_missing": missing,
              "failures": failures, "elapsed_seconds": time.monotonic() - started,
              "scope": "per-file NIfTI source page cache only"}
    output = EXP / "runs/G0_recovery/page_cache_release.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
