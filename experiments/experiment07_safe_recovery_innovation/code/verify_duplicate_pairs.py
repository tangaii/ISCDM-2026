#!/usr/bin/env python3
"""Verify the two historically excluded train pairs by streaming SHA256."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PAIRS = ("CT202202080242", "CT202208040959")
SUFFIXES = {"plain": "_plain_0000.nii.gz", "enhance": "_enhance.nii.gz"}


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY)
    try:
        while chunk := os.read(descriptor, 4 * 1024 * 1024):
            digest.update(chunk)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)
    return digest.hexdigest()


def main() -> int:
    result = {"status": "COMPLETE", "pairs": {}}
    for case_id in PAIRS:
        hashes = {}
        for modality, suffix in SUFFIXES.items():
            path = ROOT / "训练验证" / "train" / modality / f"{case_id}{suffix}"
            hashes[modality] = {"sha256": digest_file(path), "size_bytes": path.stat().st_size,
                                "relative_path": str(path.relative_to(ROOT))}
        result["pairs"][case_id] = hashes
    first, second = PAIRS
    duplicate_plain = result["pairs"][first]["plain"]["sha256"] == result["pairs"][second]["plain"]["sha256"]
    duplicate_enhance = result["pairs"][first]["enhance"]["sha256"] == result["pairs"][second]["enhance"]["sha256"]
    result["cross_patient_duplicate"] = {"plain_files_identical": duplicate_plain,
                                          "enhance_files_identical": duplicate_enhance}
    result["excluded_ids_confirmed"] = list(PAIRS) if duplicate_plain and duplicate_enhance else []
    output = ROOT / "experiments/experiment07_safe_recovery_innovation/runs/G0_recovery/duplicate_pair_hashes.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if len(result["excluded_ids_confirmed"]) == 2 else 2


if __name__ == "__main__":
    raise SystemExit(main())
