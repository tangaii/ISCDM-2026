#!/usr/bin/env python3
"""Audit disk-backed 3D-mADUNet caches one case at a time.

The audit checks cache metadata, source fingerprints already recorded during
preprocessing, array shape/dtype, finite values, and normalized range. It does
not load the whole dataset into one Python object and never reads labels.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[1]
CACHE = EXP / "runs/G2_madunet/cache"
EXPECTED = {"train": 158, "val": 40}


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def audit_split(split: str) -> dict:
    root = CACHE / split
    records = []
    errors = []
    code_hashes = set()
    for metadata_path in sorted(root.glob("*.json")):
        if metadata_path.name in {"complete.json", "partial.json"}:
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            case_id = metadata_path.stem
            array_path = root / f"{case_id}.npy"
            signature = metadata["signature"]
            code_hashes.add(signature.get("preprocess_code_sha256"))
            if metadata.get("status") != "COMPLETE":
                errors.append(f"{case_id}: status={metadata.get('status')}")
                continue
            if not array_path.is_file():
                errors.append(f"{case_id}: missing array")
                continue
            expected_shape = tuple(int(value) for value in metadata["output_shape_dhw"])
            array = np.load(array_path, mmap_mode="r", allow_pickle=False)
            if array.dtype != np.float32:
                errors.append(f"{case_id}: dtype={array.dtype}")
            if tuple(array.shape) != (2, *expected_shape):
                errors.append(f"{case_id}: shape={array.shape}, expected={(2, *expected_shape)}")
            finite = bool(np.isfinite(array).all())
            if not finite:
                errors.append(f"{case_id}: non-finite values")
            minimum = float(np.min(array))
            maximum = float(np.max(array))
            if minimum < -1e-5 or maximum > 1.00001:
                errors.append(f"{case_id}: range={minimum},{maximum}")
            if metadata.get("cache_bytes") != array_path.stat().st_size:
                errors.append(f"{case_id}: byte-size mismatch")
            records.append({"case_id": case_id, "shape": list(array.shape),
                            "cache_bytes": int(array_path.stat().st_size),
                            "min": minimum, "max": maximum, "finite": finite,
                            "preprocess_code_sha256": signature.get("preprocess_code_sha256")})
            del array
        except Exception as error:
            errors.append(f"{metadata_path.name}: {type(error).__name__}: {error}")
    complete = len(records) == EXPECTED[split] and not errors
    result = {"status": "COMPLETE" if complete else "PARTIAL", "split": split,
              "expected_cases": EXPECTED[split], "audited_cases": len(records),
              "preprocess_code_sha256_values": sorted(code_hashes),
              "cache_bytes": sum(item["cache_bytes"] for item in records),
              "max_cache_bytes": max((item["cache_bytes"] for item in records), default=0),
              "all_finite": all(item["finite"] for item in records),
              "errors": errors, "case_records": records}
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    parser.add_argument("--output", type=Path,
                        default=EXP / "runs/G2_madunet/cache_audit.json")
    args = parser.parse_args()
    splits = ("train", "val") if args.split == "both" else (args.split,)
    result = {"status": "COMPLETE", "splits": {split: audit_split(split) for split in splits}}
    if any(value["status"] != "COMPLETE" for value in result["splits"].values()):
        result["status"] = "PARTIAL"
    atomic_json(args.output, result)
    print(json.dumps({"status": result["status"],
                      "splits": {key: {field: value[field] for field in
                                        ("status", "audited_cases", "expected_cases", "errors")}
                                   for key, value in result["splits"].items()}},
                     ensure_ascii=False), flush=True)
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
