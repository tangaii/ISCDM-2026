#!/usr/bin/env python3
"""Verify pigz output preserves one NCCT-space NIfTI voxel-for-voxel."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from infer_ncct_only import save_scta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    candidates = []
    for reference_path in args.reference_root.glob("*_scta.nii.gz"):
        case_id = reference_path.name.removesuffix("_scta.nii.gz")
        case_id = case_id.removesuffix("_plain_0000")
        ncct_path = args.input_root / f"{case_id}_plain_0000.nii.gz"
        if ncct_path.is_file():
            candidates.append((reference_path.stat().st_size, ncct_path, reference_path))
    if not candidates:
        raise FileNotFoundError("no matching NCCT and synthetic CTA pair is available")
    _, ncct_path, reference_path = min(candidates)

    original = nib.load(str(ncct_path), mmap=True)
    reference = nib.as_closest_canonical(nib.load(str(reference_path), mmap=True))
    prediction = np.asarray(reference.dataobj, dtype=np.float32)
    if prediction.shape != nib.as_closest_canonical(original).shape:
        raise ValueError("reference sCTA and NCCT shapes differ")
    save_scta(original, prediction, args.output)

    saved = nib.load(str(args.output), mmap=True)
    if tuple(saved.shape) != tuple(original.shape):
        raise ValueError("saved NIfTI shape differs from NCCT")
    if not np.allclose(saved.affine, original.affine, rtol=0.0, atol=1e-5):
        raise ValueError("saved NIfTI affine differs from NCCT")
    saved_data = np.asarray(nib.as_closest_canonical(saved).dataobj, dtype=np.float32)
    if not np.array_equal(prediction, saved_data):
        raise ValueError("pigz round-trip changed synthetic CTA voxel values")

    summary = {
        "status": "COMPLETE",
        "voxel_values_exact": True,
        "shape_preserved": True,
        "affine_preserved": True,
        "shape": list(saved.shape),
        "data_type": str(saved.get_data_dtype()),
        "minimum_hu": float(np.min(saved_data)),
        "maximum_hu": float(np.max(saved_data)),
        "saved_bytes": args.output.stat().st_size,
        "elapsed_seconds": time.monotonic() - started,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
