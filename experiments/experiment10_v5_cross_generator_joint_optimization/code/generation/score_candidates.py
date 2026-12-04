"""Evaluate native V5/G3-A candidates and prescribed finite HU-domain blends."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/generation"))
from evaluate_native import aggregate, manifest, reference, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--g3a-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v5_dir = ROOT / "runs/G1_generation" / ("output_dev" if args.split == "val" else "output_test")
    destination = args.output
    destination.mkdir(parents=True, exist_ok=True)
    rows = manifest(args.split)
    candidates = ["G1-A_G3-A", "G1-C_V5", "G1-D_V5_90_G3A_10", "G1-E_V5_75_G3A_25"]
    records = []
    for index, row in enumerate(rows, 1):
        case = row["id"]
        v5_path = v5_dir / f"{case}_enhance.nii.gz"
        g3a_path = args.g3a_dir / f"{case}_enhance.nii.gz"
        if not v5_path.is_file() or not g3a_path.is_file():
            raise FileNotFoundError((v5_path, g3a_path))
        v5 = nib.as_closest_canonical(nib.load(str(v5_path), mmap=True))
        g3a = nib.as_closest_canonical(nib.load(str(g3a_path), mmap=True))
        if v5.shape != g3a.shape or not np.allclose(v5.affine, g3a.affine, atol=1e-5, rtol=0):
            raise ValueError(f"native geometry mismatch {case}")
        v5_arr = np.asarray(v5.dataobj, dtype=np.float32)
        g3a_arr = np.asarray(g3a.dataobj, dtype=np.float32)
        if not np.isfinite(v5_arr).all() or not np.isfinite(g3a_arr).all():
            raise ValueError(f"nonfinite native candidate {case}")
        context = reference(row, nib.as_closest_canonical(nib.load(row["source_ncct"], mmap=True)),
                            full=True, expand=True)
        images = {
            "G1-A_G3-A": g3a_arr,
            "G1-C_V5": v5_arr,
            "G1-D_V5_90_G3A_10": np.rint(0.90 * v5_arr + 0.10 * g3a_arr).astype(np.float32),
            "G1-E_V5_75_G3A_25": np.rint(0.75 * v5_arr + 0.25 * g3a_arr).astype(np.float32),
        }
        metrics = {}
        for name, array in images.items():
            image = nib.Nifti1Image(array, v5.affine, v5.header.copy())
            metrics[name] = score(image, context)
        records.append({"case_id": case, "metrics": metrics})
        if index % 5 == 0 or index == len(rows):
            print(json.dumps({"split": args.split, "completed": index, "expected": len(rows)}), flush=True)
    case_path = destination / "case_metrics.json"
    case_path.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    summary = {"status": "COMPLETE", "split": args.split, "n": len(records), "candidates": {}}
    for name in candidates:
        values = [record["metrics"][name] for record in records]
        keys = [key for key in values[0] if not key.endswith(("count", "centres"))]
        summary["candidates"][name] = {key: float(np.mean([row[key] for row in values])) for key in keys}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
