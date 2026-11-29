#!/usr/bin/env python3
"""Evaluate 40-case val generation outputs or the NCCT identity baseline."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np

from data import Case, load_pair, read_cases
from metrics import generation_metrics


def prediction_path(directory: Path, case_id: str) -> Path:
    candidates = [directory / f"{case_id}.nii.gz", directory / f"{case_id}_pred.nii.gz", directory / f"{case_id}_scta.nii.gz"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"no prediction NIfTI found for {case_id} in {directory}")


def evaluate_case(arguments):
    case, pred_dir, identity = arguments
    _, canonical_image, plain, target = load_pair(case)
    if identity:
        prediction = plain
    else:
        path = prediction_path(Path(pred_dir), case.case_id)
        prediction_image = nib.as_closest_canonical(nib.load(str(path)))
        if prediction_image.shape != canonical_image.shape:
            raise ValueError(f"prediction shape mismatch for {case.case_id}")
        if not np.allclose(prediction_image.affine, canonical_image.affine, atol=1e-3):
            raise ValueError(f"prediction affine mismatch for {case.case_id}")
        prediction = np.asarray(prediction_image.dataobj, dtype=np.float32)
    metrics = generation_metrics(prediction, target)
    del prediction, plain, target
    return {"id": case.case_id, "label": case.label, **metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, help="directory of case-ID-named predictions")
    parser.add_argument("--identity", action="store_true", help="evaluate NCCT directly as synthetic CTA")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if bool(args.pred_dir) == bool(args.identity):
        parser.error("provide exactly one of --pred-dir and --identity")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = read_cases(("val",))
    jobs = [(case, str(args.pred_dir) if args.pred_dir else None, args.identity) for case in cases]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(evaluate_case, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"{row['id']} MAE={row['mae_hu']:.4f} PSNR={row['psnr_db']:.4f} SSIM={row['ssim_local_3d']:.6f}", flush=True)
    rows.sort(key=lambda row: row["id"])
    numeric = ("mae_hu", "psnr_db", "ssim_local_3d")
    summary = {
        "split": "val",
        "n_cases": len(rows),
        "protocol": {
            "voxel_space": "original patient-space volume after RAS canonical orientation, no resampling",
            "intensity": "clip both volumes to [-1000, 3000] HU, fixed data_range=4000",
            "ssim": "scikit-image local 3-D SSIM, 7x7x7 voxel window, uniform weights, sample covariance",
            "roi": "not reported because no verified aortic lumen/ROI masks are supplied for all cases",
        },
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in numeric},
        "per_case_csv": str(args.out / "per_case.csv"),
    }
    with (args.out / "per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
