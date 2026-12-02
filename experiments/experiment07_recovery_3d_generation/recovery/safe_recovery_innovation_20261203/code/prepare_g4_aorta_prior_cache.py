#!/usr/bin/env python3
"""Resample NCCT-derived aorta priors to the existing 2 mm training grid."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_dilation, gaussian_filter

from cohort import excluded_case_ids


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
MASK_ROOT = EXP / "runs/G4_aorta_refinement/ncct_prior_masks"
GRID_CACHE = EXP / "runs/G2_madunet/cache"
OUTPUT = EXP / "runs/G4_aorta_refinement/aorta_prior_cache"
STOP_REQUESTED = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def request_safe_stop(_signal_number, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def selected_ids(split: str) -> list[str]:
    excluded = excluded_case_ids()
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in excluded)


def prepare_case(split: str, identifier: str) -> dict:
    mask_path = MASK_ROOT / split / identifier / "aorta.nii.gz"
    qc_path = MASK_ROOT / split / identifier / "qc.json"
    grid_path = GRID_CACHE / split / f"{identifier}.json"
    output_path = OUTPUT / split / f"{identifier}.npy"
    metadata_path = OUTPUT / split / f"{identifier}.json"
    if not all(path.is_file() for path in (mask_path, qc_path, grid_path)):
        raise FileNotFoundError(f"missing NCCT prior or shared-grid metadata for {split}/{identifier}")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if qc.get("status") != "COMPLETE" or qc.get("qc_status") != "PASS" or qc.get("model_input") is not True:
        raise ValueError(f"NCCT prior failed QC for {split}/{identifier}")
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    if grid.get("status") != "COMPLETE":
        raise ValueError(f"shared 2 mm grid metadata is incomplete for {split}/{identifier}")
    signature = {
        "mask_sha256": sha256(mask_path),
        "grid_metadata_sha256": sha256(grid_path),
        "preprocessing_code_sha256": sha256(Path(__file__)),
        "prior_source": "TotalSegmentator aorta mask derived from NCCT",
        "grid": "matching G1/G4 common RAS 2 mm lattice",
        "soft_context": "4-voxel dilation and 1-voxel Gaussian edge",
    }
    if output_path.is_file() and metadata_path.is_file():
        try:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved.get("signature") == signature and saved.get("cache_sha256") == sha256(output_path):
                return {"status": "SKIPPED_VALID", "case_id": identifier}
        except (OSError, json.JSONDecodeError):
            pass

    reference = nib.as_closest_canonical(nib.load(str(mask_path), mmap=True))
    target_shape = tuple(int(value) for value in grid["output_shape_dhw"])[::-1]
    target_affine = np.asarray(grid["source_affine_ras"], dtype=np.float64)
    target_affine = np.asarray(grid["resampled_affine_ras"], dtype=np.float64)
    hard = resample_from_to(reference, (target_shape, target_affine), order=0)
    hard_array = np.asarray(hard.dataobj, dtype=np.uint8) > 0
    expected_shape = tuple(int(value) for value in grid["output_shape_dhw"])[::-1]
    if hard_array.shape != expected_shape:
        raise ValueError(f"NCCT prior shape does not match shared grid for {split}/{identifier}")
    padded = binary_dilation(hard_array, iterations=4, border_value=0)
    soft = gaussian_filter(padded.astype(np.float32), sigma=1.0)
    np.clip(soft, 0.0, 1.0, out=soft)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_array = np.ascontiguousarray(soft.transpose(2, 1, 0))
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.npy")
    np.save(temporary, output_array, allow_pickle=False)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, output_path)
    metadata = {
        "status": "COMPLETE", "split": split, "case_id": identifier,
        "reference_only": False, "model_input": True,
        "mask_voxels_2mm": int(hard_array.sum()),
        "soft_prior_voxels": int(np.count_nonzero(soft > 0)),
        "output_shape_dhw": list(output_array.shape),
        "cache_sha256": sha256(output_path), "signature": signature,
    }
    atomic_json(metadata_path, metadata)
    del reference, hard, hard_array, padded, soft, output_array
    return {"status": "COMPLETE", "case_id": identifier,
            "cache_sha256": metadata["cache_sha256"]}


def main() -> int:
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--progress-path", type=Path)
    args = parser.parse_args()
    OUTPUT = args.output_dir
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    identifiers = selected_ids(args.split)
    progress_path = args.progress_path or (
        EXP / "runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/progress.json")
    atomic_json(progress_path, {
        "status": "PREPROCESSING",
        "split": args.split,
        "epoch_or_step": f"prior_cache=0/{len(identifiers)}",
        "completed_cases": 0,
        "expected_cases": len(identifiers),
    })
    rows = []
    for index, identifier in enumerate(identifiers, start=1):
        result = prepare_case(args.split, identifier)
        rows.append(result)
        atomic_json(progress_path, {
            "status": "PREPROCESSING",
            "split": args.split,
            "epoch_or_step": f"prior_cache={index}/{len(identifiers)}",
            "completed_cases": index,
            "expected_cases": len(identifiers),
        })
        if index % 10 == 0 or index == len(identifiers):
            print(json.dumps({"split": args.split, "progress": f"{index}/{len(identifiers)}",
                              "case_id": identifier, "case_status": result["status"]},
                             ensure_ascii=False), flush=True)
        if STOP_REQUESTED:
            break
    complete = len(rows) == len(identifiers) and all(row["status"] in {"COMPLETE", "SKIPPED_VALID"}
                                                       for row in rows)
    manifest = {
        "status": "COMPLETE" if complete else "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else "PARTIAL",
        "split": args.split, "prior_source": "NCCT-derived TotalSegmentator aorta proxy",
        "reference_only": False, "official_true_false_lumen_label": False,
        "requested_cases": len(identifiers), "completed_cases": len(rows),
        "cases": [{"case_id": identifier, "cache_sha256": sha256(OUTPUT / args.split / f"{identifier}.npy")}
                  for identifier in identifiers if (OUTPUT / args.split / f"{identifier}.npy").is_file()],
        "preprocessing_code_sha256": sha256(Path(__file__)),
    }
    atomic_json(OUTPUT / args.split / "complete.json", manifest)
    atomic_json(progress_path, {
        "status": manifest["status"],
        "split": args.split,
        "epoch_or_step": f"prior_cache={len(rows)}/{len(identifiers)}",
        "completed_cases": len(rows),
        "expected_cases": len(identifiers),
    })
    return 0 if complete else 75 if STOP_REQUESTED else 1


if __name__ == "__main__":
    raise SystemExit(main())
