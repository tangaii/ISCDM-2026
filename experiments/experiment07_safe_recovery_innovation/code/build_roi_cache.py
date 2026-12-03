#!/usr/bin/env python3
"""Project fixed evaluation aorta masks onto the 2 mm mADUNet cache grid."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from cohort import excluded_case_ids

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
EXCLUDED = excluded_case_ids()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_ids(split: str) -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in EXCLUDED)


def build_one(split: str, case_id: str, mask_root: Path, output_root: Path,
              model_cache_root: Path) -> dict:
    mask_path = mask_root / split / case_id / "aorta.nii.gz"
    cache_path = model_cache_root / split / f"{case_id}.npy"
    output = output_root / split / f"{case_id}.npy"
    metadata_path = output.with_suffix(".json")
    if not mask_path.is_file() or not cache_path.is_file():
        raise FileNotFoundError(f"missing mask or model-grid cache for {split}/{case_id}")
    mask_hash = sha256(mask_path)
    cache_hash = sha256(cache_path)
    if output.is_file() and metadata_path.is_file():
        try:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            cached = np.load(output, mmap_mode="r", allow_pickle=False)
            cache_meta = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
            expected_shape = tuple(int(v) for v in cache_meta["output_shape_dhw"])
            output_hash_matches = ("cache_output_sha256" not in saved or
                                   saved["cache_output_sha256"] == sha256(output))
            if (saved.get("mask_sha256") == mask_hash and
                    saved.get("model_cache_sha256", saved.get("mADUNet_cache_sha256")) == cache_hash and
                    saved.get("output_shape_dhw") == list(expected_shape) and
                    cached.shape == expected_shape and cached.any() and output_hash_matches):
                return {**saved, "status": "SKIPPED_VALID"}
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    cache_meta = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
    output_shape_dhw = tuple(int(v) for v in cache_meta["output_shape_dhw"])
    source = nib.as_closest_canonical(nib.load(str(mask_path), mmap=True))
    mask_xyz = np.asarray(source.dataobj, dtype=np.uint8) > 0
    output_shape_xyz = output_shape_dhw[::-1]
    output_affine = np.asarray(cache_meta["resampled_affine_ras"], dtype=np.float64)
    mask_image = nib.Nifti1Image(mask_xyz.astype(np.uint8), source.affine)
    projected_image = resample_from_to(mask_image, (output_shape_xyz, output_affine), order=0)
    projected_xyz = np.asarray(projected_image.dataobj, dtype=np.uint8) > 0
    projected_dhw = np.ascontiguousarray(projected_xyz.transpose(2, 1, 0))
    if not projected_dhw.any():
        raise ValueError("projected ROI is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.npy")
    mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.bool_, shape=projected_dhw.shape)
    mapped[:] = projected_dhw
    mapped.flush()
    del mapped
    os.replace(temporary, output)
    record = {
        "status": "COMPLETE",
        "split": split,
        "case_id": case_id,
        "mask_source": str(mask_path.relative_to(EXP)),
        "mask_sha256": sha256(mask_path),
        "model_cache": str(cache_path.relative_to(EXP)) if cache_path.is_relative_to(EXP) else str(cache_path),
        "model_cache_sha256": cache_hash,
        "model_cache_signature": cache_meta.get("signature", {}),
        "output_path": str(output.relative_to(EXP)),
        "output_shape_dhw": list(output_shape_dhw),
        "output_affine_ras": output_affine.tolist(),
        "voxel_count": int(projected_dhw.sum()),
        "cache_signature": cache_meta.get("signature", {}).get("preprocess_version"),
        "cache_output_sha256": sha256(output),
        "reference_only": True,
        "model_input_path": False,
    }
    atomic_json(metadata_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--mask-root", type=Path,
                        default=EXP / "runs/G0_recovery/aorta_roi_reference")
    parser.add_argument("--output-root", type=Path,
                        default=EXP / "runs/G0_recovery/aorta_roi_cache")
    parser.add_argument("--model-cache-root", type=Path,
                        default=EXP / "runs/G2_madunet/cache",
                        help="NCCT-derived cache defining the target model grid")
    args = parser.parse_args()
    case_ids = [args.case_id] if args.case_id else selected_ids(args.split)
    records = []
    for case_id in case_ids:
        records.append(build_one(args.split, case_id, args.mask_root, args.output_root,
                                 args.model_cache_root))
        print(json.dumps({"case_id": case_id, "status": records[-1]["status"],
                          "voxel_count": records[-1]["voxel_count"]}, ensure_ascii=False), flush=True)
    summary = {"status": "COMPLETE", "split": args.split, "cases": len(records),
               "reference_only": True, "model_input_path": False,
               "mask_root": str(args.mask_root), "output_root": str(args.output_root),
               "cache_cases": [row["case_id"] for row in records]}
    atomic_json(args.output_root / f"{args.split}_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
