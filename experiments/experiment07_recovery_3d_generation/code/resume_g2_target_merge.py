"""Resume nnU-Net Translation target merging from preserved preprocessed arrays."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiment import RUNS, dev_cases, folds, sha256, write_json

EXP = Path(__file__).resolve().parents[1]
RUN = RUNS / "G2_nnunet_translation_fullres"
DATA_ID = "nnUNetPlans_3d_fullres"
INPUT_NAME = "Dataset117_ISCDME07Fullres"
TARGET_NAME = "Dataset118_ISCDME07FullresTarget"


def merge_case(case_id: str) -> tuple[str, str]:
    input_folder = RUN / "preprocessed" / INPUT_NAME / DATA_ID
    target_folder = RUN / "preprocessed" / TARGET_NAME / DATA_ID
    input_path = input_folder / f"{case_id}.npz"
    target_path = target_folder / f"{case_id}.npz"
    try:
        with np.load(input_path) as archive:
            if "seg" in archive.files:
                segmentation = archive["seg"]
                if not np.all(segmentation == 1):
                    data = archive["data"]
                    if data.ndim != 4 or segmentation.shape != data.shape:
                        raise RuntimeError(f"unexpected input array shape for {case_id}: {data.shape}")
                    return case_id, "already_merged"
    except (OSError, ValueError, zipfile.BadZipFile, KeyError):
        pass
    with np.load(input_path) as archive:
        data = archive["data"]
    with np.load(target_path) as archive:
        target = archive["data"]
    if data.shape[1:] != target.shape[1:]:
        raise ValueError(f"{case_id}: input {data.shape} and target {target.shape} differ")

    fd, temporary_name = tempfile.mkstemp(prefix=f".{case_id}.", suffix=".npz.tmp", dir=input_folder)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, data=data, seg=target.astype(np.float32, copy=False))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, input_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return case_id, "merged_uncompressed_npz"


def finalize_metadata() -> dict:
    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    if (len(train_ids), len(val_ids)) != (158, 40):
        raise RuntimeError(f"expected train158/val40, got train{len(train_ids)}/val{len(val_ids)}")

    input_pre = RUN / "preprocessed" / INPUT_NAME
    target_pre = RUN / "preprocessed" / TARGET_NAME
    target_data = target_pre / DATA_ID
    expected = {f"{case_id}.npz" for case_id in cases}
    input_data = input_pre / DATA_ID
    if {path.name for path in input_data.glob("*.npz")} != expected:
        raise RuntimeError("the G2 input array set is incomplete")
    if {path.name for path in target_data.glob("*.npz")} != expected:
        raise RuntimeError("the G2 target array set is incomplete")
    for case_id in cases:
        with np.load(input_data / f"{case_id}.npz") as archive:
            if "data" not in archive.files or "seg" not in archive.files:
                raise RuntimeError(f"merged target array is missing for {case_id}")

    gt_directory = input_pre / "gt_segmentations"
    gt_directory.mkdir(parents=True, exist_ok=True)
    for case_id in val_ids:
        target = RUN / "raw" / TARGET_NAME / "imagesTr" / f"{case_id}_0000.nii.gz"
        destination = gt_directory / f"{case_id}.nii.gz"
        if not destination.exists():
            destination.symlink_to(target)

    save_json([{"train": sorted(train), "val": sorted(held)} for _, train, held in folds(cases)],
              str(input_pre / "fixed_folds_e05.json"))
    save_json([{"train": train_ids, "val": val_ids}], str(input_pre / "splits_final.json"))
    for case_id in cases:
        for suffix in (".npz", ".pkl"):
            path = target_data / f"{case_id}{suffix}"
            if path.is_file() and not path.is_symlink():
                path.unlink()

    input_json = json.loads((input_pre / "dataset.json").read_text())
    input_fingerprint = json.loads((input_pre / "dataset_fingerprint.json").read_text())
    target_fingerprint = json.loads((target_pre / "dataset_fingerprint.json").read_text())
    plans_path = next(input_pre.glob("*Plans*.json"), None)
    if plans_path is None:
        raise FileNotFoundError("the reused nnU-Net plans file is missing")
    plans = json.loads(plans_path.read_text())
    preparation = {
        "status": "COMPLETE",
        "dataset_id": 117,
        "input_dataset": INPUT_NAME,
        "target_dataset": TARGET_NAME,
        "plans_identifier": plans["plans_name"],
        "configuration": "3d_fullres",
        "trainer": "nnUNetTrainerMRCT",
        "planner": "official nnUNetPlannerResUNet, train-only fingerprint/plans",
        "case_n": len(cases),
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "statistics_fit_n": len(input_fingerprint.get("shapes_after_crop", [])),
        "target_statistics_fit_n": len(target_fingerprint.get("shapes_after_crop", [])),
        "statistics_fit_split": "train158 only",
        "input_intensity_properties": input_fingerprint["foreground_intensity_properties_per_channel"]["0"],
        "target_intensity_properties": input_json["translation"]["target_intensity_properties"],
        "fixed_folds": [{"fold": index, "train_n": len(train), "val_n": len(held)}
                         for index, train, held in folds(cases)],
        "test_used": False,
        "source_audit_sha256": sha256(RUNS / "G0_audit/audit.json"),
        "preparation_code_sha256": sha256(Path(__file__).resolve()),
        "target_array_container": "NPZ with data and float32 seg arrays, compressed or uncompressed",
        "resumed_from_preserved_preprocessed_arrays": True,
    }
    write_json(RUN / "preparation.json", preparation)
    return preparation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case", action="append", help="Process only selected case IDs for a local check")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be at least one")
    cases = sorted(args.case or dev_cases().keys())
    if args.case:
        for case_id in cases:
            print(merge_case(case_id), flush=True)
        return
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(merge_case, case_id): case_id for case_id in cases}
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 10 == 0 or completed == len(cases):
                print(f"G2 target merge validated {completed}/{len(cases)}", flush=True)
    metadata = finalize_metadata()
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
