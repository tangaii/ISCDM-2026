"""Expose audited nnU-Net input and translation target arrays through its native NPY loader."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import time
from zipfile import BadZipFile, ZipFile

import numpy as np

from experiment import RUNS, dev_cases, read_json, sha256, write_json

RUN = RUNS / "G2_nnunet_translation_fullres"
PREPROCESSED = RUN / "preprocessed"
CONFIGURATION = "3d_fullres"
PLAN = "nnResUNetPlans"


def expose_file(source: Path, destination: Path) -> None:
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise FileExistsError(f"unexpected link at {destination}")
    else:
        destination.symlink_to(source)


def extract_array(archive_path: Path, destination: Path, member_name: str = "data.npy") -> dict:
    with ZipFile(archive_path) as archive:
        info = archive.getinfo(member_name)
        if not destination.exists():
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
            try:
                with archive.open(info) as source, temporary.open("xb") as output:
                    shutil.copyfileobj(source, output, length=4 * 2**20)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        if destination.stat().st_size != info.file_size:
            raise RuntimeError(f"size differs from the archived array at {destination}")
    array = np.load(destination, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 4 or array.shape[0] != 1:
        raise ValueError(f"expected a single-channel float32 3D array at {destination}")
    return {"crc32": f"{info.CRC:08x}", "bytes": info.file_size, "shape": list(array.shape)}


def prepare_case(case_id: str, inputs: Path, targets: Path, destination: Path) -> dict:
    input_archive = inputs / f"{case_id}.npz"
    target_archive = targets / f"{case_id}.npz"
    marker = destination / f"{case_id}.json"
    if marker.exists():
        return read_json(marker)
    # A separately started native merge may temporarily be rewriting an input ZIP.
    # It preserves the input data member. The unmodified target ZIP carries the target member.
    for attempt in range(24):
        try:
            source = extract_array(input_archive, destination / f"{case_id}.npy")
            break
        except (BadZipFile, EOFError, FileNotFoundError):
            if attempt == 23:
                raise
            time.sleep(5)
    target_path_out = destination / f"{case_id}_seg.npy"
    if target_archive.is_file():
        try:
            target = extract_array(target_archive, target_path_out)
        except (BadZipFile, EOFError, FileNotFoundError):
            target = extract_array(input_archive, target_path_out, "seg.npy")
    else:
        target = extract_array(input_archive, target_path_out, "seg.npy")
    if source["shape"] != target["shape"]:
        raise ValueError(f"input and CTA grids differ for {case_id}")
    expose_file(input_archive, destination / f"{case_id}.npz")
    expose_file(inputs / f"{case_id}.pkl", destination / f"{case_id}.pkl")
    record = {"input": source, "target": target}
    write_json(marker, record)
    return record


def run(dataset_id: int, workers: int) -> dict:
    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    if (len(train_ids), len(val_ids)) != (158, 40):
        raise RuntimeError("G2 requires the audited fixed train158/val40 cohort")
    input_name = f"Dataset{dataset_id:03d}_ISCDME07Fullres"
    target_name = f"Dataset{dataset_id + 1:03d}_ISCDME07FullresTarget"
    memmap_name = f"Dataset{dataset_id + 2:03d}_ISCDME07Memmap"
    original_input = PREPROCESSED / input_name
    original_target = PREPROCESSED / target_name
    output = PREPROCESSED / memmap_name
    plans = read_json(original_input / f"{PLAN}.json")
    target_plans = read_json(original_target / f"{PLAN}.json")
    fingerprint = read_json(original_input / "dataset_fingerprint.json")
    target_fingerprint = read_json(original_target / "dataset_fingerprint.json")
    if any(len(item["shapes_after_crop"]) != 158 for item in (fingerprint, target_fingerprint)):
        raise RuntimeError("G2 normalization statistics must come from train158")
    if plans["transpose_forward"] != target_plans["transpose_forward"]:
        raise RuntimeError("input and target axis ordering differs")
    configuration = plans["configurations"][CONFIGURATION]
    target_configuration = target_plans["configurations"][CONFIGURATION]
    if configuration["spacing"] != target_configuration["spacing"]:
        raise RuntimeError("input and target spatial grids use different spacing")
    data_dir = output / configuration["data_identifier"]
    inputs = original_input / configuration["data_identifier"]
    targets = original_target / target_configuration["data_identifier"]
    expected = {f"{case_id}.npz" for case_id in cases}
    if {p.name for p in inputs.glob("*.npz")} != expected or {p.name for p in targets.glob("*.npz")} != expected:
        raise RuntimeError("input or CTA preprocessed archive set is incomplete")
    data_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    records = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(prepare_case, case_id, inputs, targets, data_dir): case_id
            for case_id in sorted(cases)
        }
        for index, future in enumerate(as_completed(futures), 1):
            case_id = futures[future]
            records[case_id] = {
                **future.result(),
                "plain_sha256": cases[case_id]["plain"]["sha256"],
                "enhance_sha256": cases[case_id]["enhance"]["sha256"],
                "split": cases[case_id]["split"],
            }
            if index % 10 == 0 or index == len(cases):
                print(f"G2 paired NPY cache {index}/{len(cases)} elapsed={time.monotonic()-started:.1f}s", flush=True)

    plans["dataset_name"] = memmap_name
    dataset = read_json(original_input / "dataset.json")
    dataset["name"] = memmap_name
    write_json(output / f"{PLAN}.json", plans)
    write_json(output / "dataset.json", dataset)
    write_json(output / "dataset_fingerprint.json", fingerprint)
    write_json(output / "splits_final.json", [{"train": train_ids, "val": val_ids}])
    ground_truth = output / "gt_segmentations"
    ground_truth.mkdir(exist_ok=True)
    for case_id in val_ids:
        source = RUN / "raw" / target_name / "imagesTr" / f"{case_id}_0000.nii.gz"
        expose_file(source, ground_truth / f"{case_id}.nii.gz")
    write_json(output / "paired_case_manifest.json", records)
    metadata = {
        "status": "COMPLETE",
        "dataset_id": dataset_id + 2,
        "input_dataset": memmap_name,
        "target_dataset": target_name,
        "plans_identifier": PLAN,
        "configuration": CONFIGURATION,
        "trainer": "nnUNetTrainerMRCT",
        "case_n": len(records),
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "statistics_fit_n": 158,
        "target_statistics_fit_n": 158,
        "statistics_fit_split": "train158 only",
        "target_array_container": "official nnUNetDataset memory-mapped NPY input/seg layout",
        "paired_case_manifest_sha256": sha256(output / "paired_case_manifest.json"),
        "source_audit_sha256": sha256(RUNS / "G0_audit/audit.json"),
        "preparation_code_sha256": sha256(Path(__file__)),
        "source_plans_sha256": sha256(original_input / f"{PLAN}.json"),
        "test_used": False,
    }
    write_json(RUN / "preparation_memmap.json", metadata)
    print(metadata, flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=117)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.dataset_id, args.workers)
