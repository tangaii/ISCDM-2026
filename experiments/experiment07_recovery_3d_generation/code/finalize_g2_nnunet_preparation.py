"""Build the complete G2 raw/preprocessed tree from train-only nnU-Net plans."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys

import nibabel as nib
import numpy as np

from experiment import ROOT, RUNS, dev_cases, folds, sha256, write_json

EXP = Path(__file__).resolve().parents[1]
SOURCE_RUN = RUNS / "G2_nnunet_translation_strict"
RUN = RUNS / "G2_nnunet_translation_fullres"
VENDOR = EXP / "vendor/nnUNet_translation"


def gzip_is_complete(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as stream:
            while stream.read(4 * 1024 * 1024):
                pass
        return True
    except (EOFError, OSError):
        return False


def write_dummy_label(source: Path, output: Path) -> None:
    image = nib.load(str(source))
    mask = np.ones(image.shape, dtype=np.uint8)
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask, image.affine, header), str(output))


def case_source_paths(row: dict) -> tuple[Path, Path]:
    return ROOT / row["plain"]["path"], ROOT / row["enhance"]["path"]


def run(args: argparse.Namespace) -> dict:
    os.environ["nnUNet_raw"] = str(RUN / "raw")
    os.environ["nnUNet_preprocessed"] = str(RUN / "preprocessed")
    os.environ["nnUNet_results"] = str(RUN / "results")
    sys.path.insert(0, str(VENDOR))

    from batchgenerators.utilities.file_and_folder_operations import save_json
    from nnunetv2.translation.prepare import _store_target_as_seg
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    if (len(train_ids), len(val_ids)) != (158, 40):
        raise RuntimeError(f"expected train158/val40, received train{len(train_ids)}/val{len(val_ids)}")

    dataset_id = args.dataset_id
    input_name = f"Dataset{dataset_id:03d}_ISCDME07Fullres"
    target_name = f"Dataset{dataset_id + 1:03d}_ISCDME07FullresTarget"
    input_raw = RUN / "raw" / input_name
    target_raw = RUN / "raw" / target_name
    input_pre = RUN / "preprocessed" / input_name
    target_pre = RUN / "preprocessed" / target_name
    if RUN.exists():
        raise FileExistsError("G2 fullres run path already exists; preserved it and stopped")
    for root in (RUN / "raw", RUN / "preprocessed", RUN / "results"):
        root.mkdir(parents=True, exist_ok=True)
    for dataset in (input_raw, target_raw):
        for child in ("imagesTr", "labelsTr"):
            (dataset / child).mkdir(parents=True, exist_ok=False)
    label_store = RUN / "label_store"
    label_store.mkdir(parents=True, exist_ok=False)

    source_input = SOURCE_RUN / "preprocessed/Dataset107_ISCDME07Strict"
    source_target = SOURCE_RUN / "preprocessed/Dataset108_ISCDME07StrictTarget"
    fingerprint_input = json.loads((source_input / "dataset_fingerprint.json").read_text())
    fingerprint_target = json.loads((source_target / "dataset_fingerprint.json").read_text())
    plans_input = json.loads((source_input / "nnResUNetPlans.json").read_text())
    plans_target = json.loads((source_target / "nnResUNetPlans.json").read_text())
    train_fingerprint_n = len(fingerprint_input.get("shapes_after_crop", []))
    target_fingerprint_n = len(fingerprint_target.get("shapes_after_crop", []))
    if train_fingerprint_n != len(train_ids) or target_fingerprint_n != len(train_ids):
        raise RuntimeError("reused nnU-Net fingerprints are not restricted to all 158 train cases")
    plans_input["dataset_name"] = input_name
    plans_target["dataset_name"] = target_name
    plans_identifier = plans_input["plans_name"]

    for case_id, row in sorted(cases.items()):
        plain, enhance = case_source_paths(row)
        if sha256(plain) != row["plain"]["sha256"] or sha256(enhance) != row["enhance"]["sha256"]:
            raise ValueError(f"source audit mismatch for {case_id}")
        (input_raw / "imagesTr" / f"{case_id}_0000.nii.gz").symlink_to(plain)
        (target_raw / "imagesTr" / f"{case_id}_0000.nii.gz").symlink_to(enhance)

        old_label = SOURCE_RUN / "raw/Dataset107_ISCDME07Strict/labelsTr" / f"{case_id}.nii.gz"
        label_source = old_label if old_label.is_file() and gzip_is_complete(old_label) else None
        if label_source is None:
            label_source = label_store / f"{case_id}.nii.gz"
            write_dummy_label(plain, label_source)
        (input_raw / "labelsTr" / f"{case_id}.nii.gz").symlink_to(label_source)
        (target_raw / "labelsTr" / f"{case_id}.nii.gz").symlink_to(label_source)

    labels = {"background": 0, "image": 1}
    input_stats = fingerprint_input["foreground_intensity_properties_per_channel"]["0"]
    target_stats = fingerprint_target["foreground_intensity_properties_per_channel"]["0"]
    input_json = {
        "name": input_name,
        "description": "E07 NCCT to CTA pairs, train-only fingerprint and plans",
        "reference": "E07 recovery", "licence": "internal", "release": "1.0",
        "tensorImageSize": "4D", "channel_names": {"0": "zscore"}, "labels": labels,
        "numTraining": len(cases), "file_ending": ".nii.gz",
        "translation": {
            "target_dataset": target_name,
            "target_normalization": "CTNormalization_clip",
            "target_intensity_properties": target_stats,
            "statistics_fit_split": "train158 only",
        },
    }
    target_json = {
        "name": target_name,
        "description": "E07 paired CTA targets, train-only fingerprint and plans",
        "reference": "E07 recovery", "licence": "internal", "release": "1.0",
        "tensorImageSize": "4D", "channel_names": {"0": "CT_clip"}, "labels": labels,
        "numTraining": len(cases), "file_ending": ".nii.gz",
    }
    save_json(input_json, str(input_raw / "dataset.json"))
    save_json(target_json, str(target_raw / "dataset.json"))
    input_pre.mkdir(parents=True, exist_ok=False)
    target_pre.mkdir(parents=True, exist_ok=False)
    save_json(input_json, str(input_pre / "dataset.json"))
    save_json(target_json, str(target_pre / "dataset.json"))
    save_json(fingerprint_input, str(input_pre / "dataset_fingerprint.json"))
    save_json(fingerprint_target, str(target_pre / "dataset_fingerprint.json"))
    save_json(plans_input, str(input_pre / f"{plans_identifier}.json"))
    save_json(plans_target, str(target_pre / f"{plans_identifier}.json"))

    input_manager = PlansManager(plans_input)
    target_manager = PlansManager(plans_target)
    input_configuration = input_manager.get_configuration("3d_fullres")
    target_configuration = target_manager.get_configuration("3d_fullres")
    input_data = input_pre / input_configuration.data_identifier
    target_data = target_pre / target_configuration.data_identifier
    if input_data.exists() or target_data.exists():
        raise FileExistsError("G2 3d_fullres output directory already exists; preserved it and stopped")
    input_preprocessor = input_configuration.preprocessor_class(verbose=False)
    target_preprocessor = target_configuration.preprocessor_class(verbose=False)
    input_preprocessor.run(dataset_id, "3d_fullres", plans_identifier, num_processes=args.processes)
    input_npz = input_pre / input_configuration.data_identifier
    expected_names = {f"{case_id}.npz" for case_id in cases}
    actual_names = {path.name for path in input_npz.glob("*.npz")}
    if actual_names != expected_names:
        raise RuntimeError("G2 input preprocessing output is incomplete")
    target_preprocessor.run(dataset_id + 1, "3d_fullres", plans_identifier, num_processes=args.processes)
    for case_id in sorted(cases):
        _store_target_as_seg(case_id, str(input_npz), str(target_pre / target_configuration.data_identifier))
    target_data.mkdir(exist_ok=True)
    target_names = {f"{case_id}.npz" for case_id in cases}
    if {path.name for path in input_data.glob("*.npz")} != target_names:
        raise RuntimeError("G2 merged input-target preprocessing output is incomplete")
    for case_id in sorted(cases):
        for suffix in (".npz", ".pkl"):
            temporary = target_data / f"{case_id}{suffix}"
            if temporary.is_file() and not temporary.is_symlink():
                temporary.unlink()
    gt_directory = input_pre / "gt_segmentations"
    gt_directory.mkdir(parents=True, exist_ok=True)
    for case_id in val_ids:
        destination = gt_directory / f"{case_id}.nii.gz"
        destination.symlink_to(target_raw / "imagesTr" / f"{case_id}_0000.nii.gz")

    fixed_folds = folds(cases)
    save_json([{"train": sorted(tr), "val": sorted(held)} for _, tr, held in fixed_folds],
              str(input_pre / "fixed_folds_e05.json"))
    save_json([{"train": train_ids, "val": val_ids}], str(input_pre / "splits_final.json"))
    metadata = {
        "status": "COMPLETE",
        "dataset_id": dataset_id,
        "input_dataset": input_name,
        "target_dataset": target_name,
        "plans_identifier": plans_identifier,
        "configuration": "3d_fullres",
        "trainer": "nnUNetTrainerMRCT",
        "planner": "official nnUNetPlannerResUNet, train-only fingerprint/plans",
        "case_n": len(cases),
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "statistics_fit_n": train_fingerprint_n,
        "target_statistics_fit_n": target_fingerprint_n,
        "statistics_fit_split": "train158 only",
        "input_intensity_properties": input_stats,
        "target_intensity_properties": target_stats,
        "fixed_folds": [{"fold": f, "train_n": len(tr), "val_n": len(held)}
                         for f, tr, held in fixed_folds],
        "test_used": False,
        "source_audit_sha256": sha256(RUNS / "G0_audit/audit.json"),
        "preparation_code_sha256": sha256(Path(__file__).resolve()),
        "reused_train_only_fingerprint_source": str(SOURCE_RUN),
    }
    write_json(RUN / "preparation.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=117)
    parser.add_argument("--processes", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
