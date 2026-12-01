"""Prepare nnU-Net Translation with train-only fingerprints and plans."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

from experiment import ROOT, RUNS, dev_cases, folds, sha256, write_json

EXP = Path(__file__).resolve().parents[1]
VENDOR = EXP / "vendor/nnUNet_translation"
RUN = RUNS / "G2_nnunet_translation_strict"


def dataset_record(name: str, channel: str, count: int) -> dict:
    return {"name": name, "description": "E07 NCCT to CTA pairs, train-only fingerprints",
            "reference": "E07 recovery", "licence": "internal", "release": "1.0",
            "tensorImageSize": "4D", "channel_names": {"0": channel},
            "labels": {"background": 0, "image": 1}, "numTraining": count,
            "file_ending": ".nii.gz"}


def write_dummy_label(source: Path, output: Path) -> None:
    image = nib.load(str(source))
    mask = np.ones(image.shape, dtype=np.uint8)
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask, image.affine, header), str(output))


def add_case(case_id: str, row: dict, input_raw: Path, target_raw: Path) -> None:
    plain = ROOT / row["plain"]["path"]
    enhance = ROOT / row["enhance"]["path"]
    if sha256(plain) != row["plain"]["sha256"] or sha256(enhance) != row["enhance"]["sha256"]:
        raise ValueError(f"source audit mismatch for {case_id}")
    source_link = input_raw / "imagesTr" / f"{case_id}_0000.nii.gz"
    target_link = target_raw / "imagesTr" / f"{case_id}_0000.nii.gz"
    source_link.symlink_to(plain)
    target_link.symlink_to(enhance)
    dummy = input_raw / "labelsTr" / f"{case_id}.nii.gz"
    write_dummy_label(plain, dummy)
    (target_raw / "labelsTr" / f"{case_id}.nii.gz").symlink_to(dummy)


def run(args: argparse.Namespace) -> dict:
    os.environ["nnUNet_raw"] = str(RUN / "raw")
    os.environ["nnUNet_preprocessed"] = str(RUN / "preprocessed")
    os.environ["nnUNet_results"] = str(RUN / "results")
    sys.path.insert(0, str(VENDOR))

    import nnunetv2
    from batchgenerators.utilities.file_and_folder_operations import load_json, save_json
    from nnunetv2.experiment_planning.plan_and_preprocess_api import (
        extract_fingerprints, plan_experiment_dataset,
    )
    from nnunetv2.preprocessing.normalization.map_channel_name_to_normalization import (
        channel_name_to_normalization_mapping,
    )
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.translation.prepare import make_target_plans, _store_target_as_seg

    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    if (len(train_ids), len(val_ids)) != (158, 40):
        raise RuntimeError(f"expected train158/val40, received train{len(train_ids)}/val{len(val_ids)}")

    dataset_id = args.dataset_id
    input_name = f"Dataset{dataset_id:03d}_ISCDME07Strict"
    target_name = f"Dataset{dataset_id + 1:03d}_ISCDME07StrictTarget"
    raw_root = RUN / "raw"
    preprocessed_root = RUN / "preprocessed"
    result_root = RUN / "results"
    input_raw, target_raw = raw_root / input_name, raw_root / target_name
    input_pre, target_pre = preprocessed_root / input_name, preprocessed_root / target_name
    paths = [input_raw, target_raw, input_pre, target_pre,
             result_root / input_name, result_root / target_name]
    if any(path.exists() for path in paths):
        raise FileExistsError("strict G2 directories already exist; preserved them and stopped")
    for path in (raw_root, preprocessed_root, result_root):
        path.mkdir(parents=True, exist_ok=True)
    for dataset in (input_raw, target_raw):
        for child in ("imagesTr", "labelsTr"):
            (dataset / child).mkdir(parents=True, exist_ok=False)

    # The fingerprint extractor and planner see only the 158 training cases.
    for case_id in train_ids:
        add_case(case_id, cases[case_id], input_raw, target_raw)
    labels = {"background": 0, "image": 1}
    save_json(dataset_record(input_name, "zscore", len(train_ids)), str(input_raw / "dataset.json"))
    save_json(dataset_record(target_name, "CT_clip", len(train_ids)), str(target_raw / "dataset.json"))
    plans_module = Path(nnunetv2.__path__[0]) / "experiment_planning"
    planner_class = recursive_find_python_class(
        str(plans_module), "nnUNetPlannerResUNet", current_module="nnunetv2.experiment_planning")
    extract_fingerprints([dataset_id, dataset_id + 1], num_processes=args.processes,
                         check_dataset_integrity=True, clean=True, verbose=False)
    input_plans, plans_identifier = plan_experiment_dataset(dataset_id, planner_class)
    target_fingerprint = load_json(str(target_pre / "dataset_fingerprint.json"))
    target_plans = make_target_plans(input_plans, target_name, target_fingerprint,
                                     load_json(str(target_raw / "dataset.json")))
    target_pre.mkdir(parents=True, exist_ok=True)
    save_json(target_plans, str(target_pre / f"{plans_identifier}.json"))

    # Add val40 only after train-only statistics and plans are fixed.
    for case_id in val_ids:
        add_case(case_id, cases[case_id], input_raw, target_raw)
    input_manifest = dataset_record(input_name, "zscore", len(cases))
    target_manifest = dataset_record(target_name, "CT_clip", len(cases))
    target_stats = target_fingerprint["foreground_intensity_properties_per_channel"]["0"]
    input_manifest["translation"] = {
        "target_dataset": target_name,
        "target_normalization": channel_name_to_normalization_mapping["CT_clip"].__name__,
        "target_intensity_properties": target_stats,
        "statistics_fit_split": "train158 only",
    }
    save_json(input_manifest, str(input_raw / "dataset.json"))
    save_json(target_manifest, str(target_raw / "dataset.json"))
    input_pre.mkdir(parents=True, exist_ok=True)
    save_json(input_manifest, str(input_pre / "dataset.json"))
    save_json(target_manifest, str(target_pre / "dataset.json"))
    save_json(input_plans, str(input_pre / f"{plans_identifier}.json"))

    identifier = PlansManager(input_plans).get_configuration("3d_fullres").data_identifier
    input_data = input_pre / identifier
    target_data = target_pre / identifier
    if input_data.exists() or target_data.exists():
        raise FileExistsError("strict G2 preprocessing outputs already exist; preserved them and stopped")
    configuration = PlansManager(input_plans).get_configuration("3d_fullres")
    input_preprocessor = configuration.preprocessor_class(verbose=False)
    target_plans_manager = PlansManager(target_plans)
    target_preprocessor = target_plans_manager.get_configuration("3d_fullres").preprocessor_class(verbose=False)
    input_preprocessor.run(dataset_id, "3d_fullres", plans_identifier, num_processes=args.processes)
    target_preprocessor.run(dataset_id + 1, "3d_fullres", plans_identifier, num_processes=args.processes)

    input_data.mkdir(exist_ok=True)
    target_data.mkdir(exist_ok=True)
    for case_id in sorted(cases):
        _store_target_as_seg(case_id, str(input_data), str(target_data))
    gt_directory = input_pre / "gt_segmentations"
    gt_directory.mkdir(parents=True, exist_ok=True)
    for case_id in val_ids:
        destination = gt_directory / f"{case_id}.nii.gz"
        if destination.exists():
            raise FileExistsError(f"unexpected validation target exists: {destination}")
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
        "planner": "nnUNetPlannerResUNet",
        "case_n": len(cases),
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "statistics_fit_n": len(train_ids),
        "statistics_fit_split": "train158 only",
        "target_intensity_properties": target_stats,
        "fixed_folds": [{"fold": f, "train_n": len(tr), "val_n": len(held)}
                         for f, tr, held in fixed_folds],
        "test_used": False,
        "source_audit_sha256": sha256(RUNS / "G0_audit/audit.json"),
        "preparation_code_sha256": sha256(Path(__file__).resolve()),
    }
    write_json(RUN / "preparation.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=107)
    parser.add_argument("--processes", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
