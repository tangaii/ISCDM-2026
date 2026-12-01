"""Create a patient-safe, fixed-split nnU-Net Translation development dataset."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import save_json

from experiment import ROOT, RUNS, dev_cases, folds, sha256, write_json

VENDOR = Path(__file__).resolve().parents[1] / "vendor/nnUNet_translation"
sys.path.insert(0, str(VENDOR))


def run(args):
    import nnunetv2
    from nnunetv2.translation.prepare import _store_target_as_seg, make_target_plans
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    from nnunetv2.experiment_planning.plan_and_preprocess_api import (
        extract_fingerprints, plan_experiment_dataset, preprocess,
    )
    from nnunetv2.preprocessing.normalization.map_channel_name_to_normalization import channel_name_to_normalization_mapping
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from batchgenerators.utilities.file_and_folder_operations import join, load_json

    cases = dev_cases()
    train_ids = [case_id for case_id, row in cases.items() if row["split"] == "train"]
    val_ids = [case_id for case_id, row in cases.items() if row["split"] == "val"]
    raw_root = Path(os.environ["nnUNet_raw"])
    preprocessed_root = Path(os.environ["nnUNet_preprocessed"])
    Path(os.environ["nnUNet_results"]).mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    preprocessed_root.mkdir(parents=True, exist_ok=True)
    dataset_id = args.dataset_id
    input_name = f"Dataset{dataset_id:03d}_ISCDME07"
    target_name = f"Dataset{dataset_id+1:03d}_ISCDME07Target"
    input_raw, target_raw = raw_root / input_name, raw_root / target_name
    input_pre, target_pre = preprocessed_root / input_name, preprocessed_root / target_name
    expected_ids = set(cases)
    raw_ready = all((folder / child).is_dir() for folder in (input_raw, target_raw)
                    for child in ("imagesTr", "labelsTr"))
    if raw_ready:
        source_links = list((input_raw / "imagesTr").glob("*_0000.nii.gz"))
        target_links = list((target_raw / "imagesTr").glob("*_0000.nii.gz"))
        labels = list((input_raw / "labelsTr").glob("*.nii.gz"))
        if ({p.name[:-len("_0000.nii.gz")] for p in source_links} != expected_ids
                or {p.name[:-len("_0000.nii.gz")] for p in target_links} != expected_ids
                or {p.name[:-len(".nii.gz")] for p in labels} != expected_ids
                or not all(p.is_symlink() for p in source_links + target_links)):
            raise RuntimeError("existing G2 raw data is partial or changed; preserved it for review")
    elif any(folder.exists() for folder in (input_raw, target_raw, input_pre, target_pre)):
        raise FileExistsError("G2 partial dataset directories exist and do not form a resumable raw dataset")
    else:
        for folder in (input_raw / "imagesTr", input_raw / "labelsTr", target_raw / "imagesTr", target_raw / "labelsTr"):
            folder.mkdir(parents=True, exist_ok=False)
        for case_id, row in sorted(cases.items()):
            plain = ROOT / row["plain"]["path"]
            enhance = ROOT / row["enhance"]["path"]
            if sha256(plain) != row["plain"]["sha256"] or sha256(enhance) != row["enhance"]["sha256"]:
                raise ValueError(f"source audit mismatch for {case_id}")
            # Keep medical volumes at their original location and link them into the isolated raw tree.
            for source, destination in ((plain, input_raw / "imagesTr" / f"{case_id}_0000.nii.gz"),
                                        (enhance, target_raw / "imagesTr" / f"{case_id}_0000.nii.gz")):
                destination.symlink_to(source)
            source_image = nib.load(plain)
            dummy = np.ones(source_image.shape, dtype=np.uint8)
            dummy_image = nib.Nifti1Image(dummy, source_image.affine, source_image.header)
            dummy_image.header.set_data_dtype(np.uint8)
            dummy_path = input_raw / "labelsTr" / f"{case_id}.nii.gz"
            target_dummy_path = target_raw / "labelsTr" / f"{case_id}.nii.gz"
            nib.save(dummy_image, dummy_path)
            target_dummy_path.symlink_to(dummy_path)

    labels = {"background": 0, "image": 1}
    save_json({"channel_names": {"0": "zscore"}, "labels": labels,
               "numTraining": len(cases), "file_ending": ".nii.gz"}, str(input_raw / "dataset.json"))
    save_json({"channel_names": {"0": "CT_clip"}, "labels": labels,
               "numTraining": len(cases), "file_ending": ".nii.gz"}, str(target_raw / "dataset.json"))
    save_json({"name": input_name, "description": "E07 NCCT to synthetic CTA development pairs",
               "reference": "E07 recovery", "licence": "internal", "release": "1.0",
               "tensorImageSize": "4D", "channel_names": {"0": "zscore"}, "labels": labels,
               "numTraining": len(cases), "file_ending": ".nii.gz"}, str(input_raw / "dataset.json"))

    plans_module = Path(nnunetv2.__path__[0]) / "experiment_planning"
    planner_class = recursive_find_python_class(str(plans_module), "nnUNetPlannerResUNet",
                                                  current_module="nnunetv2.experiment_planning")
    extract_fingerprints([dataset_id, dataset_id + 1], num_processes=args.processes,
                         check_dataset_integrity=True, clean=True, verbose=False)
    input_plans, plans_identifier = plan_experiment_dataset(dataset_id, planner_class)
    target_fingerprint = load_json(str(target_pre / "dataset_fingerprint.json"))
    target_plans = make_target_plans(input_plans, target_name, target_fingerprint,
                                     load_json(str(target_raw / "dataset.json")))
    save_json(target_plans, str(target_pre / f"{plans_identifier}.json"))
    save_json({"channel_names": {"0": "zscore"}, "labels": labels,
               "numTraining": len(cases), "file_ending": ".nii.gz",
               "translation": {"target_dataset": target_name,
                               "target_normalization": channel_name_to_normalization_mapping["CT_clip"].__name__,
                               "target_intensity_properties": target_fingerprint["foreground_intensity_properties_per_channel"]["0"]}},
              str(input_raw / "dataset.json"))
    shutil.copyfile(input_raw / "dataset.json", input_pre / "dataset.json")
    shutil.copyfile(target_raw / "dataset.json", target_pre / "dataset.json")
    preprocess([dataset_id, dataset_id + 1], plans_identifier, ["3d_fullres"], [args.processes])
    plans_manager = PlansManager(input_plans)
    identifier = plans_manager.get_configuration("3d_fullres").data_identifier
    input_data = input_pre / identifier
    target_data = target_pre / identifier
    for case_id in sorted(cases):
        _store_target_as_seg(case_id, str(input_data), str(target_data))
        gt_path = input_pre / "gt_segmentations" / f"{case_id}.nii.gz"
        shutil.copyfile(target_raw / "imagesTr" / f"{case_id}_0000.nii.gz", gt_path)

    split_records = []
    fixed_folds = folds(cases)
    for fold_id, tr, val in fixed_folds:
        split_records.append({"train": sorted(tr), "val": sorted(val)})
    save_json(split_records, str(input_pre / "fixed_folds_e05.json"))
    # nnU-Net fold 0 is the dedicated 158/40 generator development split.
    # The historical five folds remain recorded beside it for later OOF work.
    save_json([{"train": sorted(train_ids), "val": sorted(val_ids)}], str(input_pre / "splits_final.json"))
    metadata = {"status": "COMPLETE", "dataset_id": dataset_id, "input_dataset": input_name,
                "target_dataset": target_name, "plans_identifier": plans_identifier,
                "configuration": "3d_fullres", "trainer": "nnUNetTrainerMRCT",
                "planner": "nnUNetPlannerResUNet", "case_n": len(cases),
                "train_n": len(train_ids), "val_n": len(val_ids),
                "fixed_folds": [{"fold": f, "train_n": len(tr), "val_n": len(val)} for f,tr,val in fixed_folds],
                "test_used": False,
                "source_audit_sha256": sha256(Path(__file__).resolve().parents[1] / "runs/G0_audit/audit.json"),
                "train_ids": sorted(train_ids), "val_ids": sorted(val_ids)}
    write_json(RUNS / "G2_nnunet_translation/preparation.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=97)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
