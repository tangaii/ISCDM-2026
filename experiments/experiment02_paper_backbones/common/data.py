"""Shared train/validation case manifest and geometry-safe NIfTI helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "训练验证"
CSV_PATH = PROJECT_ROOT / "selected_cases.csv"
ALLOWED_SPLITS = frozenset({"train", "val"})


@dataclass(frozen=True)
class Case:
    case_id: str
    patient_group: str
    split: str
    label: int
    plain_path: Path
    enhance_path: Path


def read_cases(splits: Iterable[str] = ("train", "val")) -> list[Case]:
    requested = set(splits)
    if not requested or not requested <= ALLOWED_SPLITS:
        raise ValueError(f"Only train/val are allowed, received {sorted(requested)}")
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases: list[Case] = []
    for row in rows:
        split = row["split"]
        if split not in requested:
            continue
        case_id = row["id"]
        cases.append(
            Case(
                case_id=case_id,
                patient_group=row["patient_group"],
                split=split,
                label=int(row["label"]),
                plain_path=DATA_ROOT / split / "plain" / f"{case_id}_plain_0000.nii.gz",
                enhance_path=DATA_ROOT / split / "enhance" / f"{case_id}_enhance.nii.gz",
            )
        )
    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case IDs in selected splits")
    groups: dict[str, str] = {}
    for case in cases:
        previous = groups.setdefault(case.patient_group, case.split)
        if previous != case.split:
            raise ValueError(f"patient leakage across train/val: {case.patient_group}")
        for path in (case.plain_path, case.enhance_path):
            if not path.is_file():
                raise FileNotFoundError(path)
    cases.sort(key=lambda case: (case.split, case.case_id))
    return cases


def load_pair(case: Case):
    """Load a paired case canonically while retaining original NIfTI geometry."""
    plain_image = nib.load(str(case.plain_path))
    enhance_image = nib.load(str(case.enhance_path))
    plain_canonical = nib.as_closest_canonical(plain_image)
    enhance_canonical = nib.as_closest_canonical(enhance_image)
    if plain_canonical.shape != enhance_canonical.shape:
        raise ValueError(f"shape mismatch for {case.case_id}")
    if not np.allclose(plain_canonical.affine, enhance_canonical.affine, atol=1e-3):
        raise ValueError(f"affine mismatch for {case.case_id}")
    plain = np.asarray(plain_canonical.dataobj, dtype=np.float32)
    enhance = np.asarray(enhance_canonical.dataobj, dtype=np.float32)
    if not np.isfinite(plain).all() or not np.isfinite(enhance).all():
        raise ValueError(f"non-finite voxel values for {case.case_id}")
    return plain_image, plain_canonical, plain, enhance


def save_canonical_prediction(reference_image, prediction_canonical: np.ndarray, output_path: Path) -> None:
    """Save an RAS-canonical prediction in the original input array orientation."""
    target_shape = tuple(reference_image.shape)
    if prediction_canonical.ndim != 3:
        raise ValueError("prediction must be a 3-D array")
    canonical_reference = nib.as_closest_canonical(reference_image)
    if prediction_canonical.shape != canonical_reference.shape:
        raise ValueError(
            f"prediction shape {prediction_canonical.shape} does not match "
            f"canonical input shape {canonical_reference.shape}"
        )
    original_ornt = nib.orientations.io_orientation(reference_image.affine)
    canonical_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    to_canonical = nib.orientations.ornt_transform(original_ornt, canonical_ornt)
    to_original = nib.orientations.ornt_transform(canonical_ornt, original_ornt)
    restored = nib.orientations.apply_orientation(prediction_canonical, to_original)
    if restored.shape != target_shape:
        raise ValueError(f"restored shape {restored.shape} != original {target_shape}")
    header = reference_image.header.copy()
    header.set_data_dtype(np.float32)
    output = nib.Nifti1Image(restored.astype(np.float32), reference_image.affine, header)
    output.set_qform(reference_image.get_qform(), int(reference_image.header["qform_code"]))
    output.set_sform(reference_image.get_sform(), int(reference_image.header["sform_code"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(output_path))


def case_record(case: Case) -> dict:
    return {
        "id": case.case_id,
        "patient_group": case.patient_group,
        "split": case.split,
        "label": case.label,
        "plain_path": str(case.plain_path),
        "enhance_path": str(case.enhance_path),
    }
