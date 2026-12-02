#!/usr/bin/env python3
"""Build a fixed development-only aorta proxy ROI from paired CTA files.

The reference mask is never passed to a generator or classifier. It is used
only by the local generation evaluator, because the organizer's mask and HU
protocol have not been released.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import signal
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from cohort import excluded_case_ids

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
EXCLUDED = excluded_case_ids()
STOP_REQUESTED = False


class SerialPool:
    """Keep nnU-Net's one-case file-list utility from spawning a worker pool."""

    def __init__(self, *args, **kwargs):
        del args, kwargs

    def __enter__(self):
        return self

    def __exit__(self, _exception_type, _exception, _traceback):
        return False

    @staticmethod
    def starmap(function, arguments):
        return [function(*argument) for argument in arguments]


def limit_nnunet_file_workers() -> None:
    from totalsegmentator.config import setup_nnunet

    setup_nnunet()
    from nnunetv2.utilities import utils as nnunet_utils

    nnunet_utils.Pool = SerialPool


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def advise_drop_file_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def selected_ids(split: str) -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        return sorted(row["id"] for row in rows if row["split"] == split and row["id"] not in EXCLUDED)


def case_metadata(case_id: str) -> dict:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["id"] == case_id:
                return row
    raise KeyError(f"case {case_id} missing from selected_cases.csv")


def input_path(split: str, case_id: str, role: str) -> Path:
    if role == "reference":
        return PROJECT / "训练验证" / split / "enhance" / f"{case_id}_enhance.nii.gz"
    return PROJECT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"


def run_one(split: str, case_id: str, role: str, device: str, fast: bool, output_root: Path) -> dict:
    source = input_path(split, case_id, role)
    case_root = output_root / split / case_id
    mask_path = case_root / "aorta.nii.gz"
    qc_path = case_root / "qc.json"
    if qc_path.is_file() and mask_path.is_file():
        saved = json.loads(qc_path.read_text(encoding="utf-8"))
        if saved.get("status") == "COMPLETE":
            return saved
    case_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    segmentation_seconds = 0.0
    record = {
        "case_id": case_id,
        "split": split,
        "role": role,
        "source": "paired_true_CTA_for_fixed_local_evaluation_reference_only" if role == "reference"
        else "NCCT_derived_inference_prior",
        "model_input": role == "prior",
        "official_true_false_lumen_label": False,
        "segmenter": "TotalSegmentator",
        "segmenter_version": "2.11.0",
        "segmenter_task": "total",
        "roi_subset": ["aorta"],
        "fast_3mm_model": bool(fast),
        "resampling_threads": 1,
        "device": device,
        "status": "FAILED",
    }
    try:
        from totalsegmentator.python_api import totalsegmentator

        generated = case_root / "aorta.nii.gz"
        if generated.is_file():
            try:
                with gzip.open(generated, "rb") as stream:
                    while stream.read(8 * 1024 * 1024):
                        pass
                nib.load(str(generated), mmap=True)
            except Exception:
                # A guard stop can interrupt a temporary NIfTI write. Remove
                # only this known incomplete per-case prediction before retry.
                generated.unlink()
        if not generated.is_file():
            segmentation_started = time.monotonic()
            totalsegmentator(
                input=source,
                output=case_root,
                roi_subset=["aorta"],
                fast=fast,
                nr_thr_resamp=1,
                nr_thr_saving=1,
                device=device,
                quiet=True,
                no_derived_masks=True,
            )
            segmentation_seconds = time.monotonic() - segmentation_started
        if not generated.is_file():
            raise FileNotFoundError(f"TotalSegmentator did not create {generated}")
        image = nib.as_closest_canonical(nib.load(str(generated), mmap=True))
        source_image = nib.load(str(source), mmap=True)
        mask = np.asanyarray(image.dataobj) > 0.5
        source_orientation = nib.orientations.io_orientation(source_image.affine)
        source_shape = tuple(source_image.shape[axis] for axis in np.argsort(source_orientation[:, 0]))
        source_affine = source_image.affine @ nib.orientations.inv_ornt_aff(
            source_orientation, source_image.shape)
        if image.shape != source_shape or not np.allclose(image.affine, source_affine, atol=1e-4):
            raise ValueError("reference mask geometry differs from CTA geometry")
        if mask.ndim != 3:
            raise ValueError("reference mask is not a 3-D array")
        z_present = np.any(mask, axis=(0, 1))
        if not z_present.any():
            raise ValueError("empty aorta proxy mask")
        bbox_indices = [np.flatnonzero(mask.any(axis=(1, 2))),
                        np.flatnonzero(mask.any(axis=(0, 2))), np.flatnonzero(z_present)]
        bbox = tuple(slice(int(axis[0]), int(axis[-1]) + 1) for axis in bbox_indices)
        # Every foreground voxel is in the box, so connectivity is unchanged.
        labels, component_count = ndimage.label(mask[bbox], structure=np.ones((3, 3, 3), dtype=np.uint8))
        component_sizes = np.bincount(labels.ravel())[1:]
        voxel_count = int(component_sizes.sum())
        spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
        z_indices = bbox_indices[2]
        measured_z_span = float((z_indices[-1] - z_indices[0] + 1) * spacing[2])
        internal_presence = z_present[z_indices[0]:z_indices[-1] + 1]
        gaps = np.diff(z_indices) - 1
        largest_component_fraction = float(component_sizes.max() / voxel_count)
        volume_mm3 = float(voxel_count * np.prod(spacing))
        annotated_z_span = float(case_metadata(case_id)["aorta_z_span_mm"]) if role == "reference" else None
        span_difference = abs(measured_z_span - annotated_z_span) if annotated_z_span is not None else None
        qc_pass = float(internal_presence.mean()) >= 0.75 and largest_component_fraction >= 0.5
        if span_difference is not None:
            qc_pass = qc_pass and span_difference <= max(50.0, 0.15 * annotated_z_span)
        record.update({
            "status": "COMPLETE",
            "mask_path": str(mask_path.relative_to(EXP)),
            "shape_xyz": list(source_shape),
            "spacing_mm": list(spacing),
            "voxel_count": voxel_count,
            "volume_mm3": volume_mm3,
            "component_count_26_connected": int(component_count),
            "largest_component_voxel_fraction": largest_component_fraction,
            "reference_metadata_aorta_z_span_mm": annotated_z_span,
            "z_span_difference_mm": span_difference,
            "qc_status": "PASS" if qc_pass else "REVIEW",
            "z_start_index": int(z_indices[0]),
            "z_end_index": int(z_indices[-1]),
            "z_span_mm": measured_z_span,
            "z_slice_presence_ratio": float(z_present.mean()),
            "z_presence_within_span_ratio": float(internal_presence.mean()),
            "max_internal_z_gap_mm": int(gaps.max(initial=0)) * spacing[2],
            "bbox_min_xyz": [int(axis.min()) for axis in bbox_indices],
            "bbox_max_xyz": [int(axis.max()) for axis in bbox_indices],
            "segmentation_elapsed_seconds": segmentation_seconds,
            "component_qc_extent": "foreground_bounding_box",
            "elapsed_seconds": time.monotonic() - started,
        })
        del mask, image, source_image
        advise_drop_file_cache(source)
        advise_drop_file_cache(generated)
    except Exception as exc:
        record.update({"error_type": type(exc).__name__, "error": str(exc)[:1000],
                       "elapsed_seconds": time.monotonic() - started})
    atomic_json(qc_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--role", choices=("reference", "prior"), default="reference")
    parser.add_argument("--case-id")
    parser.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    parser.add_argument("--fast", action="store_true", help="Use TotalSegmentator's 3 mm model")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--progress-path", type=Path)
    parser.add_argument("--skip-summary", action="store_true",
                        help="Leave split summary to a case-queue wrapper")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(EXP / "runs/G0_recovery/totalsegmentator_home"))
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", str(EXP / "recovery/official_weights/totalsegmentator"))
    config_home = Path(os.environ["TOTALSEG_HOME_DIR"])
    config_home.mkdir(parents=True, exist_ok=True)
    config_path = config_home / "config.json"
    if not config_path.exists():
        atomic_json(config_path, {"totalseg_id": "e07-local", "send_usage_stats": False,
                                  "prediction_counter": 0})
    if args.role == "reference" and args.split == "train":
        parser.error("reference ROI may be built only for val/test development evaluation")
    output_root = (args.output_root or EXP / "runs/G0_recovery" / (
        "aorta_roi_reference" if args.role == "reference" else "aorta_roi_prior")).resolve()
    progress_path = (args.progress_path or output_root / f"{args.split}_progress.json").resolve()
    if args.device == "gpu":
        limit_nnunet_file_workers()
    case_ids = [args.case_id] if args.case_id else selected_ids(args.split)
    records = []
    for index, case_id in enumerate(case_ids, 1):
        atomic_json(progress_path, {
            "status": "IN_PROGRESS", "split": args.split, "role": args.role,
            "epoch_or_step": f"aorta_mask_case={index - 1}/{len(case_ids)}",
            "completed_cases": index - 1, "expected_cases": len(case_ids),
            "current_case": case_id,
        })
        record = run_one(args.split, case_id, args.role, args.device, args.fast, output_root)
        records.append(record)
        print(json.dumps({"case_id": case_id, "status": record["status"],
                          "progress": f"{index}/{len(case_ids)}",
                          "z_span_mm": record.get("z_span_mm")}, ensure_ascii=False), flush=True)
        if STOP_REQUESTED:
            break
    complete = sum(row["status"] == "COMPLETE" for row in records)
    qc_pass = sum(row.get("qc_status") == "PASS" for row in records)
    summary = {
        "status": "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else
        "COMPLETE" if complete == len(case_ids) and qc_pass == len(case_ids) else "PARTIAL",
        "split": args.split,
        "role": args.role,
        "requested_cases": len(case_ids),
        "completed_cases": complete,
        "failed_cases": len(records) - complete,
        "qc_pass_cases": qc_pass,
        "qc_review_cases": complete - qc_pass,
        "segmenter": "TotalSegmentator 2.11.0 total task roi_subset=aorta",
        "reference_only": args.role == "reference",
        "official_true_false_lumen_label": False,
        "model_input_path": False,
        "fast_3mm_model": bool(args.fast),
        "output_root": str(output_root),
    }
    if not args.skip_summary:
        atomic_json(output_root / f"{args.split}_summary.json", summary)
    atomic_json(progress_path, {
        **summary,
        "status": summary["status"],
        "epoch_or_step": f"aorta_mask_case={complete}/{len(case_ids)}",
        "current_case": None,
    })
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 75 if STOP_REQUESTED else (0 if complete == len(case_ids) else 1)


if __name__ == "__main__":
    raise SystemExit(main())
