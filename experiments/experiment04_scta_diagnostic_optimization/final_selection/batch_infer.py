#!/usr/bin/env python3
"""Batch NCCT-only inference wrapper for the Experiment 04 final entry point."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from infer_ncct_to_cta import (  # noqa: E402
    DEFAULT_CLASSIFIER,
    DEFAULT_GENERATOR,
    autocast_context,
    dependency_probe,
    generate_cta,
    load_classifier,
    load_generator,
    preprocess_scta,
    save_prediction,
    sha256,
)
from common_utils import preprocess_ncct  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator-checkpoint", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--classifier-checkpoint", type=Path, default=DEFAULT_CLASSIFIER)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*_plain_0000.nii.gz"))
    if not files:
        raise FileNotFoundError(f"no NCCT files in {args.input_dir}")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    generator = load_generator(args.generator_checkpoint, device)
    classifier = load_classifier(args.classifier_checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.time()
    for index, ncct_path in enumerate(files, start=1):
        case_started = time.time()
        reference = nib.load(str(ncct_path))
        canonical = nib.as_closest_canonical(reference)
        volume_xyz = np.asarray(canonical.dataobj, dtype=np.float32)
        if volume_xyz.ndim != 3 or not np.isfinite(volume_xyz).all():
            raise ValueError(f"invalid NCCT {ncct_path}")
        prediction = generate_cta(generator, volume_xyz, device, args.batch_size, args.image_size)
        out_cta = args.out_dir / f"{ncct_path.name.replace('_plain_0000.nii.gz', '')}_synthetic_cta.nii.gz"
        save_prediction(reference, prediction, out_cta)
        ncct_array, _ = preprocess_ncct(ncct_path)
        scta_array = preprocess_scta(prediction, tuple(float(value) for value in canonical.header.get_zooms()[:3]))
        ncct_tensor = torch.from_numpy(ncct_array[None, None]).float()
        scta_tensor = torch.from_numpy(scta_array[None, None]).float()
        with torch.inference_mode():
            with autocast_context(device):
                logit = classifier(ncct_tensor.to(device), scta_tensor.to(device))
            probability = float(torch.sigmoid(logit.float()).cpu().item())
        output_image = nib.load(str(out_cta))
        output_values = np.asarray(output_image.dataobj, dtype=np.float32)
        record = {
            "status": "COMPLETE",
            "case_id": ncct_path.name.replace("_plain_0000.nii.gz", ""),
            "ncct": str(ncct_path),
            "synthetic_cta": str(out_cta),
            "dissection_probability": probability,
            "binary_prediction_threshold_0_5": int(probability >= 0.5),
            "cta_finite": bool(np.isfinite(output_values).all()),
            "input_shape": [int(value) for value in reference.shape[:3]],
            "output_shape": [int(value) for value in output_image.shape[:3]],
            "affine_equal": bool(np.allclose(reference.affine, output_image.affine, atol=1e-5)),
            "orientation_codes": list(nib.aff2axcodes(reference.affine)),
            "inference_seconds": time.time() - case_started,
        }
        (args.out_dir / f"{record['case_id']}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        records.append(record)
        print(f"{index}/{len(files)} {record['case_id']} p={probability:.6f} sec={record['inference_seconds']:.2f}", flush=True)
    summary = {
        "status": "COMPLETE",
        "input_contract": "NCCT directory glob only. Labels and selected_cases.csv are not read.",
        "n": len(records),
        "records": records,
        "mean_inference_seconds": float(np.mean([value["inference_seconds"] for value in records])),
        "total_seconds": time.time() - started,
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "generator_checkpoint": str(args.generator_checkpoint),
        "generator_checkpoint_sha256": sha256(args.generator_checkpoint),
        "classifier_checkpoint": str(args.classifier_checkpoint),
        "classifier_checkpoint_sha256": sha256(args.classifier_checkpoint),
        "config_sha256": {
            str(config): sha256(config)
            for checkpoint in (args.generator_checkpoint, args.classifier_checkpoint)
            for config in (checkpoint.parent / "config.json", checkpoint.parent.parent / "config.json")
            if config.is_file()
        },
    }
    (args.out_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("status", "n", "mean_inference_seconds", "total_seconds", "device")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
