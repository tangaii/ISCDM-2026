#!/usr/bin/env python3
"""Generate a synthetic CTA and full-scan dissection probability from NCCT only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as torch_f
from nibabel.orientations import (apply_orientation, axcodes2ornt, io_orientation,
                                  ornt_transform)
from scipy.ndimage import zoom
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PROJECT = EXP.parents[1]
VENDOR = EXP / "vendor/flexict"
WEIGHTS = EXP / "recovery/official_weights/flexict/FlexiCT-3D.safetensors"
GENERATOR_CHECKPOINT = EXP / "final_selection/generator_best.pt"
CLASSIFIER_CHECKPOINT = EXP / "final_selection/classifier_best.pt"
REFINER_CHECKPOINT = EXP / "final_selection/refiner_best.pt"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VENDOR))

from ctagan_core import Generator, predict_volume, sha256
from cache_ctagan_coarse_2mm import output_shape_at_spacing, resample_volume_gpu
from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS
from flexi_ct.models import flexi_ct_backbone_base
from extract_g4_flexict_features import extract_window_features, resample_flexict
from g4_refinement import AortaResidualRefiner, predict_volume as predict_refined_volume
from train_window_mil import AttentionMIL, select_columns


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def case_name(path: Path) -> str:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    if name.endswith("_plain_0000"):
        name = name[:-len("_plain_0000")]
    return name


def drop_file_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or not path.is_file():
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def build_models(device: torch.device, generator_path: Path, classifier_path: Path,
                 refiner_path: Path | None = None,
                 secondary_classifier_path: Path | None = None):
    generator_checkpoint = torch.load(generator_path, map_location="cpu", weights_only=False)
    generator = Generator(1, 1).to(device)
    generator_state = generator_checkpoint.get("generator", generator_checkpoint.get("state_dict", generator_checkpoint))
    generator.load_state_dict(generator_state, strict=True)
    generator.eval()
    del generator_checkpoint, generator_state

    encoder_weights = load_file(str(WEIGHTS), device="cpu")
    encoder = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
    encoder.load_state_dict({key[len("backbone."):]: value for key, value in encoder_weights.items()
                             if key.startswith("backbone.")}, strict=True)
    del encoder_weights
    encoder.patch_embed_3D.set_patch_size(16)
    encoder.patch_size = 16
    encoder.to(device).eval()

    classifier_checkpoint = torch.load(classifier_path, map_location="cpu", weights_only=False)
    signature = classifier_checkpoint["signature"]
    classifier = AttentionMIL(int(signature["input_width"]), signature["pooling"]).to(device)
    classifier.load_state_dict(classifier_checkpoint["model"], strict=True)
    classifier.eval()
    secondary_classifier = None
    secondary_signature = None
    if secondary_classifier_path is not None:
        secondary_checkpoint = torch.load(secondary_classifier_path, map_location="cpu", weights_only=False)
        secondary_signature = secondary_checkpoint["signature"]
        if (secondary_signature["input_width"] != signature["input_width"]
                or secondary_signature["pooling"] != signature["pooling"]
                or secondary_signature["mode"] != signature["mode"]
                or secondary_signature["encoder_sha256"] != sha256(WEIGHTS)
                or secondary_signature["train_feature_generator_sha256"] != sha256(generator_path)):
            raise ValueError("secondary classifier is not architecture- and generator-matched")
        secondary_classifier = AttentionMIL(
            int(secondary_signature["input_width"]), secondary_signature["pooling"]).to(device)
        secondary_classifier.load_state_dict(secondary_checkpoint["model"], strict=True)
        secondary_classifier.eval()
        del secondary_checkpoint
    refiner = None
    if refiner_path is not None:
        refiner_checkpoint = torch.load(refiner_path, map_location="cpu", weights_only=False)
        if refiner_checkpoint["signature"]["generator_checkpoint_sha256"] != sha256(generator_path):
            raise ValueError("G4 refiner and CTA-GAN checkpoints do not match")
        expected_refiner = classifier_checkpoint.get("signature", {}).get("train_feature_refiner_sha256")
        if expected_refiner is not None and expected_refiner != sha256(refiner_path):
            raise ValueError("classifier feature cache and G4 refiner checkpoints do not match")
        refiner = AortaResidualRefiner().to(device)
        refiner.load_state_dict(refiner_checkpoint["model"], strict=True)
        refiner.eval()
        del refiner_checkpoint
    return (generator, encoder, classifier, signature, classifier_checkpoint,
            refiner, secondary_classifier, secondary_signature)


def normalize(volume: np.ndarray) -> np.ndarray:
    mean = float(volume.mean(dtype=np.float64))
    deviation = max(float(volume.std(dtype=np.float64)), 1e-6)
    return ((volume - mean) / deviation).astype(np.float32, copy=False)


def resample_hu(volume: np.ndarray, spacing: tuple[float, float, float],
                clip: tuple[float, float]) -> np.ndarray:
    volume = np.clip(np.asarray(volume, dtype=np.float32), *clip)
    crop_sizes = [max(1, min(size, int(round(256.0 / step))))
                  for size, step in zip(volume.shape[:2], spacing[:2])]
    starts = [(size - crop) // 2 for size, crop in zip(volume.shape[:2], crop_sizes)]
    volume = volume[starts[0]:starts[0] + crop_sizes[0],
                    starts[1]:starts[1] + crop_sizes[1], :]
    target_shape = (128, 128, max(1, int(round(volume.shape[2] * spacing[2] / 2.0))))
    return zoom(volume, tuple(target / size for target, size in zip(target_shape, volume.shape)),
                order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)


@torch.inference_mode()
def build_patient_features(encoder, device: torch.device, ncct_hu: np.ndarray,
                           scta_hu: np.ndarray) -> np.ndarray:
    ncct_normalized = normalize(ncct_hu).transpose(2, 1, 0)
    scta_normalized = normalize(scta_hu).transpose(2, 1, 0)
    delta_dhw = np.clip((scta_hu - ncct_hu) / 2000.0, -2.0, 2.0).transpose(2, 1, 0)
    depth = ncct_normalized.shape[0]
    starts = list(range(0, max(depth - 96, 0) + 1, 48))
    last_start = max(depth - 96, 0)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    starts = sorted(set(starts))
    features = []
    for start in starts:
        stop = min(start + 96, depth)

        def get_window(volume: np.ndarray, fill: float) -> np.ndarray:
            selected = volume[start:stop]
            if len(selected) < 96:
                selected = np.pad(selected, ((0, 96 - len(selected)), (0, 0), (0, 0)),
                                  mode="constant", constant_values=fill)
            return np.ascontiguousarray(selected)

        ncct_window = get_window(ncct_normalized, float(ncct_normalized.min()))
        scta_window = get_window(scta_normalized, float(scta_normalized.min()))
        delta_window = get_window(delta_dhw, 0.0)
        tensors = [torch.from_numpy(value)[None, None].to(device)
                   for value in (ncct_window, scta_window)]
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            ncct_feature = encoder(tensors[0], is_training=True)["x_norm_clstoken"][0].float()
            scta_feature = encoder(tensors[1], is_training=True)["x_norm_clstoken"][0].float()
        delta_tensor = torch.from_numpy(delta_window)[None, None]
        pooled_delta = torch_f.adaptive_avg_pool3d(delta_tensor, (4, 4, 4)).flatten()
        features.append(torch.cat((ncct_feature.cpu(), scta_feature.cpu(), pooled_delta)).numpy())
        del tensors, delta_tensor, ncct_feature, scta_feature, pooled_delta
    return np.asarray(features, dtype=np.float32)


def save_scta(original: nib.Nifti1Image, prediction: np.ndarray,
              output_path: Path) -> None:
    ras_orientation = axcodes2ornt(("R", "A", "S"))
    original_orientation = io_orientation(original.affine)
    canonical_to_original = ornt_transform(ras_orientation, original_orientation)
    restored = apply_orientation(np.asarray(prediction), canonical_to_original)
    if tuple(restored.shape) != tuple(original.shape):
        raise ValueError(f"restored shape {restored.shape} does not match NCCT shape {original.shape}")
    header = original.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(1.0, 0.0)
    result = nib.Nifti1Image(restored, original.affine, header=header)
    qform, qcode = original.get_qform(coded=True)
    sform, scode = original.get_sform(coded=True)
    result.set_qform(qform, int(qcode))
    result.set_sform(sform, int(scode))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_nifti = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.nii")
    temporary_gzip = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.nii.gz")
    try:
        pigz = shutil.which("pigz")
        if pigz:
            nib.save(result, str(temporary_nifti))
            with temporary_nifti.open("rb") as source, temporary_gzip.open("wb") as destination:
                subprocess.run([pigz, "-1", "-n", "-p", "2", "-c"],
                               stdin=source, stdout=destination, check=True)
                destination.flush()
                os.fsync(destination.fileno())
        else:
            nib.save(result, str(temporary_gzip))
        os.replace(temporary_gzip, output_path)
    finally:
        drop_file_cache(temporary_nifti)
        temporary_nifti.unlink(missing_ok=True)
        temporary_gzip.unlink(missing_ok=True)


def predict_g4_case(source_xyz: np.ndarray, spacing_xyz: tuple[float, float, float],
                    case_id: str, output_dir: Path, device: torch.device,
                    generator, refiner, encoder, classifier, signature: dict,
                    secondary_classifier=None, secondary_signature: dict | None = None
                    ) -> tuple[np.ndarray, float, float | None]:
    target_shape_xyz = output_shape_at_spacing(tuple(int(v) for v in source_xyz.shape),
                                                spacing_xyz, 2.0)
    output_spacing_xyz = tuple(
        float((source_size - 1) * spacing / (target_size - 1))
        if source_size > 1 and target_size > 1 else float(spacing)
        for source_size, spacing, target_size in zip(source_xyz.shape, spacing_xyz, target_shape_xyz)
    )

    ncct_native_norm = np.clip(np.asarray(source_xyz, dtype=np.float32), -1000.0, 3000.0)
    ncct_native_norm = (ncct_native_norm + 1000.0) / 4000.0
    ncct_grid_xyz = resample_volume_gpu(ncct_native_norm, target_shape_xyz, device)
    del ncct_native_norm

    coarse_work_path = output_dir / "work" / f"{case_id}_ctagan_native.npy"
    coarse_native = predict_volume(generator, source_xyz, device, coarse_work_path,
                                   inference_batch_size=1)
    coarse_native_hu = np.array(coarse_native, dtype=np.float32, copy=True)
    if isinstance(coarse_native, np.memmap):
        coarse_native._mmap.close()
    del coarse_native
    np.clip(coarse_native_hu, -1000.0, 3000.0, out=coarse_native_hu)
    secondary_probability = None
    if secondary_classifier is not None:
        ncct_classifier_hu = resample_hu(source_xyz, spacing_xyz, (-1000.0, 1000.0))
        coarse_classifier_hu = resample_hu(coarse_native_hu, spacing_xyz, (-1000.0, 3000.0))
        baseline_features = build_patient_features(
            encoder, device, ncct_classifier_hu, coarse_classifier_hu)
        baseline_selected = np.asarray(
            select_columns(baseline_features, secondary_signature["mode"]), dtype=np.float32)
        with torch.inference_mode():
            secondary_probability = float(torch.sigmoid(
                secondary_classifier(torch.from_numpy(baseline_selected).to(device))).cpu())
        del ncct_classifier_hu, coarse_classifier_hu, baseline_features, baseline_selected
    coarse_native_hu += 1000.0
    coarse_native_hu /= 4000.0
    coarse_grid_xyz = resample_volume_gpu(coarse_native_hu, target_shape_xyz, device)
    del coarse_native_hu

    ncct_grid_dhw = np.ascontiguousarray(ncct_grid_xyz.transpose(2, 1, 0))
    coarse_grid_dhw = np.ascontiguousarray(coarse_grid_xyz.transpose(2, 1, 0))
    refined_grid_dhw = predict_refined_volume(refiner, ncct_grid_dhw, coarse_grid_dhw, device)
    refined_grid_xyz = np.ascontiguousarray(refined_grid_dhw.transpose(2, 1, 0))

    ncct_grid_hu = ncct_grid_xyz * 4000.0 - 1000.0
    refined_grid_hu = refined_grid_xyz * 4000.0 - 1000.0
    ncct_flexict = resample_flexict(ncct_grid_hu, output_spacing_xyz, (-1000.0, 1000.0))
    scta_flexict = resample_flexict(refined_grid_hu, output_spacing_xyz, (-1000.0, 3000.0))
    patient_features = extract_window_features(encoder, device, ncct_flexict, scta_flexict)
    selected = np.asarray(select_columns(patient_features, signature["mode"]), dtype=np.float32)
    with torch.inference_mode():
        probability = float(torch.sigmoid(classifier(torch.from_numpy(selected).to(device))).cpu())

    refined_native_norm = resample_volume_gpu(refined_grid_xyz, tuple(int(v) for v in source_xyz.shape), device)
    refined_native_hu = refined_native_norm * 4000.0 - 1000.0
    del ncct_grid_xyz, coarse_grid_xyz, ncct_grid_dhw, coarse_grid_dhw
    del refined_grid_dhw, refined_grid_xyz, ncct_grid_hu, refined_grid_hu
    del ncct_flexict, scta_flexict, patient_features, selected, refined_native_norm
    coarse_work_path.unlink(missing_ok=True)
    return refined_native_hu.astype(np.float32, copy=False), probability, secondary_probability


def infer_one(path: Path, output_dir: Path, device: torch.device,
              generator, encoder, classifier, signature: dict,
              model_version: dict, refiner=None, secondary_classifier=None,
              secondary_signature: dict | None = None,
              average_probabilities: bool = False, threshold: float = 0.5) -> dict:
    started = time.monotonic()
    source_stat = path.stat()
    original = nib.load(str(path), mmap=True)
    canonical = nib.as_closest_canonical(original)
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    source = np.asarray(canonical.dataobj, dtype=np.float32)
    case_timings = {"load_ncct_seconds": time.monotonic() - started}
    scta_path = output_dir / "scta" / f"{case_name(path)}_scta.nii.gz"
    model_started = time.monotonic()
    if refiner is None:
        work = output_dir / "work" / f"{case_name(path)}.npy"
        prediction = predict_volume(generator, source, device, work, inference_batch_size=1)
        ncct_hu = resample_hu(source, spacing, (-1000.0, 1000.0))
        scta_hu = resample_hu(prediction, spacing, (-1000.0, 3000.0))
        patient_features = build_patient_features(encoder, device, ncct_hu, scta_hu)
        selected = select_columns(patient_features, signature["mode"])
        with torch.inference_mode():
            primary_probability = float(torch.sigmoid(classifier(torch.from_numpy(selected).to(device))).cpu())
            secondary_probability = None
    else:
        prediction, primary_probability, secondary_probability = predict_g4_case(
            source, spacing, case_name(path), output_dir, device,
            generator, refiner, encoder, classifier, signature,
            secondary_classifier, secondary_signature)
    if average_probabilities and secondary_probability is None:
        raise RuntimeError("probability averaging requires two matched model predictions")
    probability = ((primary_probability + secondary_probability) / 2.0
                   if average_probabilities else primary_probability)
    case_timings["generation_and_classification_seconds"] = time.monotonic() - model_started
    save_started = time.monotonic()
    save_scta(original, prediction, scta_path)
    case_timings["save_nifti_seconds"] = time.monotonic() - save_started
    if isinstance(prediction, np.memmap):
        prediction._mmap.close()
    del prediction
    output_image = nib.load(str(scta_path), mmap=True)
    result = {"case_id": case_name(path), "ncct_path": str(path.resolve()),
              "synthetic_cta_path": str(scta_path.resolve()), "dissection_probability": probability,
              "primary_classifier_probability": primary_probability,
              "secondary_classifier_probability": secondary_probability,
              "classification_aggregation": model_version["classification_aggregation"],
              "predicted_label": int(probability >= threshold), "threshold": threshold,
              "status": "COMPLETE", "inference_seconds": time.monotonic() - started,
              "model_version": model_version,
              "input_size_bytes": source_stat.st_size,
              "input_mtime_ns": source_stat.st_mtime_ns,
              "input_shape": list(original.shape), "output_shape": list(output_image.shape),
              "affine_match": bool(np.allclose(original.affine, output_image.affine,
                                                rtol=0.0, atol=1e-5)),
              "official_schema": "OFFICIAL_SCHEMA_UNVERIFIED", "stage_seconds": case_timings}
    if refiner is None:
        work.unlink(missing_ok=True)
    del original, canonical, source
    drop_file_cache(path)
    drop_file_cache(scta_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ncct", type=Path)
    source.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator-checkpoint", type=Path, default=GENERATOR_CHECKPOINT)
    parser.add_argument("--classifier-checkpoint", type=Path, default=CLASSIFIER_CHECKPOINT)
    parser.add_argument("--refiner-checkpoint", type=Path, default=REFINER_CHECKPOINT,
                        help="optional G4 residual refiner paired with the selected CTA-GAN checkpoint")
    parser.add_argument("--secondary-classifier-checkpoint", type=Path,
                        help="optional classifier trained on a matched alternate sCTA branch")
    parser.add_argument("--average-probabilities", action="store_true",
                        help="average the primary and secondary classifier probabilities equally")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="frozen probability threshold used only for the predicted label")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard index must be in [0, shard count)")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("classification threshold must be within [0, 1]")
    if args.average_probabilities and (args.secondary_classifier_checkpoint is None
                                       or args.refiner_checkpoint is None):
        parser.error("probability averaging requires a secondary classifier and the G4 refiner")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    required_paths = [args.generator_checkpoint, args.classifier_checkpoint, WEIGHTS]
    if args.refiner_checkpoint is not None:
        required_paths.append(args.refiner_checkpoint)
    if args.secondary_classifier_checkpoint is not None:
        required_paths.append(args.secondary_classifier_checkpoint)
    for required in required_paths:
        if not required.is_file():
            raise FileNotFoundError(required)
    if args.ncct is not None:
        files = [args.ncct]
    else:
        files = sorted(path for path in args.input_dir.iterdir()
                       if path.is_file() and (path.name.lower().endswith(".nii") or
                                              path.name.lower().endswith(".nii.gz")))
    files = files[args.shard_index::args.shard_count]
    if not files:
        raise ValueError("no NCCT files found for this input or shard")
    if len({case_name(path) for path in files}) != len(files):
        raise ValueError("NCCT filenames map to duplicate case IDs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "work").mkdir(exist_ok=True)
    records_dir = args.output_dir / "case_records"
    records_dir.mkdir(exist_ok=True)
    (generator, encoder, classifier, signature, classifier_payload, refiner,
     secondary_classifier, secondary_signature) = build_models(
        device, args.generator_checkpoint, args.classifier_checkpoint, args.refiner_checkpoint,
        args.secondary_classifier_checkpoint)
    del classifier_payload
    model_version = {
        "generator_sha256": sha256(args.generator_checkpoint),
        "classifier_sha256": sha256(args.classifier_checkpoint),
        "secondary_classifier_sha256": (sha256(args.secondary_classifier_checkpoint)
                                         if args.secondary_classifier_checkpoint else None),
        "flexict_encoder_sha256": sha256(WEIGHTS),
        "refiner_sha256": sha256(args.refiner_checkpoint) if args.refiner_checkpoint else None,
        "mode": signature["mode"],
        "pooling": signature["pooling"],
        "frozen_encoder": signature["frozen_encoder"],
        "inference_code_sha256": sha256(Path(__file__)),
        "classification_aggregation": ("equal_average" if args.average_probabilities
                                       else "primary_classifier"),
    }
    records = []
    for index, path in enumerate(files, 1):
        record_path = records_dir / f"{case_name(path)}.json"
        scta_path = args.output_dir / "scta" / f"{case_name(path)}_scta.nii.gz"
        record = None
        if record_path.is_file() and scta_path.is_file():
            try:
                saved = json.loads(record_path.read_text(encoding="utf-8"))
                version = saved.get("model_version", {})
                matching_models = all(version.get(key) == value
                                      for key, value in model_version.items()
                                      if key in version)
                matching_threshold = float(saved.get("threshold", 0.5)) == args.threshold
                saved_input_size = saved.get("input_size_bytes")
                saved_input_mtime = saved.get("input_mtime_ns")
                matching_input = (saved_input_size is None or saved_input_mtime is None
                                  or (saved_input_size == path.stat().st_size
                                      and saved_input_mtime == path.stat().st_mtime_ns))
                output_image = nib.load(str(scta_path), mmap=True)
                input_image = nib.load(str(path), mmap=True)
                matching_geometry = (tuple(output_image.shape) == tuple(input_image.shape)
                                     and np.allclose(output_image.affine, input_image.affine,
                                                     rtol=0.0, atol=1e-5))
                del output_image, input_image
                if (matching_models and matching_threshold and matching_input and matching_geometry
                        and saved.get("status") == "COMPLETE"):
                    record = saved
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                record = None
        if record is None:
            record = infer_one(path, args.output_dir, device, generator, encoder, classifier,
                               signature, model_version, refiner, secondary_classifier,
                               secondary_signature, args.average_probabilities, args.threshold)
            atomic_json(record_path, record)
        records.append(record)
        print(json.dumps({"progress": f"{index}/{len(files)}", **record}, ensure_ascii=False), flush=True)
    output_csv = args.output_dir / f"predictions_shard_{args.shard_index:03d}.csv"
    fields = ["case_id", "ncct_path", "synthetic_cta_path", "dissection_probability",
              "primary_classifier_probability", "secondary_classifier_probability",
              "classification_aggregation",
              "predicted_label", "threshold", "status", "inference_seconds", "model_version",
              "input_shape", "output_shape", "affine_match", "official_schema"]
    temporary = output_csv.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({**record, "model_version": json.dumps(record["model_version"], sort_keys=True),
                             "input_shape": json.dumps(record["input_shape"]),
                             "output_shape": json.dumps(record["output_shape"])})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output_csv)
    atomic_json(args.output_dir / f"status_shard_{args.shard_index:03d}.json",
                {"status": "COMPLETE", "cases": len(records), "shard_index": args.shard_index,
                 "shard_count": args.shard_count, "predictions_csv": str(output_csv),
                 "official_schema": "OFFICIAL_SCHEMA_UNVERIFIED"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
