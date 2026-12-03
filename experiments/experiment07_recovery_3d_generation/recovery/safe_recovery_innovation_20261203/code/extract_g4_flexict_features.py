#!/usr/bin/env python3
"""Extract matched FlexiCT features from G4-refined CTA, one patient at a time."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as torch_f
from scipy.ndimage import gaussian_filter, zoom
from safetensors.torch import load_file
from cohort import excluded_case_ids

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PROJECT = EXP.parents[1]
VENDOR = EXP / "vendor/flexict"
G2_CACHE = EXP / "runs/G2_madunet/cache"
G4_CACHE = EXP / "runs/G4_aorta_refinement/coarse_cache"
FEATURE_ROOT = EXP / "runs/G5_diagnosis/features_g4"
ENCODER_WEIGHTS = EXP / "recovery/official_weights/flexict/FlexiCT-3D.safetensors"
G1_CHECKPOINT = EXP / "runs/G1_baseline/ctagan_official_continuation/best.pt"
G4_CHECKPOINT = EXP / "runs/G4_aorta_refinement/refiner_ctagan/best.pt"
HU_MIN, HU_MAX = -1000.0, 3000.0
STOP_REQUESTED = False

import sys

for entry in (str(HERE), str(VENDOR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS
from flexi_ct.models import flexi_ct_backbone_base
from g4_refinement import AortaResidualRefiner, predict_volume as predict_refined_volume


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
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
    excluded = excluded_case_ids()
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in excluded)


def load_models(device: torch.device, refiner_checkpoint: Path = G4_CHECKPOINT):
    encoder_state = load_file(str(ENCODER_WEIGHTS), device="cpu")
    encoder = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
    encoder.load_state_dict({key[len("backbone."):]: value for key, value in encoder_state.items()
                             if key.startswith("backbone.")}, strict=True)
    del encoder_state
    encoder.patch_embed_3D.set_patch_size(16)
    encoder.patch_size = 16
    encoder.to(device).eval()

    checkpoint = torch.load(refiner_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["signature"]["generator_checkpoint_sha256"] != sha256(G1_CHECKPOINT):
        raise ValueError("G4 checkpoint does not match the pinned CTA-GAN coarse generator")
    refiner = AortaResidualRefiner().to(device)
    refiner.load_state_dict(checkpoint["model"], strict=True)
    refiner.eval()
    return encoder, refiner, checkpoint["signature"]


def resample_flexict(volume_xyz: np.ndarray, spacing_xyz: tuple[float, float, float],
                     clip: tuple[float, float]) -> np.ndarray:
    volume = np.clip(np.asarray(volume_xyz, dtype=np.float32), *clip)
    crop_sizes = [max(1, min(size, int(round(256.0 / step))))
                  for size, step in zip(volume.shape[:2], spacing_xyz[:2])]
    starts = [(size - crop) // 2 for size, crop in zip(volume.shape[:2], crop_sizes)]
    volume = volume[starts[0]:starts[0] + crop_sizes[0],
                    starts[1]:starts[1] + crop_sizes[1], :]
    target_shape = (128, 128, max(1, int(round(volume.shape[2] * spacing_xyz[2] / 2.0))))
    return zoom(volume, tuple(target / size for target, size in zip(target_shape, volume.shape)),
                order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)


def normalize(volume: np.ndarray) -> np.ndarray:
    mean = float(volume.mean(dtype=np.float64))
    deviation = max(float(volume.std(dtype=np.float64)), 1e-6)
    return ((volume - mean) / deviation).astype(np.float32, copy=False)


def domain_variant(ncct_hu: np.ndarray, scta_hu: np.ndarray, case_id: str):
    seed = int.from_bytes(case_id.encode("utf-8"), "little") % (2**32 - 1)
    rng = np.random.default_rng(seed)
    ncct = gaussian_filter(ncct_hu, sigma=(0.0, 0.0, 0.65), mode="nearest")
    scta = gaussian_filter(scta_hu, sigma=(0.0, 0.0, 0.65), mode="nearest")
    gain = rng.uniform(0.94, 1.06)
    offset = rng.uniform(-60.0, 60.0)
    ncct = np.clip(ncct * gain + offset + rng.normal(0.0, 18.0, ncct.shape), -1000.0, 1000.0)
    scta = np.clip(scta * gain + offset + rng.normal(0.0, 18.0, scta.shape), -1000.0, 3000.0)
    return ncct.astype(np.float32), scta.astype(np.float32)


@torch.inference_mode()
def extract_window_features(encoder, device: torch.device,
                            ncct_hu: np.ndarray, scta_hu: np.ndarray) -> np.ndarray:
    ncct_norm = normalize(ncct_hu).transpose(2, 1, 0)
    scta_norm = normalize(scta_hu).transpose(2, 1, 0)
    delta = np.clip((scta_hu - ncct_hu) / 2000.0, -2.0, 2.0).transpose(2, 1, 0)
    depth = ncct_norm.shape[0]
    starts = list(range(0, max(depth - 96, 0) + 1, 48))
    last_start = max(depth - 96, 0)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    starts = sorted(set(starts))
    records = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for start in starts:
        stop = min(start + 96, depth)

        def window(volume: np.ndarray, fill: float) -> np.ndarray:
            selected = volume[start:stop]
            if len(selected) < 96:
                selected = np.pad(selected, ((0, 96 - len(selected)), (0, 0), (0, 0)),
                                  mode="constant", constant_values=fill)
            return np.ascontiguousarray(selected)

        ncct_window = window(ncct_norm, float(ncct_norm.min()))
        scta_window = window(scta_norm, float(scta_norm.min()))
        delta_window = window(delta, 0.0)
        tensors = [torch.from_numpy(value)[None, None].to(device)
                   for value in (ncct_window, scta_window)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ncct_feature = encoder(tensors[0], is_training=True)["x_norm_clstoken"][0].float()
            scta_feature = encoder(tensors[1], is_training=True)["x_norm_clstoken"][0].float()
        delta_tensor = torch.from_numpy(delta_window)[None, None]
        delta_pool = torch_f.adaptive_avg_pool3d(delta_tensor, (4, 4, 4)).flatten()
        records.append(torch.cat((ncct_feature.cpu(), scta_feature.cpu(), delta_pool)).numpy())
        del tensors, delta_tensor, delta_pool, ncct_feature, scta_feature
    return np.asarray(records, dtype=np.float16)


def process_case(encoder, refiner, device: torch.device, split: str, case_id: str,
                 generator_hash: str, refiner_hash: str, encoder_hash: str,
                 output: Path) -> dict:
    cache_path = G2_CACHE / split / f"{case_id}.npy"
    coarse_path = G4_CACHE / split / f"{case_id}.npy"
    cache_meta_path = cache_path.with_suffix(".json")
    coarse_meta_path = coarse_path.with_suffix(".json")
    metadata_path = output.with_suffix(".json")
    if not all(path.is_file() for path in (cache_path, coarse_path, cache_meta_path, coarse_meta_path)):
        raise FileNotFoundError(f"missing matched NCCT or G4 coarse cache for {split}/{case_id}")
    cache_meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
    coarse_meta = json.loads(coarse_meta_path.read_text(encoding="utf-8"))
    code_hash = sha256(Path(__file__))
    signature = {
        "split": split, "case_id": case_id,
        "ncct_cache_sha256": sha256(cache_path),
        "coarse_scta_cache_sha256": sha256(coarse_path),
        "generator_sha256": generator_hash,
        "refiner_sha256": refiner_hash,
        "encoder_sha256": encoder_hash,
        "preprocess_code_sha256": code_hash,
        "grid_affine_ras": cache_meta["resampled_affine_ras"],
        "grid_spacing_xyz_mm": cache_meta["resampled_spacing_mm"],
        "protocol": {"xy_crop_mm": 256.0, "xy_size": 128, "z_spacing_mm": 2.0,
                     "window_dhw": [96, 128, 128], "stride_depth": 48,
                     "ncct_hu_clip": [-1000.0, 1000.0], "scta_hu_clip": [-1000.0, 3000.0],
                     "delta": "(scta_hu - ncct_hu) / 2000, clipped to [-2,2]",
                     "ncct_reference_channel_read": False},
    }
    if output.is_file() and metadata_path.is_file():
        try:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved.get("signature") == signature and saved.get("feature_sha256") == sha256(output):
                return {"case_id": case_id, "status": "SKIPPED_VALID",
                        "window_count": saved["window_count"]}
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    started = time.monotonic()
    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    coarse = np.load(coarse_path, mmap_mode="r", allow_pickle=False)
    ncct_norm_dhw = np.array(cache[0], dtype=np.float32, copy=True)
    coarse_norm_dhw = np.array(coarse, dtype=np.float32, copy=True)
    del cache, coarse
    if ncct_norm_dhw.shape != coarse_norm_dhw.shape:
        raise ValueError(f"matched G4 cache shape mismatch for {case_id}")
    prediction_norm_dhw = predict_refined_volume(refiner, ncct_norm_dhw, coarse_norm_dhw, device)
    spacing_xyz = tuple(float(value) for value in cache_meta["resampled_spacing_mm"])
    ncct_grid_xyz = ncct_norm_dhw.transpose(2, 1, 0) * (HU_MAX - HU_MIN) + HU_MIN
    scta_grid_xyz = prediction_norm_dhw.transpose(2, 1, 0) * (HU_MAX - HU_MIN) + HU_MIN
    ncct_grid_xyz = resample_flexict(ncct_grid_xyz, spacing_xyz, (-1000.0, 1000.0))
    scta_grid_xyz = resample_flexict(scta_grid_xyz, spacing_xyz, (-1000.0, 3000.0))
    variants = [(ncct_grid_xyz, scta_grid_xyz)]
    if split == "train":
        variants.append(domain_variant(ncct_grid_xyz, scta_grid_xyz, case_id))
    feature_array = np.asarray([
        extract_window_features(encoder, device, ncct_variant, scta_variant)
        for ncct_variant, scta_variant in variants
    ], dtype=np.float16)
    atomic_npy(output, feature_array)
    record = {
        "status": "COMPLETE", "case_id": case_id, "split": split,
        "feature_shape": list(feature_array.shape), "feature_dtype": "float16",
        "window_count": int(feature_array.shape[1]), "feature_sha256": sha256(output),
        "signature": signature,
        "elapsed_seconds": time.monotonic() - started,
        "class_labels_read": False,
        "true_cta_or_reference_roi_read": False,
        "g4_cache_signature": coarse_meta.get("preprocess_version"),
    }
    atomic_json(metadata_path, record)
    del ncct_norm_dhw, coarse_norm_dhw, prediction_norm_dhw
    del ncct_grid_xyz, scta_grid_xyz, variants, feature_array
    advise_drop_file_cache(cache_path)
    advise_drop_file_cache(coarse_path)
    return {"case_id": case_id, "status": "COMPLETE", "window_count": record["window_count"],
            "elapsed_seconds": record["elapsed_seconds"]}


def main() -> int:
    global G4_CACHE
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature-root", type=Path, default=FEATURE_ROOT)
    parser.add_argument("--refiner-checkpoint", type=Path, default=G4_CHECKPOINT)
    parser.add_argument("--coarse-cache-root", type=Path, default=G4_CACHE)
    parser.add_argument("--progress-path", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    G4_CACHE = args.coarse_cache_root
    if not all(path.is_file() for path in (ENCODER_WEIGHTS, G1_CHECKPOINT, args.refiner_checkpoint)):
        raise FileNotFoundError("FlexiCT, CTA-GAN or G4 refiner checkpoint is missing")
    generator_hash = sha256(G1_CHECKPOINT)
    refiner_hash = sha256(args.refiner_checkpoint)
    encoder_hash = sha256(ENCODER_WEIGHTS)
    encoder, refiner, _ = load_models(device, args.refiner_checkpoint)
    case_ids = selected_ids(args.split)
    output_dir = args.feature_root.resolve() / args.split / "ncct"
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.progress_path or output_dir / "progress.json"
    started = time.monotonic()
    atomic_json(progress_path, {
        "status": "FEATURES_IN_PROGRESS",
        "split": args.split,
        "epoch_or_step": f"features_{args.split}=0/{len(case_ids)}",
        "completed_cases": 0,
        "expected_cases": len(case_ids),
        "g4_refiner_checkpoint_sha256": refiner_hash,
    })
    for index, case_id in enumerate(case_ids, 1):
        if STOP_REQUESTED:
            atomic_json(progress_path, {
                "status": "RESOURCE_GUARD_STOPPED", "completed_cases": index - 1,
                "expected_cases": len(case_ids), "last_case": case_id,
                "epoch_or_step": f"features_{args.split}={index - 1}/{len(case_ids)}",
            })
            return 75
        result = process_case(encoder, refiner, device, args.split, case_id,
                              generator_hash, refiner_hash, encoder_hash,
                              output_dir / f"{case_id}.npy")
        if index % 10 == 0 or index == len(case_ids):
            print(json.dumps({"split": args.split, "progress": f"{index}/{len(case_ids)}",
                              **result, "elapsed_seconds": time.monotonic() - started},
                             ensure_ascii=False), flush=True)
        atomic_json(progress_path, {
            "status": "FEATURES_IN_PROGRESS",
            "epoch_or_step": f"case={index}/{len(case_ids)}:{case_id}",
            "completed_cases": index,
            "expected_cases": len(case_ids),
            "g4_refiner_checkpoint_sha256": refiner_hash,
        })

    manifest = {
        "status": "COMPLETE", "split": args.split, "patients": len(case_ids),
        "generator_sha256": generator_hash, "refiner_sha256": refiner_hash,
        "encoder_sha256": encoder_hash,
        "case_ids": case_ids, "class_labels_read": False,
        "true_cta_or_reference_roi_read": False,
        "elapsed_seconds": time.monotonic() - started,
        "feature_cache": str(output_dir),
    }
    atomic_json(output_dir / "complete.json", manifest)
    atomic_json(progress_path, {
        "status": "COMPLETE",
        "epoch_or_step": f"features_{args.split}={len(case_ids)}/{len(case_ids)}",
        "completed_cases": len(case_ids),
        "expected_cases": len(case_ids),
        "g4_refiner_checkpoint_sha256": refiner_hash,
    })
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
