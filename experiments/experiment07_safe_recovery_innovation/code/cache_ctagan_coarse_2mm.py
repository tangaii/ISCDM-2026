#!/usr/bin/env python3
"""Create a compact, resumable 2 mm CTA-GAN output cache for 3-D refinement."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, zoom

from ctagan_core import EXP, HU_HIGH, HU_LOW, Generator, predict_volume, sha256
from cohort import excluded_case_ids

PROJECT = EXP.parents[1]
CACHE = EXP / "runs/G2_madunet/cache"
OUTPUT = EXP / "runs/G4_aorta_refinement/coarse_cache"
CHECKPOINT = EXP / "runs/G1_baseline/ctagan_official_continuation/best.pt"
INFERENCE_BATCH_SIZE = 1
STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def selected_ids(split: str) -> list[str]:
    excluded = excluded_case_ids()
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in excluded)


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


def output_shape_at_spacing(shape_xyz: tuple[int, int, int], spacing_xyz: tuple[float, float, float],
                            target_spacing: float) -> tuple[int, int, int]:
    return tuple(max(1, int(round((size - 1) * spacing / target_spacing)) + 1)
                 for size, spacing in zip(shape_xyz, spacing_xyz))


def resample_volume_cpu(volume: np.ndarray, output_shape_xyz: tuple[int, int, int]) -> np.ndarray:
    factors = tuple(out_size / in_size for out_size, in_size in zip(output_shape_xyz, volume.shape))
    sigma = tuple(max(0.0, (1.0 / factor - 1.0) / 2.0) for factor in factors)
    if any(value > 0 for value in sigma):
        gaussian_filter(volume, sigma=sigma, mode="nearest", output=volume)
    sampled = zoom(volume, factors, order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)
    if sampled.shape != output_shape_xyz:
        output = np.zeros(output_shape_xyz, dtype=np.float32)
        common = tuple(slice(0, min(a, b)) for a, b in zip(sampled.shape, output_shape_xyz))
        output[common] = sampled[common]
        sampled = output
    return sampled


def resample_volume_gpu(volume: np.ndarray, output_shape_xyz: tuple[int, int, int],
                        device: torch.device) -> np.ndarray:
    import torch.nn.functional as functional

    factors = tuple(out_size / in_size for out_size, in_size in zip(output_shape_xyz, volume.shape))
    sigma_xyz = tuple(max(0.0, (1.0 / factor - 1.0) / 2.0) for factor in factors)
    volume_dhw = np.ascontiguousarray(volume.transpose(2, 1, 0), dtype=np.float32)
    tensor = torch.from_numpy(volume_dhw)[None, None].to(device)
    del volume_dhw

    for axis_xyz, sigma in enumerate(sigma_xyz):
        if sigma <= 0:
            continue
        radius = int(4.0 * sigma + 0.5)
        offsets = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel_values = np.exp(-0.5 * np.square(offsets / sigma))
        kernel_values /= kernel_values.sum()
        kernel = torch.as_tensor(kernel_values.astype(np.float32), device=device)
        axis_dhw = 2 - axis_xyz
        if axis_dhw == 2:
            padding = (radius, radius, 0, 0, 0, 0)
            weight = kernel.reshape(1, 1, 1, 1, -1)
        elif axis_dhw == 1:
            padding = (0, 0, radius, radius, 0, 0)
            weight = kernel.reshape(1, 1, 1, -1, 1)
        else:
            padding = (0, 0, 0, 0, radius, radius)
            weight = kernel.reshape(1, 1, -1, 1, 1)
        tensor = functional.pad(tensor, padding, mode="replicate")
        tensor = functional.conv3d(tensor, weight)

    output_dhw = tuple(int(value) for value in output_shape_xyz[::-1])
    if tuple(tensor.shape[-3:]) != output_dhw:
        tensor = functional.interpolate(tensor, size=output_dhw, mode="trilinear", align_corners=True)
    sampled_xyz = tensor[0, 0].float().cpu().numpy().transpose(2, 1, 0)
    del tensor
    return np.asarray(sampled_xyz, dtype=np.float32)


def build_case(model: Generator, device: torch.device, split: str, case_id: str,
               checkpoint_sha: str) -> dict:
    source_path = PROJECT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"
    cache_path = CACHE / split / f"{case_id}.npy"
    cache_meta_path = cache_path.with_suffix(".json")
    output_path = OUTPUT / split / f"{case_id}.npy"
    metadata_path = output_path.with_suffix(".json")
    cache_meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
    source_sha = sha256(source_path)
    cache_sha = sha256(cache_path)
    if metadata_path.is_file() and output_path.is_file():
        try:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (saved.get("checkpoint_sha256") == checkpoint_sha and
                    saved.get("source_sha256") == source_sha and
                    saved.get("mADUNet_cache_sha256") == cache_sha and
                    saved.get("output_sha256") == sha256(output_path)):
                advise_drop_file_cache(source_path)
                advise_drop_file_cache(cache_path)
                advise_drop_file_cache(output_path)
                return saved
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    started = time.monotonic()
    original = nib.load(str(source_path), mmap=True)
    canonical = nib.as_closest_canonical(original)
    source = canonical.get_fdata(dtype=np.float32, caching="unchanged")
    source = np.asarray(source, dtype=np.float32)
    if source.ndim != 3 or not np.isfinite(source).all():
        raise ValueError(f"invalid input volume for {case_id}")
    work_path = output_path.with_name(f".{case_id}.{os.getpid()}.native.npy")
    prediction = predict_volume(model, source, device, work_path,
                                inference_batch_size=INFERENCE_BATCH_SIZE)
    prediction_hu = np.array(prediction, dtype=np.float32, copy=True)
    if isinstance(prediction, np.memmap):
        prediction._mmap.close()
    del prediction
    np.clip(prediction_hu, -1000.0, 3000.0, out=prediction_hu)
    prediction_hu -= -1000.0
    prediction_hu /= 4000.0

    target_shape_xyz = tuple(int(v) for v in cache_meta["output_shape_dhw"][::-1])
    target_affine = np.asarray(cache_meta["resampled_affine_ras"], dtype=np.float64)
    source_spacing_xyz = tuple(float(v) for v in canonical.header.get_zooms()[:3])
    expected_shape = output_shape_at_spacing(tuple(int(v) for v in canonical.shape), source_spacing_xyz, 2.0)
    if target_shape_xyz != expected_shape:
        raise ValueError(f"preprocessing grid differs for {split}/{case_id}")
    sampled = resample_volume_gpu(prediction_hu, target_shape_xyz, device)
    sampled_dhw = np.ascontiguousarray(sampled.transpose(2, 1, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.npy")
    mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=sampled_dhw.shape)
    mapped[:] = sampled_dhw
    mapped.flush()
    del mapped
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, output_path)
    native_path = Path(work_path)
    advise_drop_file_cache(native_path)
    native_path.unlink(missing_ok=True)
    output_sha = sha256(output_path)
    output_bytes = output_path.stat().st_size
    output_shape = list(sampled_dhw.shape)
    del source, prediction_hu, sampled, sampled_dhw, canonical, original
    gc.collect()
    advise_drop_file_cache(source_path)
    advise_drop_file_cache(cache_path)
    advise_drop_file_cache(output_path)
    record = {
        "status": "COMPLETE", "split": split, "case_id": case_id,
        "source": "CTA-GAN sCTA generated from NCCT only",
        "model_input_has_true_CTA": False,
        "checkpoint_path": str(CHECKPOINT.relative_to(EXP)),
        "checkpoint_sha256": checkpoint_sha,
        "source_sha256": source_sha,
        "mADUNet_cache_sha256": cache_sha,
        "preprocess_version": "madunet_2mm_antialias_ras_v2",
        "resample_backend": "torch_ppu_equivalent_v1",
        "inference_batch_size": INFERENCE_BATCH_SIZE,
        "normalization": "clip HU to [-1000,3000], then (HU+1000)/4000",
        "output_path": str(output_path.relative_to(EXP)),
        "output_shape_dhw": output_shape,
        "output_affine_ras": target_affine.tolist(),
        "output_sha256": output_sha, "output_bytes": output_bytes,
        "elapsed_seconds": time.monotonic() - started,
    }
    atomic_json(metadata_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val"), action="append")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    checkpoint_sha = sha256(CHECKPOINT)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = Generator(1, 1).to(device)
    model.load_state_dict(state.get("generator", state.get("state_dict", state)), strict=True)
    model.eval()
    counts = {}
    for split in args.split or ["train", "val"]:
        case_ids = selected_ids(split)
        completed = 0
        for index, case_id in enumerate(case_ids, 1):
            if STOP_REQUESTED:
                break
            record = build_case(model, device, split, case_id, checkpoint_sha)
            completed += 1
            print(json.dumps({"split": split, "progress": f"{index}/{len(case_ids)}",
                              "case_id": case_id, "status": record["status"],
                              "elapsed_seconds": record.get("elapsed_seconds")}, ensure_ascii=False), flush=True)
            atomic_json(OUTPUT / split / "progress.json", {
                "epoch_or_step": f"case={index}/{len(case_ids)}:{case_id}",
                "checkpoint_path": str(CHECKPOINT),
            })
        counts[split] = {"completed": completed, "expected": len(case_ids),
                         "status": "COMPLETE" if completed == len(case_ids) else "PARTIAL"}
        atomic_json(OUTPUT / split / "summary.json", {
            "status": counts[split]["status"], "checkpoint_sha256": checkpoint_sha,
            "split": split, "completed_cases": completed, "expected_cases": len(case_ids),
            "cache_root": str(OUTPUT / split),
            "resample_backend_for_new_cases": "torch_ppu_equivalent_v1",
            "existing_cases_preserved": True,
        })
        if STOP_REQUESTED:
            break
    status = "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else "COMPLETE"
    print(json.dumps({"status": status, "splits": counts,
                      "checkpoint_sha256": checkpoint_sha}, ensure_ascii=False), flush=True)
    return 75 if STOP_REQUESTED else (0 if all(x["status"] == "COMPLETE" for x in counts.values()) else 1)


if __name__ == "__main__":
    raise SystemExit(main())
