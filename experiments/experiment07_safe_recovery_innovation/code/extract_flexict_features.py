#!/usr/bin/env python3
"""Extract disk-backed full-scan FlexiCT window features one patient at a time."""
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
from scipy.ndimage import zoom
from safetensors.torch import load_file

from ctagan_core import Generator, predict_volume

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
VENDOR = EXP / "vendor/flexict"
WEIGHTS = EXP / "recovery/official_weights/flexict/FlexiCT-3D.safetensors"
STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
sys_path = str(VENDOR)
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS
from flexi_ct.models import flexi_ct_backbone_base


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(split: str) -> list[dict[str, str]]:
    with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["split"] == split and row["id"] not in {"CT202202080242", "CT202208040959"}]


def test_case_ids() -> list[str]:
    plain_dir = ROOT / "训练验证" / "test" / "plain"
    case_ids = []
    suffixes = ("_plain_0000.nii.gz", "_plain_0000.nii")
    for path in sorted(plain_dir.iterdir()):
        if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
            continue
        for suffix in suffixes:
            if path.name.endswith(suffix):
                case_ids.append(path.name[:-len(suffix)])
                break
        else:
            raise ValueError(f"unexpected NCCT filename in test/plain: {path.name}")
    return case_ids


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def build_backbone(device: torch.device):
    state = load_file(str(WEIGHTS), device="cpu")
    model = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
    backbone_state = {key[len("backbone."):]: value for key, value in state.items()
                      if key.startswith("backbone.")}
    model.load_state_dict(backbone_state, strict=True)
    del state, backbone_state
    model.patch_embed_3D.set_patch_size(16)
    model.patch_size = 16
    return model.to(device).eval()


def source_path(split: str, case_id: str) -> Path:
    return ROOT / "训练验证" / split / "plain" / f"{case_id}_plain_0000.nii.gz"


def process_case(model, device: torch.device, split: str, case_id: str,
                 generator, generator_hash: str, output: Path) -> dict:
    source = source_path(split, case_id)
    source_hash = sha256(source)
    metadata = output.with_suffix(".json")
    code_hash = sha256(Path(__file__))
    signature = {"source_sha256": source_hash, "encoder_sha256": sha256(WEIGHTS),
                 "generator_sha256": generator_hash, "preprocess_code_sha256": code_hash,
                 "split": split, "protocol": {"xy_spacing_mm": 2.0,
                 "xy_crop_mm": 256.0, "z_spacing_mm": 2.0,
                 "window_dhw": [96, 128, 128], "stride_depth": 48,
                 "full_scan_z": True, "patch_size": 16,
                 "ncct_hu_clip": [-1000, 1000], "scta_hu_clip": [-1000, 3000],
                 "delta": "(scta_hu - ncct_hu) / 2000, clipped to [-2,2]"}}
    if output.is_file() and metadata.is_file():
        try:
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            if saved.get("signature") == signature and saved.get("feature_sha256") == sha256(output):
                advise_drop_file_cache(source)
                return {"case_id": case_id, "status": "SKIPPED_VALID", "window_count": saved["window_count"]}
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    started = time.monotonic()
    original = nib.load(str(source), mmap=True)
    canonical = nib.as_closest_canonical(original)
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    source_volume = np.asarray(canonical.dataobj, dtype=np.float32)
    work_path = EXP / "runs/G5_diagnosis/work" / f"{case_id}.npy"
    prediction = predict_volume(generator, source_volume, device, work_path)

    def resample_hu(volume: np.ndarray, clip: tuple[float, float]) -> np.ndarray:
        volume = np.clip(np.asarray(volume, dtype=np.float32), *clip)
        crop_sizes = [max(1, min(size, int(round(256.0 / step))))
                      for size, step in zip(volume.shape[:2], spacing[:2])]
        starts = [(size - crop) // 2 for size, crop in zip(volume.shape[:2], crop_sizes)]
        volume = volume[starts[0]:starts[0] + crop_sizes[0],
                        starts[1]:starts[1] + crop_sizes[1], :]
        target_shape = (128, 128, max(1, int(round(volume.shape[2] * spacing[2] / 2.0))))
        return zoom(volume, tuple(target / size for target, size in zip(target_shape, volume.shape)),
                    order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)

    ncct_hu = resample_hu(source_volume, (-1000.0, 1000.0))
    scta_hu = resample_hu(prediction, (-1000.0, 3000.0))
    del prediction, source_volume
    work_path.unlink(missing_ok=True)
    delta_hu = np.clip((scta_hu - ncct_hu) / 2000.0, -2.0, 2.0)

    def normalize(volume: np.ndarray) -> np.ndarray:
        mean = float(volume.mean(dtype=np.float64))
        standard_deviation = max(float(volume.std(dtype=np.float64)), 1e-6)
        return ((volume - mean) / standard_deviation).astype(np.float32, copy=False)

    ncct_norm = normalize(ncct_hu)
    scta_norm = normalize(scta_hu)
    def domain_variant(ncct: np.ndarray, scta: np.ndarray, seed: int):
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(seed)
        ncct_aug = gaussian_filter(ncct, sigma=(0.0, 0.0, 0.65), mode="nearest")
        scta_aug = gaussian_filter(scta, sigma=(0.0, 0.0, 0.65), mode="nearest")
        gain = rng.uniform(0.94, 1.06)
        offset = rng.uniform(-60.0, 60.0)
        ncct_aug = ncct_aug * gain + offset
        scta_aug = scta_aug * gain + offset
        ncct_aug += rng.normal(0.0, 18.0, ncct_aug.shape).astype(np.float32)
        scta_aug += rng.normal(0.0, 18.0, scta_aug.shape).astype(np.float32)
        ncct_aug = np.clip(ncct_aug, -1000.0, 1000.0)
        scta_aug = np.clip(scta_aug, -1000.0, 3000.0)
        delta_aug = np.clip((scta_aug - ncct_aug) / 2000.0, -2.0, 2.0)
        return normalize(ncct_aug), normalize(scta_aug), delta_aug.astype(np.float32)

    depth = ncct_norm.shape[2]
    window_depth = 96
    starts = list(range(0, max(depth - window_depth, 0) + 1, 48))
    last_start = max(depth - window_depth, 0)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    starts = sorted(set(starts))
    variants = [(ncct_norm, scta_norm, delta_hu)]
    if split == "train":
        ncct_aug, scta_aug, delta_aug = domain_variant(
            ncct_hu, scta_hu,
            int.from_bytes(case_id.encode("utf-8"), "little") % (2**32 - 1))
        variants.append((ncct_aug, scta_aug, delta_aug))
    feature_array = []
    for ncct_variant, scta_variant, delta_variant in variants:
        window_features = []
        ncct_dhw = np.ascontiguousarray(ncct_variant.transpose(2, 1, 0))
        scta_dhw = np.ascontiguousarray(scta_variant.transpose(2, 1, 0))
        delta_dhw = np.ascontiguousarray(delta_variant.transpose(2, 1, 0))
        for start in starts:
            slices = slice(start, start + window_depth)
            def padded(value: np.ndarray, fill: float) -> np.ndarray:
                window = value[slices]
                if len(window) < window_depth:
                    window = np.pad(window, ((0, window_depth - len(window)), (0, 0), (0, 0)),
                                    mode="constant", constant_values=fill)
                return np.ascontiguousarray(window)
            ncct_window = padded(ncct_dhw, float(ncct_dhw.min()))
            scta_window = padded(scta_dhw, float(scta_dhw.min()))
            delta_window = padded(delta_dhw, 0.0)
            tensors = [torch.from_numpy(value)[None, None].to(device)
                       for value in (ncct_window, scta_window)]
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                ncct_feature = model(tensors[0], is_training=True)["x_norm_clstoken"][0].float()
                scta_feature = model(tensors[1], is_training=True)["x_norm_clstoken"][0].float()
            delta_tensor = torch.from_numpy(delta_window)[None, None]
            pooled_delta = torch_f.adaptive_avg_pool3d(delta_tensor, (4, 4, 4)).flatten()
            window_features.append(torch.cat((ncct_feature.cpu(), scta_feature.cpu(), pooled_delta)).numpy())
            del tensors, delta_tensor, ncct_feature, scta_feature, pooled_delta
        feature_array.append(np.asarray(window_features, dtype=np.float16))
    feature_array = np.asarray(feature_array, dtype=np.float16)
    atomic_npy(output, feature_array)
    record = {"status": "COMPLETE", "case_id": case_id, "split": split,
              "source_path": str(source.relative_to(ROOT)), "source_sha256": source_hash,
              "canonical_shape_xyz": list(canonical.shape), "canonical_spacing_mm": list(spacing),
              "resampled_shape_xyz": list(ncct_norm.shape), "window_starts_resampled_z": starts,
              "window_depth_mm": 192.0, "window_overlap_mm": 96.0,
              "window_count": len(starts), "feature_shape": list(feature_array.shape),
              "feature_dtype": "float16", "feature_sha256": sha256(output),
              "signature": signature, "elapsed_seconds": time.monotonic() - started}
    atomic_json(metadata, record)
    advise_drop_file_cache(source)
    del canonical, original, ncct_hu, scta_hu, ncct_norm, scta_norm, delta_hu, feature_array
    return {"case_id": case_id, "status": "COMPLETE", "window_count": len(starts),
            "elapsed_seconds": record["elapsed_seconds"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard index must be in [0, shard count)")
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = build_backbone(device)
    generator_state = torch.load(args.generator_checkpoint, map_location="cpu", weights_only=True)
    generator = Generator(1, 1).to(device)
    generator.load_state_dict(generator_state.get("generator", generator_state), strict=True)
    generator.eval()
    generator_hash = sha256(args.generator_checkpoint)
    output_dir = EXP / "runs/G5_diagnosis/features" / args.split / "ncct"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        selected = [{"id": case_id} for case_id in test_case_ids()]
    else:
        selected = rows(args.split)
    selected = selected[args.shard_index::args.shard_count]
    started = time.monotonic()
    for index, row in enumerate(selected, 1):
        result = process_case(model, device, args.split, row["id"],
                              generator, generator_hash,
                              output_dir / f"{row['id']}.npy")
        if result["status"] == "COMPLETE":
            with (output_dir / "features.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        if index % 10 == 0 or index == len(selected):
            print(f"FlexiCT features {args.split} {index}/{len(selected)} {row['id']} {time.monotonic()-started:.1f}s",
                  flush=True)
        if STOP_REQUESTED:
            atomic_json(output_dir / "stopped.json", {"status": "RESOURCE_GUARD_STOPPED",
                                                        "completed_cases": index,
                                                        "total_cases": len(selected),
                                                        "current_case": row["id"]})
            return 75
    manifest = {"status": "COMPLETE", "split": args.split, "patients": len(selected),
                "encoder_sha256": sha256(WEIGHTS), "elapsed_seconds": time.monotonic() - started,
                "generator_sha256": generator_hash, "feature_cache": str(output_dir),
                "case_ids": [row["id"] for row in selected], "class_labels_read": False,
                "shard_index": args.shard_index, "shard_count": args.shard_count}
    manifest_name = "complete.json" if args.shard_count == 1 else f"complete_shard_{args.shard_index:03d}.json"
    atomic_json(output_dir / manifest_name, manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
