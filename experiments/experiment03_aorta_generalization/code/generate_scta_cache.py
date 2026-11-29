#!/usr/bin/env python3
"""Generate fixed-shape sCTA caches from one selected CTA-GAN checkpoint.

Only NCCT files are read by this script. The caches are temporary training
artifacts and contain preprocessed synthetic CTA volumes, never real CTA.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
VENDOR_DIR = CODE_DIR / "vendor_ctagan"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from Model.HdGan import Generator  # noqa: E402
from common_utils import TARGET_SHAPE_DHW, GEN_CLIP_HU, crop_or_pad_center, physical_device_record, write_json  # noqa: E402
from scipy.ndimage import zoom  # noqa: E402

HU_LOW = -1024.0
HU_HIGH = 3071.0


def normalize(volume: np.ndarray) -> np.ndarray:
    return np.clip((volume.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(volume: np.ndarray) -> np.ndarray:
    return (np.clip(volume, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def preprocess_scta(volume_xyz: np.ndarray, spacing_xyz: tuple[float, float, float]) -> np.ndarray:
    """Use the FlexiCT target shape with a CTA-preserving HU window."""
    volume_xyz = np.clip(np.asarray(volume_xyz, dtype=np.float32), *GEN_CLIP_HU)
    factors = tuple(float(spacing) / 1.5 for spacing in spacing_xyz)
    native_target_xyz = tuple(
        max(1, int(round(target * 1.5 / spacing)))
        for target, spacing in zip((TARGET_SHAPE_DHW[2], TARGET_SHAPE_DHW[1], TARGET_SHAPE_DHW[0]), spacing_xyz)
    )
    slices = []
    for current, wanted in zip(volume_xyz.shape, native_target_xyz):
        start = max((current - wanted) // 2, 0)
        slices.append(slice(start, start + min(current, wanted)))
    volume_xyz = volume_xyz[tuple(slices)]
    if not all(abs(factor - 1.0) < 1e-3 for factor in factors):
        volume_xyz = zoom(volume_xyz, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    mean = float(volume_dhw.mean(dtype=np.float64))
    std = float(volume_dhw.std(dtype=np.float64))
    volume_dhw = (volume_dhw - mean) / max(std, 1e-6)
    volume_dhw = crop_or_pad_center(volume_dhw, TARGET_SHAPE_DHW)
    return np.nan_to_num(volume_dhw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


@torch.inference_mode()
def predict_volume(generator: torch.nn.Module, volume_xyz: np.ndarray, device: torch.device, batch_size: int, image_size: int, amp: bool) -> np.ndarray:
    planes = []
    for z in range(volume_xyz.shape[2]):
        plane = torch.from_numpy(np.ascontiguousarray(normalize(volume_xyz[:, :, z])))[None, None]
        if plane.shape[-2:] != (image_size, image_size):
            plane = F.interpolate(plane, size=(image_size, image_size), mode="bilinear", align_corners=False)
        planes.append(plane)
    outputs = []
    for start in range(0, len(planes), batch_size):
        batch = torch.cat(planes[start:start + batch_size], dim=0).to(device, non_blocking=True)
        context = torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.autocast("cpu", enabled=False)
        with context:
            prediction = generator(batch).float().cpu()
        if prediction.shape[-2:] != volume_xyz.shape[:2]:
            prediction = F.interpolate(prediction, size=volume_xyz.shape[:2], mode="bilinear", align_corners=False)
        outputs.append(prediction[:, 0].numpy())
    return denormalize(np.transpose(np.concatenate(outputs, axis=0), (1, 2, 0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    state = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    generator = Generator(1, 1).to(device)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()
    out_dir = EXP_DIR / "cache" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    run_info = {
        "status": "RUNNING",
        "name": args.name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": state.get("epoch"),
        "device": physical_device_record(device),
        "amp": amp,
        "preprocessing": "canonical RAS, generator HU normalization [-1024,3071], output clip [-1000,3000], resample target spacing 1.5 mm, z-score, center crop/pad to (224,160,160)",
        "source_contract": "NCCT only, no real CTA or labels read by the generator path",
    }
    write_json(out_dir / "config.json", run_info)
    started = time.time()
    for split in ("train", "val"):
        rows = table[table["split"].eq(split)].copy().reset_index(drop=True)
        cache_path = out_dir / f"scta_{split}.npy"
        metadata_path = out_dir / f"scta_{split}.json"
        array = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float16, shape=(len(rows), 1, *TARGET_SHAPE_DHW))
        ids = []
        for index, row in rows.iterrows():
            image = nib.as_closest_canonical(nib.load(str(PROJECT_ROOT / "训练验证" / split / "plain" / f"{row['id']}_plain_0000.nii.gz"), mmap=True))
            source = np.asarray(image.dataobj, dtype=np.float32)
            prediction = predict_volume(generator, source, device, max(1, args.batch_size), args.image_size, amp)
            array[index, 0] = preprocess_scta(prediction, tuple(float(x) for x in image.header.get_zooms()[:3]))
            ids.append(str(row["id"]))
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(rows):
                print(f"{args.name} {split} {index + 1}/{len(rows)}", flush=True)
        array.flush()
        write_json(metadata_path, {"ids": ids, "shape": list(array.shape), "dtype": "float16", "split": split})
    run_info["status"] = "COMPLETE"
    run_info["elapsed_sec"] = time.time() - started
    write_json(out_dir / "config.json", run_info)
    print(json.dumps(run_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
