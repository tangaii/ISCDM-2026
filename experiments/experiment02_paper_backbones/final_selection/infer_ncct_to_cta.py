#!/usr/bin/env python3
"""NCCT-only inference for the selected CTA-GAN plus FlexiCT system.

The generator and classifier are loaded from their formal experiment
checkpoints.  The real CTA path is never resolved by this entry point.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


EXP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXP_DIR.parents[1]
G1_DIR = EXP_DIR / "G1_CTA_GAN"
G2_DIR = EXP_DIR / "G2_FlexiCT"
COMMON_DIR = EXP_DIR / "common"
sys.path.insert(0, str(G1_DIR / "source"))
sys.path.insert(0, str(G2_DIR / "source"))
sys.path.insert(0, str(G2_DIR))
sys.path.insert(0, str(COMMON_DIR))

from Model.HdGan import Generator  # noqa: E402
from data import save_canonical_prediction  # noqa: E402
from flexi_ct import Flexi_CT_3D  # noqa: E402
from train_dissection import FlexiDissectionClassifier, preprocess_ncct  # noqa: E402


HU_LOW = -1024.0
HU_HIGH = 3071.0


def normalize(volume: np.ndarray) -> np.ndarray:
    return np.clip((volume.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(volume: np.ndarray) -> np.ndarray:
    return (np.clip(volume, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def load_generator(checkpoint: Path, device: torch.device) -> Generator:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Generator(1, 1).to(device)
    model.load_state_dict(state["generator"], strict=True)
    model.eval()
    return model


def predict_cta(generator: torch.nn.Module, volume_xyz: np.ndarray, device: torch.device, batch_size: int, image_size: int) -> np.ndarray:
    planes = []
    for z in range(volume_xyz.shape[2]):
        plane = torch.from_numpy(np.ascontiguousarray(normalize(volume_xyz[:, :, z]))).unsqueeze(0).unsqueeze(0)
        if plane.shape[-2:] != (image_size, image_size):
            plane = F.interpolate(plane, size=(image_size, image_size), mode="bilinear", align_corners=False)
        planes.append(plane)
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(planes), batch_size):
            batch = torch.cat(planes[start:start + batch_size], dim=0).to(device)
            prediction = generator(batch).float().cpu()
            if prediction.shape[-2:] != volume_xyz.shape[:2]:
                prediction = F.interpolate(prediction, size=volume_xyz.shape[:2], mode="bilinear", align_corners=False)
            outputs.append(prediction[:, 0].numpy())
    return denormalize(np.transpose(np.concatenate(outputs, axis=0), (1, 2, 0)))


def load_classifier(checkpoint: Path, official_checkpoint: Path, device: torch.device) -> FlexiDissectionClassifier:
    backbone = Flexi_CT_3D(checkpoint_path=str(official_checkpoint), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    model = FlexiDissectionClassifier(backbone).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model


def predict_probability(model: torch.nn.Module, ncct_path: Path, device: torch.device) -> tuple[float, dict[str, object]]:
    volume, info = preprocess_ncct(ncct_path)
    tensor = torch.from_numpy(np.ascontiguousarray(volume.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(tensor)
        else:
            logit = model(tensor)
    probability = float(torch.sigmoid(logit.float()).cpu().item())
    return probability, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncct", type=Path, required=True)
    parser.add_argument("--out-cta", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--generator-checkpoint", type=Path, default=G1_DIR / "formal_run/checkpoints/best.pt")
    parser.add_argument("--classifier-checkpoint", type=Path, default=G2_DIR / "checkpoints/G2_FlexiCT3D_seed0_best.pt")
    parser.add_argument("--official-classifier-checkpoint", type=Path, default=G2_DIR / "weights/FlexiCT-3D.pth")
    args = parser.parse_args()

    if not args.ncct.is_file():
        raise FileNotFoundError(args.ncct)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    reference = nib.load(str(args.ncct))
    canonical = nib.as_closest_canonical(reference)
    volume_xyz = np.asarray(canonical.dataobj, dtype=np.float32)
    if volume_xyz.ndim != 3 or not np.isfinite(volume_xyz).all():
        raise ValueError("NCCT must be a finite 3-D NIfTI volume")

    generator = load_generator(args.generator_checkpoint, device)
    prediction = predict_cta(generator, volume_xyz, device, max(1, args.batch_size), args.image_size)
    if not np.isfinite(prediction).all():
        raise ValueError("synthetic CTA contains non-finite values")
    if prediction.shape != volume_xyz.shape:
        raise ValueError(f"synthetic CTA shape {prediction.shape} != canonical NCCT shape {volume_xyz.shape}")
    save_canonical_prediction(reference, prediction, args.out_cta)

    classifier = load_classifier(args.classifier_checkpoint, args.official_classifier_checkpoint, device)
    probability, preprocess_info = predict_probability(classifier, args.ncct, device)
    output_image = nib.load(str(args.out_cta))
    payload = {
        "status": "COMPLETE",
        "input_contract": "single NCCT NIfTI only; no CTA path is read",
        "ncct": str(args.ncct),
        "synthetic_cta": str(args.out_cta),
        "dissection_probability": probability,
        "cta_finite": bool(np.isfinite(np.asarray(output_image.dataobj)).all()),
        "cta_hu_min_max": [float(np.asarray(output_image.dataobj).min()), float(np.asarray(output_image.dataobj).max())],
        "input_shape": [int(x) for x in reference.shape[:3]],
        "output_shape": [int(x) for x in output_image.shape[:3]],
        "affine_equal": bool(np.allclose(reference.affine, output_image.affine, atol=1e-5)),
        "orientation_codes": list(nib.aff2axcodes(reference.affine)),
        "generator_checkpoint": str(args.generator_checkpoint),
        "classifier_checkpoint": str(args.classifier_checkpoint),
        "device": str(device),
        "classifier_preprocess": preprocess_info,
    }
    out_json = args.out_json or args.out_cta.with_suffix(args.out_cta.suffix + ".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
