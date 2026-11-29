#!/usr/bin/env python3
"""Single NCCT inference for the Experiment 03 candidate system."""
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
CODE_DIR = EXP_DIR / "code"
sys.path.insert(0, str(CODE_DIR / "vendor_ctagan"))
sys.path.insert(0, str(CODE_DIR / "vendor_flexict"))
sys.path.insert(0, str(CODE_DIR))

from Model.HdGan import Generator  # noqa: E402
from common_utils import preprocess_ncct  # noqa: E402
from flexict_cv import OFFICIAL_CHECKPOINT, FlexiDissectionClassifier  # noqa: E402

HU_LOW = -1024.0
HU_HIGH = 3071.0
DEFAULT_GENERATOR = EXP_DIR / "runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt"
DEFAULT_CLASSIFIER = PROJECT_ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt"


def normalize(volume: np.ndarray) -> np.ndarray:
    return np.clip((volume.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(volume: np.ndarray) -> np.ndarray:
    return (np.clip(volume, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def save_canonical_prediction(reference: nib.Nifti1Image, prediction: np.ndarray, output_path: Path) -> None:
    canonical = nib.as_closest_canonical(reference)
    if prediction.shape != canonical.shape:
        raise ValueError(f"prediction shape {prediction.shape} != canonical input {canonical.shape}")
    original_ornt = nib.orientations.io_orientation(reference.affine)
    canonical_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    to_original = nib.orientations.ornt_transform(canonical_ornt, original_ornt)
    restored = nib.orientations.apply_orientation(prediction, to_original)
    if restored.shape != reference.shape:
        raise ValueError(f"restored shape {restored.shape} != original input {reference.shape}")
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    output = nib.Nifti1Image(restored.astype(np.float32), reference.affine, header)
    output.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    output.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(output_path))


def load_generator(checkpoint: Path, device: torch.device) -> Generator:
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model = Generator(1, 1).to(device)
    model.load_state_dict(state["generator"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_cta(generator: Generator, volume_xyz: np.ndarray, device: torch.device, batch_size: int, image_size: int) -> np.ndarray:
    planes = []
    for z in range(volume_xyz.shape[2]):
        plane = torch.from_numpy(np.ascontiguousarray(normalize(volume_xyz[:, :, z])))[None, None]
        if plane.shape[-2:] != (image_size, image_size):
            plane = F.interpolate(plane, size=(image_size, image_size), mode="bilinear", align_corners=False)
        planes.append(plane)
    predictions = []
    for start in range(0, len(planes), max(1, batch_size)):
        batch = torch.cat(planes[start:start + batch_size], dim=0).to(device)
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = generator(batch).float()
        else:
            output = generator(batch).float()
        if output.shape[-2:] != volume_xyz.shape[:2]:
            output = F.interpolate(output, size=volume_xyz.shape[:2], mode="bilinear", align_corners=False)
        predictions.append(output[:, 0].cpu().numpy())
    return denormalize(np.transpose(np.concatenate(predictions, axis=0), (1, 2, 0)))


def load_classifier(checkpoint: Path, device: torch.device) -> FlexiDissectionClassifier:
    backbone = __import__("flexi_ct", fromlist=["Flexi_CT_3D"]).Flexi_CT_3D(checkpoint_path=str(OFFICIAL_CHECKPOINT), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    model = FlexiDissectionClassifier(backbone).to(device)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model


def predict_probability(model: FlexiDissectionClassifier, ncct_path: Path, device: torch.device) -> tuple[float, dict]:
    volume, info = preprocess_ncct(ncct_path)
    tensor = torch.from_numpy(np.ascontiguousarray(volume.astype(np.float32)))[None, None].to(device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tensor)
    else:
        logits = model(tensor)
    return float(torch.sigmoid(logits.float()).cpu().item()), info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncct", type=Path, required=True)
    parser.add_argument("--out-cta", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--generator-checkpoint", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--classifier-checkpoint", type=Path, default=DEFAULT_CLASSIFIER)
    args = parser.parse_args()
    if not args.ncct.is_file():
        raise FileNotFoundError(args.ncct)
    if not args.generator_checkpoint.is_file():
        raise FileNotFoundError(args.generator_checkpoint)
    if not args.classifier_checkpoint.is_file():
        raise FileNotFoundError(args.classifier_checkpoint)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    reference = nib.load(str(args.ncct))
    canonical = nib.as_closest_canonical(reference)
    volume_xyz = np.asarray(canonical.dataobj, dtype=np.float32)
    if volume_xyz.ndim != 3 or not np.isfinite(volume_xyz).all():
        raise ValueError("NCCT must be a finite 3-D NIfTI volume")
    generator = load_generator(args.generator_checkpoint, device)
    prediction = predict_cta(generator, volume_xyz, device, args.batch_size, args.image_size)
    if not np.isfinite(prediction).all():
        raise ValueError("synthetic CTA contains non-finite values")
    save_canonical_prediction(reference, prediction, args.out_cta)
    classifier = load_classifier(args.classifier_checkpoint, device)
    probability, preprocess_info = predict_probability(classifier, args.ncct, device)
    output_image = nib.load(str(args.out_cta))
    output_values = np.asarray(output_image.dataobj, dtype=np.float32)
    payload = {
        "status": "COMPLETE",
        "input_contract": "single NCCT NIfTI only, without CTA or label input",
        "ncct": str(args.ncct),
        "synthetic_cta": str(args.out_cta),
        "dissection_probability": probability,
        "binary_prediction_threshold_0_5": int(probability >= 0.5),
        "cta_finite": bool(np.isfinite(output_values).all()),
        "cta_hu_min_max": [float(output_values.min()), float(output_values.max())],
        "input_shape": [int(x) for x in reference.shape[:3]],
        "output_shape": [int(x) for x in output_image.shape[:3]],
        "affine_equal": bool(np.allclose(reference.affine, output_image.affine, atol=1e-5)),
        "orientation_codes": list(nib.aff2axcodes(reference.affine)),
        "generator_checkpoint": str(args.generator_checkpoint),
        "classifier_checkpoint": str(args.classifier_checkpoint),
        "official_classifier_checkpoint": str(OFFICIAL_CHECKPOINT),
        "device": str(device),
        "classifier_preprocess": preprocess_info,
    }
    out_json = args.out_json or args.out_cta.with_suffix(args.out_cta.suffix + ".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
