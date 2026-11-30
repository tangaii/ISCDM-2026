#!/usr/bin/env python3
"""Final Experiment 04 entry point using generated CTA in the classifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
E04 = HERE.parent
ROOT = E04.parents[1]
E03_CODE = ROOT / "experiments/experiment03_aorta_generalization/code"
sys.path.insert(0, str(E03_CODE / "vendor_ctagan"))
sys.path.insert(0, str(E03_CODE / "vendor_flexict"))
sys.path.insert(0, str(E03_CODE))

from Model.HdGan import Generator  # noqa: E402
from common_utils import GEN_CLIP_HU, TARGET_SHAPE_DHW, crop_or_pad_center, preprocess_ncct  # noqa: E402
from flexict_cv import autocast_context  # noqa: E402
from scta_classify import FusionClassifier, build_backbone  # noqa: E402
from scipy.ndimage import zoom  # noqa: E402

HU_LOW = -1024.0
HU_HIGH = 3071.0
DEFAULT_GENERATOR = ROOT / "experiments/experiment03_aorta_generalization/runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt"
DEFAULT_CLASSIFIER = ROOT / "experiments/experiment03_aorta_generalization/runs/G4_ncct_scta_fusion/final.pt"
OFFICIAL_FLEXICT = ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/weights/FlexiCT-3D.pth"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(volume: np.ndarray) -> np.ndarray:
    return np.clip((volume.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(volume: np.ndarray) -> np.ndarray:
    return (np.clip(volume, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def preprocess_scta(volume_xyz: np.ndarray, spacing_xyz: tuple[float, float, float]) -> np.ndarray:
    volume_xyz = np.clip(np.asarray(volume_xyz, dtype=np.float32), *GEN_CLIP_HU)
    factors = tuple(float(spacing) / 1.5 for spacing in spacing_xyz)
    native_target = tuple(max(1, int(round(target * 1.5 / spacing))) for target, spacing in zip((TARGET_SHAPE_DHW[2], TARGET_SHAPE_DHW[1], TARGET_SHAPE_DHW[0]), spacing_xyz))
    slices = []
    for current, wanted in zip(volume_xyz.shape, native_target):
        start = max((current - wanted) // 2, 0)
        slices.append(slice(start, start + min(current, wanted)))
    volume_xyz = volume_xyz[tuple(slices)]
    if not all(abs(value - 1.0) < 1e-3 for value in factors):
        volume_xyz = zoom(volume_xyz, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    volume_dhw = (volume_dhw - float(volume_dhw.mean(dtype=np.float64))) / max(float(volume_dhw.std(dtype=np.float64)), 1e-6)
    # Match the float16 volume cache used to train and score the classifier.
    return np.nan_to_num(crop_or_pad_center(volume_dhw, TARGET_SHAPE_DHW), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def save_prediction(reference: nib.Nifti1Image, prediction: np.ndarray, path: Path) -> None:
    canonical = nib.as_closest_canonical(reference)
    if prediction.shape != canonical.shape:
        raise ValueError(f"prediction shape {prediction.shape} != canonical input {canonical.shape}")
    original_ornt = nib.orientations.io_orientation(reference.affine)
    to_original = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R", "A", "S")), original_ornt)
    restored = nib.orientations.apply_orientation(prediction, to_original)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    output = nib.Nifti1Image(restored.astype(np.float32), reference.affine, header)
    output.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    output.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(path))


def load_generator(path: Path, device: torch.device) -> Generator:
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    model = Generator(1, 1).to(device)
    model.load_state_dict(state["generator"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def generate_cta(model: Generator, volume_xyz: np.ndarray, device: torch.device, batch_size: int, image_size: int) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for start in range(0, volume_xyz.shape[2], max(1, batch_size)):
        end = min(start + max(1, batch_size), volume_xyz.shape[2])
        planes = torch.from_numpy(np.stack([normalize(volume_xyz[:, :, z]) for z in range(start, end)], axis=0)[:, None]).float()
        if planes.shape[-2:] != (image_size, image_size):
            planes = F.interpolate(planes, size=(image_size, image_size), mode="bilinear", align_corners=False)
        with autocast_context(device):
            prediction = model(planes.to(device, non_blocking=True)).float()
        if prediction.shape[-2:] != volume_xyz.shape[:2]:
            prediction = F.interpolate(prediction, size=volume_xyz.shape[:2], mode="bilinear", align_corners=False)
        outputs.append(prediction[:, 0].cpu().numpy())
    return denormalize(np.transpose(np.concatenate(outputs, axis=0), (1, 2, 0)))


def load_classifier(path: Path, device: torch.device) -> FusionClassifier:
    model = FusionClassifier(build_backbone()).to(device)
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model


def dependency_probe(model: FusionClassifier, ncct: torch.Tensor, scta: torch.Tensor, device: torch.device) -> tuple[float, dict[str, float]]:
    ncct = ncct.detach().clone().to(device).requires_grad_(True)
    scta = scta.detach().clone().to(device).requires_grad_(True)
    with autocast_context(device):
        logit = model(ncct, scta).sum()
    ncct_gradient, scta_gradient = torch.autograd.grad(logit, (ncct, scta))
    with torch.no_grad():
        perturbed_scta = torch.clamp(scta.detach() + 0.25, -5.0, 5.0)
        with autocast_context(device):
            perturbed_logit = model(ncct.detach(), perturbed_scta).sum()
    return float(logit.detach().float().cpu().item()), {
        "ncct_input_gradient_l2": float(ncct_gradient.detach().float().norm().cpu()),
        "scta_input_gradient_l2": float(scta_gradient.detach().float().norm().cpu()),
        "controlled_scta_plus_0_25_logit_delta": float(perturbed_logit.detach().float().cpu().item() - logit.detach().float().cpu().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncct", type=Path, required=True)
    parser.add_argument("--out-cta", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--generator-checkpoint", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--classifier-checkpoint", type=Path, default=DEFAULT_CLASSIFIER)
    args = parser.parse_args()
    for path in (args.ncct, args.generator_checkpoint, args.classifier_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    started = time.time()
    reference = nib.load(str(args.ncct))
    canonical = nib.as_closest_canonical(reference)
    volume_xyz = np.asarray(canonical.dataobj, dtype=np.float32)
    if volume_xyz.ndim != 3 or not np.isfinite(volume_xyz).all():
        raise ValueError("NCCT must be finite 3-D NIfTI")
    generator = load_generator(args.generator_checkpoint, device)
    prediction = generate_cta(generator, volume_xyz, device, args.batch_size, args.image_size)
    if not np.isfinite(prediction).all():
        raise ValueError("synthetic CTA contains non-finite values")
    save_prediction(reference, prediction, args.out_cta)
    classifier = load_classifier(args.classifier_checkpoint, device)
    ncct_array, preprocess_info = preprocess_ncct(args.ncct)
    scta_array = preprocess_scta(prediction, tuple(float(value) for value in canonical.header.get_zooms()[:3]))
    ncct_tensor = torch.from_numpy(ncct_array[None, None]).float()
    scta_tensor = torch.from_numpy(scta_array[None, None]).float()
    with torch.inference_mode():
        with autocast_context(device):
            logit_tensor = classifier(ncct_tensor.to(device), scta_tensor.to(device))
        probability = float(torch.sigmoid(logit_tensor.float()).cpu().item())
    logit, gradients = dependency_probe(classifier, ncct_tensor, scta_tensor, device)
    output_image = nib.load(str(args.out_cta))
    values = np.asarray(output_image.dataobj, dtype=np.float32)
    config_hashes = {}
    for checkpoint in (args.generator_checkpoint, args.classifier_checkpoint):
        candidates = (checkpoint.parent / "config.json", checkpoint.parent.parent / "config.json")
        config = next((candidate for candidate in candidates if candidate.is_file()), None)
        if config is not None:
            config_hashes[str(config)] = sha256(config)
    payload = {"status": "COMPLETE", "input_contract": "NCCT NIfTI only. No CTA, label, or split table is read at inference time.", "ncct": str(args.ncct), "synthetic_cta": str(args.out_cta), "dissection_probability": probability, "binary_prediction_threshold_0_5": int(probability >= 0.5), "logit": logit, "scta_dependency_probe": {"status": "PASS" if gradients["scta_input_gradient_l2"] > 0.0 else "FAIL", **gradients}, "cta_finite": bool(np.isfinite(values).all()), "cta_hu_min_max": [float(values.min()), float(values.max())], "input_shape": [int(value) for value in reference.shape[:3]], "output_shape": [int(value) for value in output_image.shape[:3]], "affine_equal": bool(np.allclose(reference.affine, output_image.affine, atol=1e-5)), "orientation_codes": list(nib.aff2axcodes(reference.affine)), "generator_checkpoint": str(args.generator_checkpoint), "generator_checkpoint_sha256": sha256(args.generator_checkpoint), "classifier_checkpoint": str(args.classifier_checkpoint), "classifier_checkpoint_sha256": sha256(args.classifier_checkpoint), "config_sha256": config_hashes, "official_flexict_checkpoint_sha256": sha256(OFFICIAL_FLEXICT), "device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "inference_seconds": time.time() - started, "classifier_preprocess": preprocess_info}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
