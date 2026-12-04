"""E07 batch-one CTA-GAN and G4 refiner with paired native-space restorations."""
from __future__ import annotations

import importlib.util

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from common import E07, G1, amp, drop_cache
from ctagan_core import Generator, predict_volume, sha256
from cache_ctagan_coarse_2mm import output_shape_at_spacing, resample_volume_gpu
from g4_refinement import AortaResidualRefiner, predict_volume as refine_volume
_spec = importlib.util.spec_from_file_location("_e07_infer_ncct_only", E07 / "code/infer_ncct_only.py")
_e07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e07)
save_scta = _e07.save_scta


def load_volume(path):
    original = nib.load(str(path), mmap=True)
    if original.ndim != 3 or not np.isfinite(original.affine).all():
        raise ValueError(f"invalid three-dimensional NIfTI {path}")
    canonical = nib.as_closest_canonical(original)
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    if not all(0 < value < 100 for value in spacing):
        raise ValueError(f"invalid spacing {spacing} in {path}")
    data = np.asarray(canonical.dataobj, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"nonfinite HU in {path}")
    drop_cache(path)
    return original, canonical, data, spacing


def load_matching(path, canonical):
    _, candidate, data, _ = load_volume(path)
    if candidate.shape != canonical.shape or not np.allclose(
            candidate.affine, canonical.affine, rtol=0.0, atol=1e-5):
        raise ValueError(f"sCTA and NCCT occupy different physical grids in {path}")
    return data


def model_state(path, device, kind, generator_sha=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if kind == "generator":
        model = Generator(1, 1)
        model.load_state_dict(checkpoint["generator"], strict=True)
    else:
        checkpoint_generator_sha = checkpoint["signature"].get(
            "generator_checkpoint_sha256", checkpoint["signature"].get("generator_sha256"))
        if checkpoint_generator_sha != generator_sha:
            raise ValueError(f"CTA-GAN provenance mismatch in {path}")
        model = AortaResidualRefiner()
        model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


def normalized_hu(data):
    values = np.clip(data, -1000.0, 3000.0)
    values += 1000.0
    values /= 4000.0
    return values


def grid_shape(shape, spacing):
    return output_shape_at_spacing(shape, spacing, 2.0)


def prepare_low(data, spacing, device, shape=None):
    shape = shape if shape is not None else grid_shape(data.shape, spacing)
    return resample_volume_gpu(normalized_hu(data), shape, device)


@torch.inference_mode()
def restore_low(volume_xyz, out_shape, device, crop=None):
    if crop is None or any(out_size < in_size for out_size, in_size in zip(out_shape, volume_xyz.shape)):
        restored = resample_volume_gpu(volume_xyz, out_shape, device)
        return restored if crop is None else restored[crop]
    # Equivalent endpoint-aligned linear interpolation, evaluated only at the E05 native crop.
    dhw = np.ascontiguousarray(volume_xyz.transpose(2, 1, 0), dtype=np.float32)
    tensor = torch.from_numpy(dhw)[None, None].to(device)
    axes = [torch.arange(sl.start, sl.stop, dtype=torch.float32, device=device)
            .mul_(2.0 / (size - 1)).sub_(1.0) if size > 1
            else torch.zeros(1, device=device) for size, sl in zip(out_shape, crop)]
    z, y, x = torch.meshgrid(*axes[::-1], indexing="ij")
    grid = torch.stack((x, y, z), dim=-1)[None]
    output = F.grid_sample(tensor, grid, mode="bilinear", align_corners=True, padding_mode="border")
    return output[0, 0].cpu().numpy().transpose(2, 1, 0)


def refine_low(model, ncct_low, coarse_low, device):
    return refine_volume(model, ncct_low.transpose(2, 1, 0),
                         coarse_low.transpose(2, 1, 0), device).transpose(2, 1, 0)


def restore(refined, coarse_low, coarse_native, shape, device, mode="full", crop=None):
    if mode == "full":
        return restore_low(refined, shape, device, crop) * 4000.0 - 1000.0
    if mode != "residual" or coarse_native is None:
        raise ValueError("native residual restoration requires original CTA-GAN HU")
    delta_hu = restore_low(refined - coarse_low, shape, device, crop) * 4000.0
    baseline = coarse_native if crop is None else coarse_native[crop]
    return np.clip(np.clip(baseline, -1000.0, 3000.0) + delta_hu, -1000.0, 3000.0)


class GeneratorPipeline:
    def __init__(self, device, generator_path=G1):
        self.device = device
        self.generator_path = generator_path
        self.generator_sha = sha256(generator_path)
        self.generator = None
        self.refiners = {}

    def coarse(self, source, work):
        if self.generator is None:
            self.generator = model_state(self.generator_path, self.device, "generator")
        with amp(self.device):
            return predict_volume(self.generator, source, self.device, work, inference_batch_size=1)

    def refine(self, path, ncct_low, coarse_low):
        if path not in self.refiners:
            self.refiners[path] = model_state(path, self.device, "refiner", self.generator_sha)
        return refine_low(self.refiners[path], ncct_low, coarse_low, self.device)
