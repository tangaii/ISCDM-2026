"""Shared NCCT-only generation, paired FlexiCT preprocessing and inference."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor/cta_gan"))
sys.path.insert(0, str(HERE / "vendor/flexict"))
sys.path.insert(0, str(HERE.parent / "code"))

from Model.HdGan import Generator

LOW_HU, HIGH_HU = -1024.0, 3071.0
WINDOW_NCCT = (-1000.0, 1000.0)
WINDOW_SCTA = (-1000.0, 3000.0)
TARGET_SPACING = 1.5
TARGET_DHW = (224, 160, 160)
TARGET_XYZ = TARGET_DHW[::-1]


def autocast(device, enable=True):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enable and device.type == "cuda")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_ncct(path):
    image = nib.load(path)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError(f"invalid NCCT geometry: {path}")
    canonical = nib.as_closest_canonical(image)
    volume = np.asarray(canonical.dataobj)
    if not np.issubdtype(volume.dtype, np.integer) and not np.isfinite(volume).all():
        raise ValueError(f"non-finite NCCT: {path}")
    return image, volume, tuple(float(i) for i in canonical.header.get_zooms()[:3])


def checkpoint_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_generator(path, device, channels_last=False, architecture="cta_gan"):
    if architecture == "cta_gan":
        model = Generator(1, 1)
    elif architecture == "3d_madunet":
        source_root = HERE.parent / "vendor/3D-mADUNet"
        sys.path.insert(0, str(source_root))
        from codes.model import AttentionDenseUNet

        activation = ("leakyrelu", {"negative_slope": 0.2, "inplace": True})
        model = AttentionDenseUNet(
            spatial_dims=3, in_channels=1, out_channels=1, base_channels=16,
            deep_supervision=True, multires_input=True, act=activation,
            upsample_mode="nearest", downsample_mode="nearest", last_pixelshuffle=False,
        )
    else:
        raise ValueError(f"unsupported generator architecture: {architecture}")
    state = checkpoint_state(path)
    model.load_state_dict(state.get("generator", state.get("state_dict", state)), strict=True)
    model.to(device, memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    return model.eval()


def load_refiner(path, device):
    from g3_refinement import ResidualRefiner

    model = ResidualRefiner()
    state = checkpoint_state(path)
    model.load_state_dict(state.get("model", state.get("state_dict", state)), strict=True)
    return model.to(device).eval()


def normalized_planes(native_xyz):
    planes = torch.from_numpy(np.array(native_xyz.transpose(2, 0, 1), dtype=np.float32, order="C", copy=True))[:, None]
    return (planes - LOW_HU).clamp_(0.0, HIGH_HU - LOW_HU).mul_(2.0 / (HIGH_HU - LOW_HU)).sub_(1.0)


def make_low(planes):
    if planes.shape[-2:] == (256, 256):
        return planes
    return F.interpolate(planes, size=(256, 256), mode="bilinear", align_corners=False)


def from_normalized(values):
    return values.clamp(-1.0, 1.0).add(1.0).mul(0.5 * (HIGH_HU - LOW_HU)).add(LOW_HU)


@torch.inference_mode()
def generate_cta(model, native_xyz, device, batch_size, modes=("direct",), amp=True, channels_last=False, return_low=False):
    """Return full XYZ float32 HU arrays or the normalized 256 predictions in ZXY."""
    if not modes or set(modes) - {"direct", "residual"}:
        raise ValueError("unknown generation mode")
    depth = native_xyz.shape[2]
    if return_low:
        low_output = np.empty((depth, 256, 256), dtype=np.float32)
    else:
        output = {mode: np.empty((depth, *native_xyz.shape[:2]), dtype=np.float32) for mode in modes}
    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)
        native = torch.from_numpy(np.array(native_xyz[:, :, start:end].transpose(2, 0, 1), dtype=np.float32, order="C", copy=True))[:, None].to(device)
        # Float32 interpolation is shared by development and submission paths.
        planes = (native - LOW_HU).clamp_(0.0, HIGH_HU - LOW_HU).div_(HIGH_HU - LOW_HU).mul_(2.0).sub_(1.0)
        low = make_low(planes)
        if channels_last:
            low = low.contiguous(memory_format=torch.channels_last)
        with autocast(device, amp):
            prediction = model(low).float()
        if return_low:
            low_output[start:end] = prediction[:, 0].cpu().numpy()
            continue
        size = native_xyz.shape[:2]
        if "direct" in modes:
            direct = F.interpolate(prediction, size=size, mode="bilinear", align_corners=False)
            output["direct"][start:end] = from_normalized(direct)[:, 0].cpu().numpy()
        if "residual" in modes:
            delta = F.interpolate(prediction - low, size=size, mode="bilinear", align_corners=False)
            residual = native + delta * (0.5 * (HIGH_HU - LOW_HU))
            output["residual"][start:end] = residual.clamp_(LOW_HU, HIGH_HU)[:, 0].cpu().numpy()
    if return_low:
        return low_output
    return {mode: array.transpose(1, 2, 0) for mode, array in output.items()}


@torch.inference_mode()
def generate_madunet_cta(model, native_xyz, spacing_xyz, device, batch_size, stride=64,
                         refiner=None):
    """Run the 3D-mADUNet on a 1.5 mm DHW grid and restore the source XYZ grid."""
    from scipy.ndimage import zoom
    from evaluate_g1_madunet import predict_resampled, resize_to_shape
    from train_g1_madunet import HIGH, LOW

    source_dhw = np.ascontiguousarray(native_xyz.transpose(2, 1, 0), dtype=np.float32)
    factors_dhw = (float(spacing_xyz[2] / 1.5), float(spacing_xyz[1] / 1.5),
                   float(spacing_xyz[0] / 1.5))
    resampled = zoom(source_dhw, factors_dhw, order=1, mode="nearest", prefilter=False)
    normalized = (np.clip(resampled, LOW, HIGH) - LOW) / (HIGH - LOW)
    prediction = predict_resampled(model, normalized, device, batch_size, stride)
    if refiner is not None:
        from g3_refinement import predict_refined

        prediction = predict_refined(refiner, normalized, prediction, device, batch_size, stride)
    prediction_hu = prediction * (HIGH - LOW) + LOW
    prediction_native_dhw = resize_to_shape(prediction_hu, source_dhw.shape)
    return prediction_native_dhw.transpose(2, 1, 0)


def native_crop(shape, spacing):
    native_shape = [max(1, round(wanted * TARGET_SPACING / step)) for wanted, step in zip(TARGET_XYZ, spacing)]
    start = [max((size - wanted) // 2, 0) for size, wanted in zip(shape, native_shape)]
    return tuple(slice(index, index + min(size, wanted)) for index, size, wanted in zip(start, shape, native_shape))


def center_pad(array, fill):
    offsets = [(a - b) // 2 for a, b in zip(array.shape, TARGET_DHW)]
    cropped = array[tuple(slice(max(offset, 0), max(offset, 0) + min(a, b)) for offset, a, b in zip(offsets, array.shape, TARGET_DHW))]
    missing = [max(b - a, 0) for a, b in zip(cropped.shape, TARGET_DHW)]
    padding = [(m // 2, m - m // 2) for m in missing]
    return np.pad(cropped, padding, mode="constant", constant_values=fill), padding


def physical_crop(volume_xyz, spacing, window, already_cropped=False):
    """Match E04's center crop and 1.5 mm linear interpolation before z score."""
    crop = volume_xyz if already_cropped else volume_xyz[native_crop(volume_xyz.shape, spacing)]
    crop = np.clip(crop.astype(np.float32), *window)
    factors = tuple(float(value) / TARGET_SPACING for value in spacing)
    if not all(abs(factor - 1.0) < 1e-3 for factor in factors):
        crop = zoom(crop, factors, order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)
    return crop.transpose(2, 1, 0)


def classifier_views(volume_xyz, spacing, window, already_cropped=False):
    cropped = physical_crop(volume_xyz, spacing, window, already_cropped)
    mean, sd = float(cropped.mean(dtype=np.float64)), max(float(cropped.std(dtype=np.float64)), 1e-6)
    normalized = (cropped - mean) / sd
    norm, _ = center_pad(normalized, float(normalized.min()))
    hu, pads = center_pad(cropped, float(cropped.min()))
    return norm.astype(np.float16), hu.astype(np.float16), np.asarray(pads, dtype=np.int16)


def restore_nifti(reference, volume_xyz, path):
    to_original = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R", "A", "S")),
                                                 nib.orientations.io_orientation(reference.affine))
    restored = nib.orientations.apply_orientation(volume_xyz, to_original)
    if reference.shape != restored.shape or not np.isfinite(restored).all():
        raise ValueError("synthetic CTA is not finite and aligned to its source")
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    output = reference.__class__(restored, reference.affine, header)
    output.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    output.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    output.header.set_slope_inter(1.0, 0.0)
    nib.save(output, path)
