"""CTA-GAN network construction and deterministic slice inference helpers."""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
import sys
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXP = Path(__file__).resolve().parents[1]
VENDOR = EXP / "vendor/CTA-GAN-upstream"
WEIGHTS = EXP / "recovery/official_weights/cta_gan"
sys.path.insert(0, str(VENDOR))
from Model.HdGan import Discriminator, Generator
# Import only the upstream registration module.  Importing trainer.reg through
# its package __init__ also imports the optional Visdom dashboard dependency.
if "trainer" not in sys.modules:
    trainer_package = types.ModuleType("trainer")
    trainer_package.__path__ = [str(VENDOR / "trainer")]
    sys.modules["trainer"] = trainer_package
from trainer.reg import Reg

HU_LOW = -1024.0
HU_HIGH = 3071.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_networks(device: torch.device, initialize_official: bool = False):
    generator = Generator(1, 1).to(device)
    discriminator = Discriminator(1).to(device)
    registration = Reg(256, 256, 1, 1).to(device)
    if initialize_official:
        generator.load_state_dict(torch.load(WEIGHTS / "generator_official.pth", map_location="cpu", weights_only=True), strict=True)
        discriminator.load_state_dict(torch.load(WEIGHTS / "discriminator_official.pth", map_location="cpu", weights_only=True), strict=True)
        registration.load_state_dict(torch.load(WEIGHTS / "registration_official.pth", map_location="cpu", weights_only=True), strict=True)
    return generator, discriminator, registration


class RegistrationWarp(nn.Module):
    """Registration warp matching the verified E03/E05 pixel coordinate convention."""
    def __init__(self, size: int = 256):
        super().__init__()
        row, column = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        self.register_buffer("grid", torch.stack((row, column)).float()[None], persistent=False)

    def forward(self, source: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        locations = (self.grid + flow.float()) * (2.0 / (self.grid.shape[-1] - 1)) - 1.0
        return F.grid_sample(source.float(), locations.flip(1).permute(0, 2, 3, 1),
                             padding_mode="border", align_corners=True)


def smoothness_loss(flow: torch.Tensor) -> torch.Tensor:
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    return torch.mean(dx.square()) + torch.mean(dy.square())


def focus_l1_loss(prediction: torch.Tensor, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        source_hu = (source.float().clamp(-1.0, 1.0) + 1.0) * (0.5 * (HU_HIGH - HU_LOW)) + HU_LOW
        target_hu = (target.float().clamp(-1.0, 1.0) + 1.0) * (0.5 * (HU_HIGH - HU_LOW)) + HU_LOW
        delta_hu = torch.abs(target_hu - source_hu).clamp(0.0, 320.0)
        tissue = ((source_hu > -900.0) | (target_hu > -900.0)).to(prediction.dtype)
        weights = 1.0 + 2.0 * ((delta_hu - 40.0) / 160.0).clamp(0.0, 1.0) * tissue
    return (weights * torch.abs(prediction.float() - target.float())).sum() / weights.sum().clamp_min(1.0)


def autocast_context(device: torch.device):
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def predict_volume(model: nn.Module, volume_xyz: np.ndarray, device: torch.device,
                   output_path: Path, inference_batch_size: int = 1) -> np.memmap:
    """Generate one patient in bounded z chunks with frozen BatchNorm state."""
    if volume_xyz.ndim != 3:
        raise ValueError("CTA-GAN inference needs a 3-D canonical RAS volume")
    if inference_batch_size < 1 or inference_batch_size > 8:
        raise ValueError("inference_batch_size must be between 1 and 8")
    model.eval()
    depth = volume_xyz.shape[2]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.npy")
    result = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, fortran_order=True,
                                       shape=(volume_xyz.shape[0], volume_xyz.shape[1], depth))
    for z_start in range(0, depth, inference_batch_size):
        z_end = min(depth, z_start + inference_batch_size)
        slab = np.asarray(volume_xyz[:, :, z_start:z_end], dtype=np.float32)
        inputs = np.transpose(slab, (2, 0, 1))[:, None]
        x = torch.from_numpy(np.ascontiguousarray(inputs)).to(device)
        x = (x - HU_LOW).clamp(0.0, HU_HIGH - HU_LOW).div_(HU_HIGH - HU_LOW).mul_(2.0).sub_(1.0)
        target_size = slab.shape[:2]
        if x.shape[-2:] != (256, 256):
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        with autocast_context(device):
            prediction = model(x).float()
        if target_size != (256, 256):
            prediction = F.interpolate(prediction, size=target_size, mode="bilinear", align_corners=False)
        output_hu = prediction.clamp(-1.0, 1.0).add(1.0).mul_(0.5 * (HU_HIGH - HU_LOW)).add_(HU_LOW)
        result[:, :, z_start:z_end] = output_hu[:, 0].cpu().numpy().transpose(1, 2, 0)
    result.flush()
    del result
    os.replace(temporary, output_path)
    return np.load(output_path, mmap_mode="r", allow_pickle=False)
