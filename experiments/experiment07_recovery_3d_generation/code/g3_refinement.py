"""Shared 3D residual refiner and patch inference for G3-A."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PATCH = (96, 96, 96)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(8, channels)
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.activation(value + self.layers(value))


class ResidualRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(2, 24, 3, padding=1), nn.LeakyReLU(0.1, inplace=True))
        self.enc0 = ResidualBlock(24)
        self.down1 = nn.Conv3d(24, 48, 3, stride=2, padding=1)
        self.enc1 = ResidualBlock(48)
        self.down2 = nn.Conv3d(48, 96, 3, stride=2, padding=1)
        self.enc2 = ResidualBlock(96)
        self.down3 = nn.Conv3d(96, 128, 3, stride=2, padding=1)
        self.bottleneck = ResidualBlock(128)
        self.up2 = nn.Conv3d(128 + 96, 96, 3, padding=1)
        self.dec2 = ResidualBlock(96)
        self.up1 = nn.Conv3d(96 + 48, 48, 3, padding=1)
        self.dec1 = ResidualBlock(48)
        self.up0 = nn.Conv3d(48 + 24, 24, 3, padding=1)
        self.dec0 = ResidualBlock(24)
        self.output = nn.Conv3d(24, 1, 3, padding=1)

    @staticmethod
    def upsample(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return F.interpolate(value, size=reference.shape[2:], mode="trilinear", align_corners=False)

    def forward(self, ncct: torch.Tensor, first_stage: torch.Tensor) -> torch.Tensor:
        level0 = self.enc0(self.stem(torch.cat((ncct, first_stage), dim=1)))
        level1 = self.enc1(self.down1(level0))
        level2 = self.enc2(self.down2(level1))
        bottom = self.bottleneck(self.down3(level2))
        value = self.dec2(self.up2(torch.cat((self.upsample(bottom, level2), level2), dim=1)))
        value = self.dec1(self.up1(torch.cat((self.upsample(value, level1), level1), dim=1)))
        value = self.dec0(self.up0(torch.cat((self.upsample(value, level0), level0), dim=1)))
        correction = 0.25 * torch.tanh(self.output(value))
        return (first_stage + correction).clamp(0.0, 1.0)


def patch_starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    positions = list(range(0, length - patch + 1, stride))
    last = length - patch
    if positions[-1] != last:
        positions.append(last)
    return positions


@torch.inference_mode()
def predict_refined(model: ResidualRefiner, ncct: np.ndarray, first_stage: np.ndarray,
                    device: torch.device, batch_size: int = 16, stride: int = 64) -> np.ndarray:
    if ncct.shape != first_stage.shape or ncct.ndim != 3:
        raise ValueError("G3 inputs must be equal-shape 3D DHW arrays")
    pad = [(0, max(0, size - length)) for length, size in zip(ncct.shape, PATCH)]
    if any(right for _, right in pad):
        ncct = np.pad(ncct, pad, mode="edge")
        first_stage = np.pad(first_stage, pad, mode="edge")
    positions = [(d, h, w)
                 for d in patch_starts(ncct.shape[0], PATCH[0], stride)
                 for h in patch_starts(ncct.shape[1], PATCH[1], stride)
                 for w in patch_starts(ncct.shape[2], PATCH[2], stride)]
    prediction = np.zeros(ncct.shape, dtype=np.float32)
    weights = np.zeros(ncct.shape, dtype=np.float32)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()
    for offset in range(0, len(positions), batch_size):
        current = positions[offset:offset + batch_size]
        source_patches = np.stack([
            ncct[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]]
            for d, h, w in current
        ]).astype(np.float32, copy=False)
        base_patches = np.stack([
            first_stage[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]]
            for d, h, w in current
        ]).astype(np.float32, copy=False)
        source_tensor = torch.from_numpy(source_patches[:, None]).to(device)
        base_tensor = torch.from_numpy(base_patches[:, None]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            output = model(source_tensor, base_tensor).float()[:, 0].cpu().numpy()
        for (d, h, w), patch_output in zip(current, output):
            prediction[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]] += patch_output
            weights[d:d + PATCH[0], h:h + PATCH[1], w:w + PATCH[2]] += 1
    prediction /= np.maximum(weights, 1)
    prediction = prediction[tuple(slice(0, size) for size in pad_shape(ncct.shape, pad))]
    return np.clip(prediction, 0.0, 1.0).astype(np.float32, copy=False)


def pad_shape(shape, padding):
    return tuple(size - right for size, (_, right) in zip(shape, padding))
