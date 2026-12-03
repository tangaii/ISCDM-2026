"""Three-dimensional residual refinement for a fixed NCCT-to-sCTA generator."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PATCH_DHW = (64, 96, 96)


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


class AortaResidualRefiner(nn.Module):
    """Refine coarse sCTA with NCCT context while predicting a bounded residual."""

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

    def forward(self, ncct: torch.Tensor, coarse_scta: torch.Tensor) -> torch.Tensor:
        if ncct.shape != coarse_scta.shape or ncct.ndim != 5 or ncct.shape[1] != 1:
            raise ValueError("G4 inputs must be matching one-channel 3D batches")
        level0 = self.enc0(self.stem(torch.cat((ncct, coarse_scta), dim=1)))
        level1 = self.enc1(self.down1(level0))
        level2 = self.enc2(self.down2(level1))
        bottom = self.bottleneck(self.down3(level2))
        value = self.dec2(self.up2(torch.cat((self.upsample(bottom, level2), level2), dim=1)))
        value = self.dec1(self.up1(torch.cat((self.upsample(value, level1), level1), dim=1)))
        value = self.dec0(self.up0(torch.cat((self.upsample(value, level0), level0), dim=1)))
        correction = 0.25 * torch.tanh(self.output(value))
        return (coarse_scta + correction).clamp(0.0, 1.0)


def sample_patch(cache: np.ndarray, coarse: np.ndarray, rng: np.random.Generator,
                 aorta_prior: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    if cache.ndim != 4 or cache.shape[0] != 2 or coarse.ndim != 3 or cache.shape[1:] != coarse.shape:
        raise ValueError("G4 cache shapes must be [NCCT, CTA, D, H, W] and [D, H, W]")
    if aorta_prior is not None and aorta_prior.shape != coarse.shape:
        raise ValueError("NCCT aorta prior must match the shared 2 mm cache grid")
    shape = cache.shape[1:]
    center = tuple(int(rng.integers(0, size)) for size in shape)

    # Training targets guide patch sampling and loss only. No CTA or reference
    # mask is used by the model input path.
    if aorta_prior is not None and rng.random() < 0.5:
        foreground = np.argwhere(aorta_prior > 0.25)
        if foreground.size:
            center = tuple(int(value) for value in foreground[int(rng.integers(0, len(foreground)))])
    elif rng.random() < 0.5:
        candidate_centers = [tuple(int(rng.integers(0, size)) for size in shape) for _ in range(24)]
        target = cache[1]
        source = cache[0]
        center = max(candidate_centers,
                     key=lambda point: abs(float(target[point]) - float(source[point])))

    starts = tuple(max(0, min(length - patch, position - patch // 2))
                   for length, patch, position in zip(shape, PATCH_DHW, center))
    slices = tuple(slice(start, min(length, start + patch))
                   for length, start, patch in zip(shape, starts, PATCH_DHW))
    arrays = [np.array(cache[(channel, *slices)], dtype=np.float32, copy=True) for channel in (0, 1)]
    arrays.append(np.array(coarse[slices], dtype=np.float32, copy=True))
    if aorta_prior is not None:
        arrays.append(np.array(aorta_prior[slices], dtype=np.float32, copy=True))
    for index, array in enumerate(arrays):
        padding = [(0, patch - size) for patch, size in zip(PATCH_DHW, array.shape)]
        if any(right for _, right in padding):
            arrays[index] = np.pad(array, padding, mode="edge")
    return tuple(np.ascontiguousarray(array) for array in arrays)


def refinement_losses(prediction: torch.Tensor, target: torch.Tensor,
                      ncct: torch.Tensor, aorta_prior: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    prediction = prediction.float()
    target = target.float()
    ncct = ncct.float()
    absolute = torch.abs(prediction - target)
    tissue = ((ncct > 0.025) | (target > 0.025)).float()
    enhancement_hu = torch.abs(target - ncct) * 4000.0
    weights = 1.0 + 1.5 * torch.clamp(enhancement_hu / 240.0, 0.0, 1.0) * tissue
    image_loss = absolute.mean()
    enhancement_loss = (absolute * weights).sum() / weights.sum().clamp_min(1.0)
    gradient_losses = [
        F.l1_loss(torch.diff(prediction, dim=axis), torch.diff(target, dim=axis))
        for axis in (2, 3, 4)
    ]
    z_loss, y_loss, x_loss = gradient_losses
    total = image_loss + 0.5 * enhancement_loss + 0.15 * z_loss + 0.05 * (x_loss + y_loss)
    terms = {
        "image_l1_norm": image_loss,
        "enhancement_weighted_l1_norm": enhancement_loss,
        "z_gradient_l1_norm_per_2mm": z_loss,
        "xy_gradient_l1_norm_per_2mm": 0.5 * (x_loss + y_loss),
    }
    if aorta_prior is not None:
        prior_weight = 1.0 + 4.0 * aorta_prior.float().clamp(0.0, 1.0)
        prior_l1 = (absolute * prior_weight).sum() / prior_weight.sum().clamp_min(1.0)
        total = total + 0.75 * prior_l1
        terms["ncct_aorta_prior_weighted_l1_norm"] = prior_l1
    return total, terms


def predict_volume(model: AortaResidualRefiner, ncct: np.ndarray, coarse_scta: np.ndarray,
                   device: torch.device, stride: tuple[int, int, int] = (48, 64, 64)) -> np.ndarray:
    """Run bounded-memory 3D sliding-window refinement on one volume."""
    if ncct.ndim != 3 or ncct.shape != coarse_scta.shape:
        raise ValueError("G4 inference expects aligned NCCT and coarse 3D volumes")
    from monai.inferers import sliding_window_inference

    source = torch.from_numpy(np.ascontiguousarray(ncct, dtype=np.float32))[None, None].to(device)
    base = torch.from_numpy(np.ascontiguousarray(coarse_scta, dtype=np.float32))[None, None].to(device)
    inputs = torch.cat((source, base), dim=1)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def predictor(patch: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            return model(patch[:, 0:1], patch[:, 1:2])

    model.eval()
    with torch.inference_mode():
        output = sliding_window_inference(
            inputs, roi_size=PATCH_DHW, sw_batch_size=1, predictor=predictor,
            overlap=0.25, mode="gaussian", sigma_scale=0.125, progress=False,
        )[0, 0].float().cpu().numpy()
    return np.clip(output, 0.0, 1.0).astype(np.float32, copy=False)
