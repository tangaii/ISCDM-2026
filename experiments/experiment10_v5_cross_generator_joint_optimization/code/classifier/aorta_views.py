"""Synchronized E09 HU transforms with NCCT-derived spatial-only aorta masks."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from views import AIR, DHW, SPACING, as_slices


def prepare_pair_with_mask(ncct, scta, aorta_mask, bounds, device, seed=None, source_spacing_z=SPACING):
    selected = as_slices(bounds)
    native_pair = np.stack((ncct[selected], scta[selected]))
    pair = torch.from_numpy(native_pair).unsqueeze(0).to(device=device, dtype=torch.float32)
    mask = torch.from_numpy(np.asarray(aorta_mask[selected], dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device)

    if seed is not None:
        rng = np.random.default_rng(seed)
        for axis in (-1, -2):
            if rng.random() < 0.5:
                pair = torch.flip(pair, (axis,))
                mask = torch.flip(mask, (axis,))
        if rng.random() < 0.35 and pair.shape[2] > 2:
            spacing_mm = max(float(rng.uniform(2.4, 4.0)), source_spacing_z * 1.2)
            depth = max(2, round(pair.shape[2] * SPACING / spacing_mm))
            original_size = pair.shape[2:]
            pair = F.avg_pool3d(F.pad(pair, (0, 0, 0, 0, 1, 1), mode="replicate"),
                                kernel_size=(3, 1, 1), stride=1)
            mask = F.avg_pool3d(F.pad(mask, (0, 0, 0, 0, 1, 1), mode="replicate"),
                                kernel_size=(3, 1, 1), stride=1)
            pair = F.interpolate(pair, size=(depth, *original_size[1:]),
                                  mode="trilinear", align_corners=False)
            pair = F.interpolate(pair, size=original_size, mode="trilinear", align_corners=False)
            mask = F.interpolate(mask, size=(depth, *original_size[1:]), mode="trilinear", align_corners=False)
            mask = F.interpolate(mask, size=original_size, mode="trilinear", align_corners=False)
        if rng.random() < 0.25 and min(pair.shape[2:]) > 2:
            blurred = F.avg_pool3d(F.pad(pair, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
            pair = torch.lerp(pair, blurred, float(rng.uniform(0.15, 0.45)))
        if rng.random() < 0.60:
            pair = pair * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-65, 65))
        if rng.random() < 0.45:
            noise_rng = torch.Generator(device=device).manual_seed(int(rng.integers(2**31)))
            scale = float(rng.uniform(7, 30))
            correlated = torch.randn(pair[:, :1].shape, device=device, generator=noise_rng)
            independent = torch.randn(pair.shape, device=device, generator=noise_rng)
            pair = pair + scale * (0.8 * correlated + 0.6 * independent)

    n, s = pair[0].unbind(0)
    delta = ((s - n) / 2000.0).clamp(-2.0, 2.0)
    aorta_mask = mask[0, 0].clamp(0.0, 1.0)
    pad = tuple(value for (start, end), size in reversed(list(zip(bounds, DHW)))
                for value in (start, size - end))
    normalized = []
    for hu, high in ((n, 1000.0), (s, 3000.0)):
        clipped = hu.clamp(AIR, high)
        std, mean = torch.std_mean(clipped, correction=0)
        scaled = (clipped - mean) / std.clamp_min(1e-6)
        normalized.append(F.pad(scaled, pad, value=float(scaled.amin().detach())))
    delta = F.pad(delta, pad, value=0.0)
    aorta_mask = F.pad(aorta_mask, pad, value=0.0)
    return torch.stack((*normalized, delta, aorta_mask)).unsqueeze(1)
