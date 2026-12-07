"""Exact E15 G1 physical preprocessing for a paired NCCT and sCTA."""
import numpy as np
import torch
from torch.nn import functional as F
from settings import AIR, DHW, SPACING
from views import as_slices

def prepare(raw, bounds, weights, device, spacing_z=SPACING, seed=None, flips=None, stress=None):
    """Apply physical effects to the valid crop before HU Delta and modality normalization."""
    pair = torch.as_tensor(raw, device=device, dtype=torch.float32).unsqueeze(0)
    axes = (() if seed is None else flip_axes(seed)) if flips is None else flips
    if seed is not None or stress is not None:
        rng = np.random.default_rng(seed if seed is not None else 0)
        rng.random(2)
        pair = legacy.image_effects(pair, rng, spacing_z, stress)
    n, s = pair[0].unbind(0)
    delta = ((s - n) / 2000.).clamp(-2., 2.)
    crop = as_slices(bounds)
    prepared = []
    for hu, high in ((n, 1000.), (s, 3000.)):
        clipped = hu.clamp(AIR, high)
        std, mean = torch.std_mean(clipped, correction=0)
        normal = (clipped - mean) / std.clamp_min(1e-6)
        full = normal.amin().expand(DHW).clone()
        full[crop] = normal
        prepared.append(full)
    padded_delta = delta.new_zeros(DHW)
    padded_delta[crop] = delta
    images = torch.stack((*prepared, padded_delta)).unsqueeze(1)
    region = torch.as_tensor(weights[0], device=device, dtype=torch.float32) if weights is not None else None
    if axes:
        images = torch.flip(images, axes)
        if region is not None:
            region = torch.flip(region, axes)
    return images, region



def prepare_pair_exact(ncct, scta, bounds, device):
    selected = as_slices(bounds)
    native_pair = np.stack((ncct[selected], scta[selected]))
    return prepare(native_pair, bounds, np.zeros((2, 14, 10, 10), dtype=np.float32), device)[0]
