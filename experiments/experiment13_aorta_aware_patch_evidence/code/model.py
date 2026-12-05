"""AAER using the same official, shared FlexiCT-3D backbone for both modalities."""
from __future__ import annotations

import sys

import torch
from torch import nn

from settings import DHW, E07, E10, GRID, PATCH

sys.path.extend([str(E10 / 'code/classifier'), str(E07 / 'vendor/flexict')])
from delta_fusion import build_encoder

BRANCHES = ('aorta', 'peri', 'delta')
ARCHITECTURE = 'aaer-flexict3d-cls-roi-gated-v1'


def projection(n, width=128):
    return nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.GELU())


def head(n):
    return nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 256), nn.GELU(),
                         nn.Dropout(.35), nn.Linear(256, 1))


def pool(weights, tokens):
    with torch.autocast(tokens.device.type, enabled=False):
        w = weights.flatten(start_dim=2).float()
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-6)
        return torch.bmm(w, tokens.float())


class FlexiFeatures(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.backbone = build_encoder(pretrained)
        self.embed_dim = self.backbone.embed_dim
        self.observed = None

    def encode(self, image):
        if image.shape[1:] != (1, *DHW):
            raise ValueError(f'expected an aligned FlexiCT input [B,1,{DHW}], got {tuple(image.shape)}')
        actual_grid = []

        def patch_shape(_module, _args, result):
            actual_grid.append(tuple(result.shape[1:4]))

        capture = self.backbone.patch_embed_3D.register_forward_hook(patch_shape) if self.observed is None else None
        try:
            features = self.backbone(image, is_training=True)
        finally:
            if capture is not None:
                capture.remove()
        cls, patches = features['x_norm_clstoken'], features['x_norm_patchtokens']
        grid = tuple(size // PATCH for size in image.shape[-3:])
        tokens = grid[0] * grid[1] * grid[2]
        if (grid != GRID or cls.shape != (len(image), self.embed_dim)
                or patches.shape != (len(image), tokens, self.embed_dim)
                or (capture is not None and actual_grid != [grid])):
            raise RuntimeError(f'FlexiCT features incompatible with ROI layout: {cls.shape} {patches.shape} {actual_grid}')
        if self.observed is None:
            self.observed = {'patch_grid_dhw': list(grid), 'tokens': tokens, 'embedding_dim': self.embed_dim}
        return cls, patches


class AAER(FlexiFeatures):
    def __init__(self, active, pretrained=False):
        super().__init__(pretrained)
        self.active = tuple(branch for branch in BRANCHES if branch in active)
        d = self.embed_dim
        self.global_projection = projection(3 * d)
        self.aorta_projection = projection(2 * d)
        self.peri_projection = projection(2 * d)
        self.delta_projection = projection(2 * d)
        self.gates = nn.Linear(128, 3 * 128)
        self.head = head(4 * 128)

    def encode_pair(self, ncct, scta, weights):
        if weights.shape != (len(ncct), 2, *GRID) or ncct.shape != scta.shape:
            raise ValueError('paired modalities and region weights must share the audited grid')
        cls, patch = self.encode(torch.cat((ncct, scta), dim=0))
        cls_n, cls_s = cls.chunk(2)
        patch_n, patch_s = patch.chunk(2)
        global_features = self.global_projection(torch.cat((cls_n, cls_s, cls_s - cls_n), dim=-1))
        region_n, region_s = pool(weights, patch_n), pool(weights, patch_s)
        region_delta = pool(weights, patch_s.float() - patch_n.float())
        branch_values = [
            self.aorta_projection(torch.cat((region_n[:, 0], region_s[:, 0]), dim=-1)),
            self.peri_projection(torch.cat((region_n[:, 1], region_s[:, 1]), dim=-1)),
            self.delta_projection(region_delta.flatten(1)),
        ]
        gates = self.gates(global_features).sigmoid().chunk(3, dim=-1)
        return global_features, tuple(value * gate for value, gate in zip(branch_values, gates)), region_s[:, 0]

    def classify_evidence(self, evidence, mask_out=()):
        global_features, local, _ = evidence
        selected = [value if name in self.active and name not in mask_out else torch.zeros_like(value)
                    for name, value in zip(BRANCHES, local)]
        return self.head(torch.cat((global_features, *selected), dim=-1)).squeeze(1)

    def forward(self, ncct, scta, weights):
        evidence = self.encode_pair(ncct, scta, weights)
        return self.classify_evidence(evidence), evidence[2]


class Teacher(FlexiFeatures):
    def __init__(self, pretrained=False):
        super().__init__(pretrained)
        self.project = projection(2 * self.embed_dim)
        self.head = head(128)

    def roi(self, cta, weights):
        cls, tokens = self.encode(cta)
        return cls, pool(weights[:, :1], tokens).squeeze(1)

    def forward(self, cta, weights):
        cls, roi = self.roi(cta, weights)
        return self.head(self.project(torch.cat((cls, roi), dim=1))).squeeze(1)

