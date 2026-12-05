"""E05 end-to-end DeltaFusion with the official FlexiCT-3D initialization."""
from __future__ import annotations

import torch
from torch import nn

from common import FLEXICT
from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS
from flexi_ct.models import flexi_ct_backbone_base
from safetensors.torch import load_file


def build_encoder(pretrained, weights=FLEXICT):
    encoder = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
    if pretrained:
        tensors = load_file(str(weights), device="cpu")
        state = {key.removeprefix("backbone."): tensor for key, tensor in tensors.items()
                 if key.startswith("backbone.")}
        encoder.load_state_dict(state, strict=True)
    encoder.patch_embed_3D.set_patch_size(16)
    encoder.patch_size = 16
    return encoder


class DeltaFusionClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = build_encoder(pretrained)
        self.delta_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        self.delta_projection = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.15))
        self.delta_gate = nn.Sequential(nn.Linear(1728, 64), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 256), nn.GELU(),
                                  nn.Dropout(0.35), nn.Linear(256, 1))

    def features(self, ncct, scta, delta):
        ncct_features = self.backbone(ncct, is_training=True)["x_norm_clstoken"]
        scta_features = self.backbone(scta, is_training=True)["x_norm_clstoken"]
        base = torch.cat((ncct_features, scta_features), dim=1)
        enhancement = self.delta_projection(self.delta_pool(delta).flatten(1)) * self.delta_gate(base)
        return torch.cat((base, enhancement), dim=1)

    def forward(self, ncct, scta, delta):
        return self.head(self.features(ncct, scta, delta)).squeeze(1)


class AortaDeltaFusionClassifier(nn.Module):
    """E09 DeltaFusion with a second masked Delta pooling branch."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = build_encoder(pretrained)
        self.delta_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        self.delta_projection = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.15))
        self.delta_gate = nn.Sequential(nn.Linear(1728, 64), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 256), nn.GELU(),
                                  nn.Dropout(0.35), nn.Linear(256, 1))

    def features(self, ncct, scta, delta, aorta_mask):
        ncct_features = self.backbone(ncct, is_training=True)["x_norm_clstoken"]
        scta_features = self.backbone(scta, is_training=True)["x_norm_clstoken"]
        base = torch.cat((ncct_features, scta_features), dim=1)
        global_delta = self.delta_pool(delta).flatten(1)
        pooled_mask = self.delta_pool(aorta_mask).flatten(1)
        masked_delta = self.delta_pool(delta * aorta_mask).flatten(1)
        aorta_delta = torch.where(pooled_mask > 1e-6, masked_delta / pooled_mask.clamp_min(1e-6),
                                  torch.zeros_like(masked_delta))
        enhancement = self.delta_projection(torch.cat((global_delta, aorta_delta), dim=1))
        enhancement = enhancement * self.delta_gate(base)
        return torch.cat((base, enhancement), dim=1)

    def forward(self, ncct, scta, delta, aorta_mask):
        return self.head(self.features(ncct, scta, delta, aorta_mask)).squeeze(1)


def load_local(path, device, expected_lineage=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    signature = state["signature"]
    if expected_lineage is not None and signature["lineage"] != expected_lineage:
        raise ValueError(f"local classifier and generator lineage differ in {path}")
    model = DeltaFusionClassifier()
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), signature
