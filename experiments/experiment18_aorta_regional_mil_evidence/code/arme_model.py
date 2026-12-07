"""ARME++ regional and hierarchical gated evidence model."""
from __future__ import annotations

import sys
from typing import NamedTuple

import torch
from torch import nn

from e18_settings import DHW, E07, E10, GRID, PATCH

for path in (E10 / 'code/classifier', E07 / 'vendor/flexict'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from delta_fusion import DeltaFusionClassifier


def projection():
    return nn.Sequential(nn.Linear(864, 128), nn.LayerNorm(128), nn.GELU())


def encode_local(local_n, local_s, project_n, project_s, encoder):
    projected_n = project_n(local_n)
    projected_s = project_s(local_s)
    evidence = torch.cat((projected_n, projected_s, torch.zeros_like(projected_n)), dim=-1)
    return encoder(evidence)


class GatedAttention(nn.Module):
    """Ilse-style gated attention with a zero-initialized output score."""

    def __init__(self):
        super().__init__()
        self.attention_v = nn.Sequential(nn.Linear(128, 64), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(128, 64), nn.Sigmoid())
        self.attention_weights = nn.Linear(64, 1)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)

    def forward(self, features):
        return self.attention_weights(
            self.attention_v(features) * self.attention_u(features)
        ).squeeze(-1)


def masked_softmax(scores, valid, mass=None):
    """FP32 masked softmax. Empty support produces a zero vector."""
    with torch.autocast(scores.device.type, enabled=False):
        scores = scores.float()
        valid = valid.bool()
        if mass is not None:
            safe_mass = mass.float().clamp_min(torch.finfo(torch.float32).tiny)
            scores = scores + safe_mass.log()
        masked = scores.masked_fill(~valid, -torch.inf)
        any_valid = valid.any(dim=-1, keepdim=True)
        maximum = masked.amax(dim=-1, keepdim=True)
        maximum = torch.where(any_valid, maximum, torch.zeros_like(maximum))
        exponent = torch.where(valid, torch.exp(masked - maximum), torch.zeros_like(masked))
        denominator = exponent.sum(dim=-1, keepdim=True)
        return exponent / denominator.clamp_min(torch.finfo(torch.float32).tiny)


class PairFeatures(NamedTuple):
    cls_n: torch.Tensor
    cls_s: torch.Tensor
    patch_n: torch.Tensor
    patch_s: torch.Tensor
    hu_delta: torch.Tensor


class ARME(DeltaFusionClassifier):
    """Shared E10 global DeltaFusion plus a patient-level local residual."""

    def __init__(self, group, pretrained=False):
        if group not in tuple(f'G{i}' for i in range(2, 10)):
            raise ValueError(f'unsupported ARME++ group {group}')
        super().__init__(pretrained=pretrained)
        self.group = group
        with torch.random.fork_rng(devices=[]):
            self.ncct_roi = projection()
            self.scta_roi = projection()
            self.region_encoder = nn.Sequential(
                nn.LayerNorm(384), nn.Linear(384, 128), nn.GELU())
            self.local_dropout = nn.Dropout(0.15)
            self.local_output = nn.Linear(128, 1)
            nn.init.zeros_(self.local_output.weight)
            nn.init.zeros_(self.local_output.bias)
            if group in ('G3', 'G4', 'G7', 'G8', 'G9'):
                self.outer_attention = GatedAttention()
            if group in ('G5',):
                self.patch_attention = GatedAttention()
            if group in ('G8', 'G9'):
                self.inner_attention = GatedAttention()

    @property
    def uses_global_bce(self):
        return self.group in ('G4', 'G6', 'G9')

    def encode_pair(self, ncct, scta, hu_delta):
        if ncct.shape != scta.shape or ncct.shape != hu_delta.shape:
            raise ValueError('NCCT, V5 sCTA and raw HU Delta must be aligned')
        if ncct.shape[1:] != (1, *DHW):
            raise ValueError(f'expected aligned [B,1,{DHW}] inputs')
        left = self.backbone(ncct, is_training=True)
        right = self.backbone(scta, is_training=True)
        cls_n, patch_n = left['x_norm_clstoken'], left['x_norm_patchtokens']
        cls_s, patch_s = right['x_norm_clstoken'], right['x_norm_patchtokens']
        expected_patches = (len(ncct), 1400, 864)
        if (cls_n.shape != (len(ncct), 864) or cls_s.shape != (len(ncct), 864)
                or patch_n.shape != expected_patches or patch_s.shape != expected_patches):
            raise RuntimeError('official FlexiCT-3D token layout differs from the frozen protocol')
        return PairFeatures(cls_n, cls_s, patch_n, patch_s, hu_delta)

    def global_logit(self, pair, dropout=True):
        base = torch.cat((pair.cls_n, pair.cls_s), dim=1)
        enhancement = self.delta_projection(self.delta_pool(pair.hu_delta).flatten(1))
        enhancement = enhancement * self.delta_gate(base)
        global_features = torch.cat((base, enhancement), dim=1)
        if not dropout:
            global_features = self.head[0](global_features)
            global_features = self.head[1](global_features)
            global_features = self.head[2](global_features)
            global_features = self.head[4](global_features)
        else:
            global_features = self.head(global_features)
        return global_features.squeeze(1).float()

    def _regional_tokens(self, pair, weights):
        batch = len(pair.cls_n)
        if weights.shape != (batch, *GRID):
            raise ValueError('ROI occupancy weights do not match the audited patch grid')
        with torch.autocast(weights.device.type, enabled=False):
            occupancy = weights.float().reshape(batch, GRID[0], -1)
            mass = occupancy.sum(dim=-1)
            patch_n = pair.patch_n.float().reshape(batch, *GRID, 864).reshape(batch, GRID[0], -1, 864)
            patch_s = pair.patch_s.float().reshape(batch, *GRID, 864).reshape(batch, GRID[0], -1, 864)
            denominator = mass.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)
            region_n = (occupancy.unsqueeze(-1) * patch_n).sum(dim=2) / denominator
            region_s = (occupancy.unsqueeze(-1) * patch_s).sum(dim=2) / denominator
            valid = mass > 0
            region_n = torch.where(valid.unsqueeze(-1), region_n, torch.zeros_like(region_n))
            region_s = torch.where(valid.unsqueeze(-1), region_s, torch.zeros_like(region_s))
        return region_n, region_s, mass, valid, occupancy, patch_n, patch_s

    def _regional_hidden(self, region_n, region_s, valid):
        hidden = encode_local(region_n, region_s, self.ncct_roi, self.scta_roi, self.region_encoder)
        return hidden * valid.unsqueeze(-1).to(hidden.dtype)

    def _outer_weights(self, hidden, mass, valid, disable_attention=False):
        if self.group in ('G2', 'G6') or disable_attention:
            scores = torch.zeros_like(mass)
            use_prior = True
        elif self.group == 'G7':
            scores = self.outer_attention(hidden).float()
            use_prior = False
        else:
            scores = self.outer_attention(hidden).float()
            use_prior = True
        return masked_softmax(scores, valid, mass if use_prior else None)

    def _flat_patch_hidden(self, pair):
        batch = len(pair.cls_n)
        patch_n = pair.patch_n.float()
        patch_s = pair.patch_s.float()
        return encode_local(patch_n, patch_s, self.ncct_roi, self.scta_roi, self.region_encoder)

    def local_evidence(self, pair, weights, *, disable_inner=False, disable_outer=False,
                       force_zero_scores=False, return_details=False):
        region_n, region_s, mass, valid_region, occupancy, patch_n, patch_s = self._regional_tokens(pair, weights)
        details = {'region_mass': mass, 'region_valid': valid_region}

        if self.group == 'G5':
            patch_hidden = self._flat_patch_hidden(pair)
            flat_weight = occupancy.reshape(len(pair.cls_n), -1)
            flat_valid = flat_weight > 0
            if force_zero_scores:
                score = torch.zeros_like(flat_weight)
            else:
                score = self.patch_attention(patch_hidden).float()
            attention = masked_softmax(score, flat_valid, flat_weight)
            pooled = (attention.unsqueeze(-1) * patch_hidden.float()).sum(dim=1)
            details.update(instance_attention=attention, instance_valid=flat_valid,
                           instance_hidden=patch_hidden, instance_mass=flat_weight)
        elif self.group in ('G8', 'G9'):
            batch = len(pair.cls_n)
            patch_hidden = encode_local(
                patch_n.reshape(batch, GRID[0] * GRID[1] * GRID[2], 864),
                patch_s.reshape(batch, GRID[0] * GRID[1] * GRID[2], 864),
                self.ncct_roi, self.scta_roi, self.region_encoder)
            patch_hidden = patch_hidden.reshape(batch, GRID[0], -1, 128)
            patch_valid = occupancy > 0
            if disable_inner or force_zero_scores:
                inner_scores = torch.zeros_like(occupancy)
            else:
                inner_scores = self.inner_attention(patch_hidden).float()
            inner = masked_softmax(inner_scores, patch_valid, occupancy)
            with torch.autocast(weights.device.type, enabled=False):
                pooled_n = (inner.unsqueeze(-1) * patch_n).sum(dim=2)
                pooled_s = (inner.unsqueeze(-1) * patch_s).sum(dim=2)
            hidden = self._regional_hidden(pooled_n, pooled_s, valid_region)
            if disable_outer or force_zero_scores:
                outer_scores = torch.zeros_like(mass)
                outer = masked_softmax(outer_scores, valid_region, mass)
            else:
                outer_scores = self.outer_attention(hidden).float()
                outer = masked_softmax(outer_scores, valid_region, mass)
            pooled = (outer.unsqueeze(-1) * hidden.float()).sum(dim=1)
            details.update(inner_attention=inner, inner_scores=inner_scores,
                           outer_attention=outer, outer_scores=outer_scores,
                           patch_valid=patch_valid, patch_hidden=patch_hidden,
                           region_hidden=hidden)
        else:
            hidden = self._regional_hidden(region_n, region_s, valid_region)
            if force_zero_scores:
                attention = masked_softmax(torch.zeros_like(mass), valid_region, mass)
            else:
                attention = self._outer_weights(hidden, mass, valid_region, disable_outer)
            pooled = (attention.unsqueeze(-1) * hidden.float()).sum(dim=1)
            details.update(region_attention=attention, region_hidden=hidden)

        details['pooled_hidden'] = pooled
        return (pooled, details) if return_details else pooled

    def logits(self, pair, weights, *, local_seed=None, dropout=True, disable_inner=False,
               disable_outer=False, force_zero_scores=False, global_only=False, return_details=False):
        z_global = self.global_logit(pair, dropout=dropout)
        if global_only:
            zero = torch.zeros_like(z_global)
            return (z_global, z_global, zero, {}) if return_details else (z_global, z_global, zero)
        pooled, details = self.local_evidence(
            pair, weights, disable_inner=disable_inner, disable_outer=disable_outer,
            force_zero_scores=force_zero_scores, return_details=True)
        if local_seed is not None and dropout:
            device_index = pooled.device.index if pooled.is_cuda else None
            with torch.random.fork_rng(devices=[device_index] if device_index is not None else []):
                torch.manual_seed(int(local_seed))
                if pooled.is_cuda:
                    torch.cuda.manual_seed(int(local_seed))
                z_local = self.local_output(self.local_dropout(pooled)).squeeze(-1).float()
        elif dropout:
            z_local = self.local_output(self.local_dropout(pooled)).squeeze(-1).float()
        else:
            z_local = self.local_output(pooled).squeeze(-1).float()
        has_roi = details['region_valid'].any(dim=1)
        z_local = torch.where(has_roi, z_local, torch.zeros_like(z_local))
        z_final = z_global + z_local
        if return_details:
            details['local_logit'] = z_local
            return z_final, z_global, z_local, details
        return z_final, z_global, z_local

    def forward(self, ncct, scta, hu_delta, weights):
        pair = self.encode_pair(ncct, scta, hu_delta)
        return self.logits(pair, weights)[0]


def global_state_sha256(model):
    digest = __import__('hashlib').sha256()
    prefixes = ('backbone.', 'delta_projection.', 'delta_gate.', 'head.')
    for name, value in model.state_dict().items():
        if name.startswith(prefixes):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

