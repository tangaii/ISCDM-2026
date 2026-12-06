"""Read immutable E14 fold/full Teacher ROI targets."""
from __future__ import annotations

from itertools import product
import torch

from settings import E14_CACHE, RESULTS, UPSTREAM_PROTOCOL, digest, read_json, require, sha256

FLIPS = tuple(tuple(axis for axis, active in zip((-1, -2), bits) if active)
              for bits in product((False, True), repeat=2))

def target_paths(seed, fold):
    base = E14_CACHE / 'teacher_targets' / ('full' if fold is None else f'fold{fold}')
    return base / f'seed{seed}.pt', base / f'seed{seed}.json'

def read_targets(seed, fit, fold):
    path, side = target_paths(seed, fold)
    manifest = read_json(side)
    require(manifest['status'] == 'COMPLETE' and manifest['seed'] == seed and manifest['fold'] == fold
            and manifest['ordered_fit_ids_sha256'] == digest([s['case_id'] for s in fit])
            and manifest['protocol_sha256'] == sha256(UPSTREAM_PROTOCOL)
            and tuple(map(tuple, manifest['flip_axes'])) == FLIPS
            and manifest['teacher_eval_mode'] and manifest['teacher_parameters_frozen']
            and not manifest['teacher_has_gradients']
            and sha256(path) == manifest['sha256'], 'immutable E14 Teacher target identity differs')
    audited = read_json(RESULTS/'audit.json')['teachers'][f'{fold or "full"}/{seed}']
    require(audited['manifest_sha256'] == sha256(side) and audited['target_sha256'] == manifest['sha256'],
            'Teacher target differs from E15 audited identity')
    packed = torch.load(path, map_location='cpu', weights_only=True)
    require(packed.shape == (len(fit), 4, 864) and packed.dtype == torch.float32 and torch.isfinite(packed).all().item(),
            'malformed E14 Teacher targets')
    return packed, manifest
