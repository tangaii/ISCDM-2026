"""Authorized cached HU loading, aligned photometric transforms and patch weights."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from geometry import slices
from settings import DHW, E09, GIB, GRID, ROOT, SPACING, drop, read_json, sha256, validate_identity

sys.path.append(str(E09 / 'code'))
from views import AIR, physical_view

DEV_AUDIT = ROOT / 'results/audit.json'
TEACHER_AUDIT = ROOT / 'results/teacher_audit.json'
OLD_AUDIT = ROOT / 'results/historical_audit.json'


def samples(split):
    audit = read_json(OLD_AUDIT if split == 'test' else DEV_AUDIT)
    if audit['status'] != 'PASS':
        raise ValueError(f'input audit has not passed for {split}')
    entry = audit['splits'][split]
    token_path = audit['token_weights']['path']
    if sha256(token_path) != audit['token_weights']['sha256']:
        raise ValueError('region-token cache identity changed')
    with np.load(token_path, allow_pickle=False) as data:
        if tuple(data['grid']) != GRID or data['weights'].shape[1:] != (2, *GRID):
            raise ValueError('compact region-token weight shape differs')
        tokens = {case: weights for kind, case, weights in zip(data['split'], data['case_id'], data['weights'])
                  if kind == split}
    if set(tokens) != set(entry['cases']) or len(tokens) != entry['n_expected']:
        raise ValueError(f'token cohort differs for {split}')
    import hashlib
    result = []
    for case, record in sorted(entry['cases'].items()):
        for key in ('ncct', 'v5'):
            validate_identity(record[key]['path'], record[key], hash_content=False)
        weights = tokens[case]
        if (hashlib.sha256(weights.tobytes()).hexdigest() != record['region_weights_sha256']
                or not np.isfinite(weights).all() or not (weights.sum(axis=(1, 2, 3)) > 0).all()):
            raise ValueError(f'bad soft occupancy for {case}')
        result.append({**record, 'weights': weights})
    return result


def raw_pair(sample, release=False):
    region = slices(sample['bounds'])
    volumes = []
    for modality in ('ncct', 'v5'):
        path = Path(sample[modality]['path'])
        view = np.load(path, mmap_mode='r', allow_pickle=False)
        volumes.append(np.array(view[region], order='C', copy=True))
        del view
        if release:
            drop(path)
    return np.stack(volumes)


def raw_teacher(train, workers=3):
    """Keep only cropped real CTA in RAM for this job, never publish it as an E13 artifact."""
    records = read_json(TEACHER_AUDIT)
    if records['status'] != 'PASS' or set(records['splits']['train']['cases']) != {s['case_id'] for s in train}:
        raise ValueError('Teacher requires complete matched Train158 original CTA proof')
    source = records['splits']['train']['cases']

    def cropped(sample):
        proof = source[sample['case_id']]
        if proof['paired_source'] != sample['source'] or proof['bounds'] != sample['bounds']:
            raise ValueError('Teacher record is off the audited paired crop')
        path = Path(proof['cta']['path'])
        validate_identity(path, proof['cta'], hash_content=False)
        canonical = nib.as_closest_canonical(nib.load(path, mmap=True))
        view, bounds = physical_view(canonical.dataobj, canonical.header.get_zooms()[:3])
        if [list(pair) for pair in bounds] != sample['bounds']:
            raise ValueError(f'unexpected real CTA bounds for {sample["case_id"]}')
        outcome = np.array(view[slices(bounds)][None], copy=True)
        del canonical, view
        drop(path)
        return outcome

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(cropped, train))


def flips_from_seed(seed):
    rng = np.random.default_rng(seed)
    return tuple(axis for axis in (-1, -2) if rng.random() < .5)


def image_effects(pair, rng, source_spacing_z, stress=None):
    """Acquisition PSF and HU perturbations on a fixed spatial grid."""
    thickness_selected = stress == 'thickness' or (stress is None and rng.random() < .35)
    if thickness_selected and pair.shape[2] > 2:
        target_spacing = 3.5 if stress else rng.uniform(2.4, 4.0)
        spacing_mm = max(float(target_spacing), source_spacing_z * 1.2)
        depth = max(2, round(pair.shape[2] * SPACING / spacing_mm))
        original = pair.shape[2:]
        pair = F.avg_pool3d(F.pad(pair, (0, 0, 0, 0, 1, 1), mode='replicate'), (3, 1, 1), stride=1)
        pair = F.interpolate(pair, size=(depth, *original[1:]), mode='trilinear', align_corners=False)
        pair = F.interpolate(pair, size=original, mode='trilinear', align_corners=False)
    blur_selected = stress == 'blur' or (stress is None and rng.random() < .25)
    if blur_selected and min(pair.shape[2:]) > 2:
        blurred = F.avg_pool3d(F.pad(pair, (1, 1, 1, 1, 1, 1), mode='replicate'), 3, stride=1)
        pair = torch.lerp(pair, blurred, .35 if stress else float(rng.uniform(.15, .45)))
    if stress == 'noise_gain':
        pair = pair * 1.07 + 45.
    elif stress is None and rng.random() < .60:
        pair = pair * float(rng.uniform(.90, 1.10)) + float(rng.uniform(-65, 65))
    if stress == 'noise_gain' or (stress is None and rng.random() < .45):
        generator = torch.Generator(device=pair.device).manual_seed(int(rng.integers(2**31)))
        scale = 22. if stress else float(rng.uniform(7, 30))
        correlated = torch.randn(pair[:, :1].shape, device=pair.device, generator=generator)
        independent = torch.randn(pair.shape, device=pair.device, generator=generator)
        pair = pair + scale * (.8 * correlated + .6 * independent)
    return pair


def prepare(raw, bounds, weights, device, source_spacing_z, seed=None, flips=None, stress=None):
    pair = torch.from_numpy(raw).to(device=device, dtype=torch.float32).unsqueeze(0)
    axes = () if seed is None else flips_from_seed(seed)
    if flips is not None:
        axes = flips
    if seed is not None or stress is not None:
        rng = np.random.default_rng(seed)
        rng.random(2)
        pair = image_effects(pair, rng, source_spacing_z, stress=stress)
    prepared = []
    clip = (3000.,) if pair.shape[1] == 1 else (1000., 3000.)
    for hu, upper in zip(pair[0], clip):
        clipped = hu.clamp(AIR, upper)
        std, mean = torch.std_mean(clipped, correction=0)
        normalized = (clipped - mean) / std.clamp_min(1e-6)
        full = normalized.amin().expand(DHW).clone()
        full[slices(bounds)] = normalized
        prepared.append(full)
    stacked = torch.stack(prepared).unsqueeze(1)
    regions = torch.as_tensor(weights, device=device)
    if axes:
        stacked = torch.flip(stacked, axes)
        regions = torch.flip(regions, axes)
    return stacked, regions


def case_input(sample, device, seed=None, flips=None, stress=None, release=False, raw=None):
    source = raw_pair(sample, release) if raw is None else raw
    return prepare(source, sample['bounds'], sample['weights'], device, sample['row']['spacing_z'],
                   seed=seed, flips=flips, stress=stress)


def release_caches(records):
    for sample in records:
        for key in ('ncct', 'v5'):
            drop(sample[key]['path'])

