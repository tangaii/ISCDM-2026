"""Read audited HU views and transform paired images, Delta and NCCT token weights."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from audit import DEV, FOLDS, UPSTREAM_CTA, expected_cache, historical_permission, read_token_entries
from settings import DATA, DHW, E13, E14, UPSTREAM_PROTOCOL, SPACING, check_ref, digest, drop, geometry, read_json, require, sha256, upstream
from views import AIR, physical_view

legacy = upstream(E13 / 'code/data.py', 'e13_data')
flip_axes = legacy.flips_from_seed


@lru_cache(maxsize=3)
def samples(split):
    require(split in ('train', 'val', 'test'), 'unauthorized classification cohort')
    historical = split == 'test'
    if historical:
        historical_permission()
    if historical:
        audit = read_json(E14 / 'results/historical_audit.json')
    else:
        audit = read_json(DEV)
    require(audit['status'] == 'PASS', 'upstream classification lineage audit has not passed')
    require(audit['protocol_sha256'] == sha256(UPSTREAM_PROTOCOL), 'E14 upstream audit protocol changed')
    prior = read_json(check_ref(audit['e13_audit']))
    cases = prior['splits'][split]['cases']
    require(digest(cases) == audit['splits'][split]['case_records_sha256'], 'case identity changed')
    tokens = read_token_entries(prior, ('test',) if historical else ('train', 'val'))
    result = []
    for case, record in sorted(cases.items()):
        for key in ('ncct', 'v5'):
            item = record[key]
            path = check_ref(item, expected_cache(split, case, key, item), content=False)
            stamp = path.stat()
            if stamp.st_size != item['size'] or stamp.st_mtime_ns != item['mtime_ns']:
                check_ref(item, path)
        result.append({**record, 'weights': tokens[split, case]})
    return result


def cohort(fold=None):
    train = samples('train')
    if fold is None:
        return train, samples('val')
    split = read_json(check_ref(read_json(DEV)['folds']))
    part = split['folds'][fold-1]
    assert part['fold'] == fold
    lookup = {s['case_id']: s for s in train}
    fit, held = ([lookup[case] for case in part[name]] for name in ('train_ids', 'held_ids'))
    require({s['row']['patient_group'] for s in fit}.isdisjoint(s['row']['patient_group'] for s in held),
            'outer train and held patient groups overlap')
    return fit, held


def raw_pair(sample, release=False):
    crop = geometry.slices(sample['bounds'])
    pieces = []
    for key in ('ncct', 'v5'):
        path = Path(sample[key]['path'])
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        pieces.append(np.array(data[crop], copy=True, order='C'))
        del data
        if release:
            drop(path)
    return np.stack(pieces)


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
    crop = geometry.slices(bounds)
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


def case_input(sample, device, seed=None, flips=None, stress=None, raw=None, release=False):
    raw = raw_pair(sample, release=release) if raw is None else raw
    return prepare(raw, sample['bounds'], sample['weights'], device, sample['row']['spacing_z'],
                   seed, flips, stress)


def prepare_teacher(sample, raw, device, seed=None, flips=None):
    return legacy.prepare(raw, sample['bounds'], sample['weights'], device, sample['row']['spacing_z'],
                          seed=seed, flips=flips)


def read_cta(sample, proofs):
    case = sample['case_id']
    record = proofs[case]
    require(record['paired_source'] == sample['source'] and record['bounds'] == sample['bounds'],
            f'CTA does not correspond to the approved NCCT crop for {case}')
    path = check_ref(record['cta'], DATA / 'train/enhance' / f'{case}_enhance.nii.gz', content=False)
    image = nib.as_closest_canonical(nib.load(path, mmap=True))
    view, bounds = physical_view(image.dataobj, image.header.get_zooms()[:3])
    require([list(x) for x in bounds] == sample['bounds'], f'CTA bounds differ for {case}')
    raw = np.array(view[geometry.slices(bounds)][None], dtype=np.float32, copy=True)
    del image, view
    drop(path)
    return raw


def cta_proofs():
    audit = read_json(DEV)
    proof = read_json(check_ref(audit['teacher']['audited_cta'], UPSTREAM_CTA))
    require(audit['teacher']['status'] == proof['status'] == 'PASS' and set(proof['splits']) == {'train'},
            'real CTA is authorized only for training')
    return proof['splits']['train']['cases']


def crop_ctas(fit):
    proofs = cta_proofs()
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(lambda sample: read_cta(sample, proofs), fit))
