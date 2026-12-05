"""Strict checkpoint loading and deterministic E14 patient predictions."""
from __future__ import annotations

import numpy as np
import torch

from data import case_input
from metrics import make_rows, measure_rows
from model import RDeltaFusion, Teacher
from settings import ARCHITECTURE, FLEXICT_SHA, PREPROCESS, PROTOCOL, atomic_csv, atomic_json, drop, read_json, require, sha256


def torch_runtime():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def checkpoint(path, device, ref=None, verify=True):
    path = path.resolve(strict=True)
    config_path = path.with_name('config.json')
    check_path = path.with_name('best.sha256')
    expected = check_path.read_text().split()[0] if ref is None else ref['sha256']
    if verify:
        require(sha256(path) == expected, f'checkpoint SHA256 differs {path}')
    if ref is not None:
        require(sha256(config_path) == ref['config_sha256'], 'member training configuration changed')
    config = read_json(config_path)
    require(config['architecture'] == ARCHITECTURE and config['backbone_sha256'] == FLEXICT_SHA
            and config['preprocess'] == PREPROCESS and config['protocol_sha256'] == sha256(PROTOCOL),
            'checkpoint model or protocol differs')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    require(state['config'] == config and state['step'] == config['updates']
            and config['epochs'] == 15 and config['step_rule'] == 'fixed_final_epoch',
            f'expected the independently loadable fixed-final-weight artifact {path}')
    if ref is not None:
        require(config['group'] == ref['group'] and config['seed'] == ref['seed']
                and config['fold'] == ref.get('fold'), 'wrong model member lineage')
    model = Teacher() if config['group'] == 'Teacher' else RDeltaFusion(config['features'])
    model.load_state_dict(state['model'], strict=True)
    del state
    drop(path)
    return model.to(device).eval(), config


@torch.inference_mode()
def predict(model, cohort, device, stress=None, detail=False, release=False):
    model.eval()
    sets = {'full': []}
    if detail:
        sets.update(base=[], local=[], no_hu=[])
        if model.has_absolute:
            sets.update(no_absolute=[], absolute_gap=[])
    for index, sample in enumerate(cohort):
        inp, w = case_input(sample, device, seed=None if stress is None else 942801+index,
                            flips=(), stress=stress, release=release)
        with amp(device):
            args = [x[None] for x in inp]
            e = model.evidence(*args, w[None], diagnostics=detail)
            full, base, local = model.logits(e)
            values = [full]
            if detail:
                values.extend((base, local, model.logits(e, mask_hu=True)[0]))
                if model.has_absolute:
                    values.extend((model.logits(e, mask_delta=True)[0], e.delta_gap))
        for key, val in zip(sets, torch.cat(values).float().tolist(), strict=True):
            sets[key].append(val)
    return make_rows(cohort, sets.pop('full'), **{f'{name}_logit' if name != 'absolute_gap' else name: data
                                                 for name, data in sets.items()})


def publish(output, split, records, **metadata):
    atomic_csv(output / f'{split}_predictions.csv', records)
    stats = measure_rows(records)
    atomic_json(output / f'{split}_metrics.json', {'status': 'COMPLETE', 'metrics': stats, **metadata})
    return stats
