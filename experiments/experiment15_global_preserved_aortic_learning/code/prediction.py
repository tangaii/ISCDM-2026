"""Strict final checkpoint loading and deterministic FP64 probabilities."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from data import case_input
from metrics import log_mean_probability, make_rows, measure_rows
from model import RDeltaFusion
from settings import (ARCHITECTURE, E14, FLEXICT_SHA, GRID, PATCH, PREPROCESS, PROTOCOL, RESULTS,
                      atomic_csv, atomic_json, drop, read_json, require, run_dir, sha256)


def torch_runtime():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def load_model(group, seed, device, fold=None, expected_sha=None):
    if group == 'G1' and fold is None:
        record = read_json(RESULTS/'audit.json')['references'][f'full/G2/{seed}']
        path = Path(record['path'])
        require(sha256(path) == record['sha256'], 'reused E14 G2 weight changed')
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        require(state['step'] == 600 and state['config'] == read_json(path.with_name('config.json'))
                and sha256(path.with_name('config.json')) == record['config_sha256'], 'E14 G2 payload changed')
        model = RDeltaFusion(['aorta'])
        model.load_state_dict(state['model'], strict=True)
        del state
        drop(path)
        return model.to(device).eval(), {**record,'group':'G1','bounded_residual':False}
    out = run_dir(group, seed, fold)
    path = out/'best.pt'
    expected = expected_sha or read_json(out/'checkpoint_verification.json')['weight_sha256']
    require(sha256(path) == expected, f'checkpoint hash differs {path}')
    cfg = read_json(out/'config.json')
    expected_architecture = 'e15-gpal-frozen-local-v1' if group in ('G6A','G6B') else ARCHITECTURE
    require(cfg['architecture'] == expected_architecture and cfg['protocol_sha256'] == sha256(PROTOCOL)
            and cfg['backbone_sha256'] == FLEXICT_SHA and cfg['preprocess'] == PREPROCESS
            and (cfg['group'],cfg['seed'],cfg['fold'],cfg['updates']) ==
            (group,seed,fold,600 if fold is None else 480), f'checkpoint configuration differs {path}')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    require(state['config'] == cfg and state['step'] == cfg['updates'], 'checkpoint payload mismatch')
    if group in ('G6A','G6B'):
        from frozen_local import FrozenLocal
        model = FrozenLocal(cfg['frozen_base'])
        model.local.load_state_dict(state['model'], strict=True)
    else:
        model = RDeltaFusion(['aorta'])
        model.load_state_dict(state['model'], strict=True)
    del state
    drop(path)
    return model.to(device).eval(), {**cfg,'weight_sha256':expected,'source':str(path)}


def spatial_weights(sample, roi):
    coverage = []
    for bound, size in zip(sample['bounds'], GRID, strict=True):
        start = np.arange(size)*PATCH
        coverage.append(np.maximum(0, np.minimum(start+PATCH,bound[1])-np.maximum(start,bound[0])))
    valid = coverage[0][:,None,None]*coverage[1][None,:,None]*coverage[2][None,None,:] > 0
    aorta = sample['weights'][0]
    require(not np.any(aorta[~valid]), 'aortic weights on padding-only tokens')
    seed = 150315 + int(hashlib.sha256(sample['case_id'].encode()).hexdigest()[:8],16)
    shuffled = aorta.copy()
    shuffled[valid] = np.random.default_rng(seed).permutation(aorta[valid])
    return tuple(torch.as_tensor(w,device=roi.device,dtype=torch.float32)[None] for w in (shuffled,valid))


@torch.inference_mode()
def predict(model, cohort, device, bounded=False, spatial=False, release=False):
    from frozen_local import FrozenLocal
    model.eval()
    frozen = isinstance(model,FrozenLocal)
    values = {name:[] for name in ('full','global','raw_local','effective_local')}
    if spatial:
        values.update(shuffled=[],uniform=[])
    for sample in cohort:
        inp, w = case_input(sample, device, flips=(), release=release)
        with amp(device):
            encoded = model.encode_pair(*[x[None] for x in inp])
            def evaluate(weights):
                if frozen:
                    g, l = model.components_from_pair(encoded, weights)
                    return None, g, l, l
                return model.logits(model.pool_evidence(encoded,weights),bounded=bounded,dropout=False)

            full, base, raw, effective = evaluate(w[None])
            base, raw, effective = (float(z.item()) for z in (base,raw,effective))
            values['full'].append(float(log_mean_probability([base,raw])) if frozen else float(full.item()))
            values['global'].append(base)
            values['raw_local'].append(raw)
            values['effective_local'].append(effective)
            if spatial:
                for name, masked in zip(('shuffled','uniform'),spatial_weights(sample,w),strict=True):
                    z, g, l, _ = evaluate(masked)
                    values[name].append(float(log_mean_probability([g.item(),l.item()])) if frozen else float(z.item()))
    output = make_rows(cohort,values.pop('full'),**{f'{key}_logit':v for key,v in values.items()})
    for row in output:
        if frozen:
            row['probability'] = float(expit(np.asarray([row['global_logit'],row['raw_local_logit']],dtype=np.float64)).mean())
            row['predicted_label_0_5'] = int(row['probability'] >= .5)
        for key in values:
            row[f'{key}_probability'] = float(expit(np.float64(row[f'{key}_logit'])))
    return output


def publish(output, split, records, **metadata):
    output.mkdir(parents=True,exist_ok=True)
    atomic_csv(output/f'{split}_predictions.csv',records)
    measured = measure_rows(records)
    atomic_json(output/f'{split}_metrics.json',{'status':'COMPLETE','metrics':measured,**metadata})
    return measured
