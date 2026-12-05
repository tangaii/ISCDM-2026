"""Common model loading, final-checkpoint validation and fixed-threshold metrics."""
from __future__ import annotations

import sys

import numpy as np
from scipy.special import expit
import torch

from data import case_input
from model import AAER, ARCHITECTURE, Teacher
from settings import E12, atomic_csv, atomic_json, drop, sha256

sys.path.insert(0, str(E12 / 'code'))
from classification_metrics import metrics, score
sys.path.pop(0)


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


def torch_runtime():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def checkpoint_model(path, device, expected_sha=None):
    if expected_sha is not None and sha256(path) != expected_sha:
        raise ValueError(f'checkpoint checksum differs for {path}')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    config = state['config']
    if state['step'] != 600 or config['architecture'] != ARCHITECTURE:
        raise ValueError(f'expected independently loadable step-600 checkpoint: {path}')
    model = Teacher() if config['group'] == 'Teacher' else AAER(config['features'])
    model.load_state_dict(state['model'], strict=True)
    del state
    drop(path)
    return model.to(device).eval(), config


def measure(rows):
    y = [row['label'] for row in rows]
    result = metrics(y, [row['probability'] for row in rows])
    result.update(positive=int(sum(y)), negative=len(y) - int(sum(y)))
    if result['auroc'] is not None:
        result['reference_composite'] = score(result)
    return result


def make_row(sample, logit):
    logit = float(logit)
    p = float(expit(logit))
    if not np.isfinite([logit, p]).all():
        raise ValueError(f'nonfinite prediction for {sample["case_id"]}')
    return {'case_id': sample['case_id'], 'label': sample['row']['label'], 'probability': p,
            'predicted_label_0_5': int(p >= .5), 'logit': logit}


@torch.inference_mode()
def predict(model, data, device, stress=None, masks=False):
    outputs = {'full': []}
    if masks:
        outputs.update({name: [] for name in model.active})
    model.eval()
    for index, sample in enumerate(data):
        images, weights = case_input(sample, device, seed=None if stress is None else 942801 + index,
                                     flips=(), stress=stress)
        with amp(device):
            evidence = model.encode_pair(images[0:1], images[1:2], weights[None])
            logits = [model.classify_evidence(evidence, () if name == 'full' else (name,))
                      for name in outputs]
        values = torch.cat(logits).float().tolist()
        for name, logit in zip(outputs, values):
            outputs[name].append(make_row(sample, logit))
    return outputs


def publish(output, name, rows, **metadata):
    atomic_csv(output / f'{name}_predictions.csv', rows)
    result = measure(rows)
    atomic_json(output / f'{name}_metrics.json', {'status': 'COMPLETE', 'metrics': result, **metadata})
    return result

