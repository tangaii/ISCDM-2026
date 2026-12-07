"""Strict checkpoint loading and FP64 probability averaging for E18."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from e18_data import case_input, samples
from e18_settings import E15, GROUPS, RUNS, atomic_json, read_json, require, run_dir, sha256, verify_protocol
from arme_model import ARME


def torch_runtime():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def load_model(group, seed, device, fold=None, expected_sha=None):
    if group == 'G1':
        e15_code = str(E15 / 'code')
        if e15_code not in sys.path:
            sys.path.insert(0, e15_code)
        from prediction import load_model as load_e15_model
        return load_e15_model('G1', seed, device, fold)
    require(group in GROUPS, f'unknown model group {group}')
    output = run_dir(group, seed, fold)
    weight = output / 'best.pt'
    expected = expected_sha or read_json(output / 'checkpoint_verification.json')['weight_sha256']
    require(sha256(weight) == expected, f'checkpoint SHA256 changed: {weight}')
    config = read_json(output / 'config.json')
    protocol = verify_protocol()
    require(config['protocol_sha256'] == sha256(E15 / 'configs/protocol.json')
            and config['e18_protocol_sha256'] == sha256(protocol_path())
            and config['fold'] == fold and config['seed'] == seed and config['group'] == group,
            f'checkpoint training identity differs: {weight}')
    payload = torch.load(weight, map_location='cpu', weights_only=True, mmap=True)
    require(payload['config'] == config and payload['step'] == config['updates'],
            f'checkpoint payload differs: {weight}')
    model = ARME(group, pretrained=False)
    model.load_state_dict(payload['model'], strict=True)
    del payload
    return model.to(device).eval(), {**config, 'weight_sha256': expected, 'source': str(weight)}


def protocol_path():
    from e18_settings import PROTOCOL
    return PROTOCOL


@torch.inference_mode()
def predict(model, cohort, device, release=False, details=False):
    model.eval()
    output = []
    for sample in cohort:
        images, weights = case_input(sample, device, flips=(), release=release)
        images = images.unsqueeze(0)
        weights = weights.unsqueeze(0)
        with amp(device):
            pair = model.encode_pair(images[:, 0], images[:, 1], images[:, 2])
            if details:
                final, global_logit, local_logit, mechanism = model.logits(
                    pair, weights, dropout=False, return_details=True)
            else:
                final, global_logit, local_logit = model.logits(pair, weights, dropout=False)
                mechanism = None
        row = sample['row']
        values = (float(final.item()), float(global_logit.item()), float(local_logit.item()))
        if not np.isfinite(values).all():
            raise ValueError(f'nonfinite inference output for {sample["case_id"]}')
        probability = float(expit(np.float64(values[0])))
        record = {
            'case_id': sample['case_id'], 'label': int(row['label']),
            'patient_group': row['patient_group'], 'hospital': row['hospital'],
            'equipment': row['equipment'], 'spacing_z_mm': float(row['spacing_z']),
            'logit': values[0], 'probability': probability,
            'predicted_label_0_5': int(probability >= 0.5),
            'global_logit': values[1], 'global_probability': float(expit(np.float64(values[1]))),
            'local_logit': values[2], 'local_probability': float(expit(np.float64(values[2]))),
        }
        if details:
            record['_mechanism'] = mechanism
        output.append(record)
    return output


def ensemble_rows(cohort, members):
    require(len(members) == 2, 'E18 requires exactly two seed members')
    by_member = [{row['case_id']: row for row in rows} for rows in members]
    if any(len(mapping) != len(cohort) for mapping in by_member):
        raise ValueError('member prediction count differs from the cohort')
    result = []
    for sample in cohort:
        case = sample['case_id']
        first, second = (mapping[case] for mapping in by_member)
        if (first['label'] != second['label'] or first['patient_group'] != second['patient_group']
                or first['label'] != sample['row']['label']
                or first['patient_group'] != sample['row']['patient_group']):
            raise ValueError(f'paired member identity mismatch for {case}')
        probability = float(np.mean([np.float64(first['probability']), np.float64(second['probability'])], dtype=np.float64))
        global_probability = float(np.mean([np.float64(first['global_probability']), np.float64(second['global_probability'])], dtype=np.float64))
        result.append({
            'case_id': case, 'label': first['label'], 'patient_group': first['patient_group'],
            'hospital': first['hospital'], 'equipment': first['equipment'],
            'spacing_z_mm': first['spacing_z_mm'], 'seed503_logit': first['logit'],
            'seed1208_logit': second['logit'], 'probability': probability,
            'predicted_label_0_5': int(probability >= .5),
            'global_probability': global_probability,
            'local_residual_seed503': first['local_logit'],
            'local_residual_seed1208': second['local_logit'],
        })
    return result

