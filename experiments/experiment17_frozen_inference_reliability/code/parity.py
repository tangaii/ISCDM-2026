"""Run E11's frozen classifier kernel directly and compare it with E17 receipts."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.special import expit

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
E11_CODE = ROOT / 'experiments/experiment11_v5_refinement_domain_robust_diagnosis/code'
E12_CONFIG = ROOT / 'experiments/experiment12_matched_domain_branch_audit_ncct_complement/configs/final_system.json'
G2 = E17 / 'runs/G2_val40'
PARITY_CASES = ['CT202212051043', 'CT202307251860']
sys.dont_write_bytecode = True
sys.path.insert(0, str(E11_CODE))
import final_inference as e11  # noqa: E402
import nibabel as nib  # noqa: E402


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def compare():
    cfg, weights = e11.verify_config(E12_CONFIG)
    device = torch.device('cuda:0')
    e11.torch_runtime()
    torch.cuda.set_device(device)
    models = e11.load_classifiers(cfg, weights, device)
    rows = []
    for case_id in PARITY_CASES:
        receipt = load_json(G2 / 'cases' / f'{case_id}.json')
        source = Path(receipt['source_path'])
        scta = Path(receipt['scta_path'])
        # This is the original E11 classify() function, with the same frozen model
        # objects that the production entry imports. No historical probability is read.
        started = time.monotonic()
        direct = e11.classify(cfg, models, device, source, {'V5': scta})
        direct_seconds = time.monotonic() - started
        stored = receipt['classification']
        direct_members = list(direct['member_logits'])
        e17_members = list(stored['member_logits'])
        if direct_members != e17_members:
            raise ValueError(f'member order differs for {case_id}')
        member_logit_diffs = {name: abs(float(direct['member_logits'][name]) - float(stored['member_logits'][name]))
                              for name in direct_members}
        member_prob_diffs = {name: abs(float(expit(np.float64(direct['member_logits'][name])))
                                        - float(stored['member_probabilities'][name]))
                             for name in direct_members}
        final_diff = abs(float(direct['probability']) - float(stored['probability']))
        preprocessing = {
            'ncct': {'e11_hash': direct['ncct_view_hu_sha256'], 'e17_hash': stored['ncct_view_hu_sha256']},
            'V5': {'e11_hash': direct['class_views']['V5'], 'e17_hash': stored['class_views']['V5']},
        }
        bounds_equal = [list(pair) for pair in direct['bounds']] == [list(pair) for pair in stored['bounds']]
        row = {
            'case_id': case_id,
            'ncct_sha256': sha256(source), 'scta_sha256': sha256(scta),
            'scta_shape': list(nib.load(str(scta), mmap=True).shape),
            'e11_direct_seconds': direct_seconds,
            'preprocessing': preprocessing,
            'bounds_e11': [list(pair) for pair in direct['bounds']], 'bounds_e17': stored['bounds'],
            'member_logit_abs_differences': member_logit_diffs,
            'member_probability_abs_differences': member_prob_diffs,
            'ensemble_probability_abs_difference': final_diff,
            'e11_member_logits': direct['member_logits'], 'e17_member_logits': stored['member_logits'],
            'e11_member_probabilities': {name: float(expit(np.float64(value)))
                                         for name, value in direct['member_logits'].items()},
            'e17_member_probabilities': stored['member_probabilities'],
            'e11_probability': direct['probability'], 'e17_probability': stored['probability'],
            'e11_prediction': direct['prediction'], 'e17_prediction': stored['prediction'],
            'pass': (preprocessing['ncct']['e11_hash'] == preprocessing['ncct']['e17_hash']
                     and preprocessing['V5']['e11_hash'] == preprocessing['V5']['e17_hash']
                     and bounds_equal and max(member_logit_diffs.values()) <= 1e-6
                     and final_diff <= 1e-6 and direct['prediction'] == stored['prediction']),
        }
        if not row['pass']:
            raise ValueError(f'E11 and E17 parity failed for {case_id}: {row}')
        rows.append(row)
    result = {
        'status': 'PASS', 'cases': rows, 'case_count': len(rows),
        'tolerance_frozen_before_measurement': {'member_logit_atol': 1e-6, 'probability_atol': 1e-6},
        'engine': str(E11_CODE / 'final_inference.py'),
        'new_entry': str(E17 / 'code/production_inference.py'),
        'used_historical_probabilities_as_inputs': False,
        'used_precomputed_probability_for_direct_e11': False,
        'new_Test80_accessed': False,
    }
    (E17 / 'results/parity.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'cases': [row['case_id'] for row in rows],
                      'max_logit_abs_difference': max(max(row['member_logit_abs_differences'].values()) for row in rows),
                      'max_probability_abs_difference': max(row['ensemble_probability_abs_difference'] for row in rows)},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    compare()
