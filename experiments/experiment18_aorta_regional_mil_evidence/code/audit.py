"""Audit only the authorized Train158 and Val40 upstream development inputs."""
from __future__ import annotations

from collections import Counter
import hashlib
import json

import numpy as np

from e18_data import cohort, samples
from e18_settings import E13, E14, E15, RESULTS, atomic_json, digest, read_json, require, sha256, verify_protocol


def run_audit():
    protocol = verify_protocol()
    train = samples('train')
    val = samples('val')
    require(len(train) == 158 and len(val) == 40, 'audited development cohort sizes differ')
    train_ids = {sample['case_id'] for sample in train}
    val_ids = {sample['case_id'] for sample in val}
    train_groups = {sample['row']['patient_group'] for sample in train}
    val_groups = {sample['row']['patient_group'] for sample in val}
    require(len(train_ids) == len(train) and len(val_ids) == len(val)
            and train_ids.isdisjoint(val_ids) and train_groups.isdisjoint(val_groups),
            'development cohorts have duplicate or overlapping patient identity')
    require(Counter(sample['row']['label'] for sample in train) == {0: 80, 1: 78}
            and Counter(sample['row']['label'] for sample in val) == {0: 20, 1: 20},
            'authorized development label counts differ')
    folds_record = read_json(E15 / 'configs/folds.json')
    require(sha256(E15 / 'configs/folds.json') == protocol['oof']['fold_sha256'],
            'E15 fixed fold source SHA differs')
    folds = folds_record['folds']
    require([part['fold'] for part in folds] == [1, 2, 3, 4, 5], 'fold numbers differ')
    by_id = {sample['case_id']: sample for sample in train}
    held = []
    fold_counts = []
    for part in folds:
        train_part, held_part = set(part['train_ids']), set(part['held_ids'])
        require(train_part.isdisjoint(held_part) and train_part | held_part == train_ids,
                f'fold {part["fold"]} does not partition Train158')
        fit_patients = {by_id[case]['row']['patient_group'] for case in train_part}
        held_patients = {by_id[case]['row']['patient_group'] for case in held_part}
        require(fit_patients.isdisjoint(held_patients), f'fold {part["fold"]} leaks patient groups')
        require({by_id[case]['row']['label'] for case in held_part} == {0, 1},
                f'fold {part["fold"]} lacks a class')
        held.extend(part['held_ids'])
        fold_counts.append({
            'fold': part['fold'], 'train_n': len(train_part), 'held_n': len(held_part),
            'held_positive': sum(by_id[case]['row']['label'] for case in held_part),
            'held_negative': sum(1 - by_id[case]['row']['label'] for case in held_part),
            'train_ids_sha256': digest(sorted(train_part)),
            'held_ids_sha256': digest(sorted(held_part)),
        })
    require(len(held) == 158 and set(held) == train_ids, 'outer held folds do not cover Train158 exactly once')

    weight_records = []
    for split, records in (('train', train), ('val', val)):
        for sample in records:
            weight = np.asarray(sample['weights'][0], dtype=np.float32)
            require(weight.shape == (14, 10, 10) and np.isfinite(weight).all()
                    and np.all(weight >= 0) and np.any(weight > 0),
                    f'invalid active aortic token weights in {split}/{sample["case_id"]}')
            weight_records.append((split, sample['case_id'], float(weight.sum())))

    upstream_audit = read_json(E15 / 'results/audit.json')
    require(upstream_audit['status'] == 'PASS', 'E15 upstream audit is not passing')
    result = {
        'status': 'PASS', 'audited_at_bjt': __import__('datetime').datetime.now(
            __import__('zoneinfo').ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        'protocol_sha256': sha256(__import__('e18_settings').PROTOCOL),
        'cohorts': {
            'train': {'n': len(train), 'positive': 78, 'negative': 80,
                      'case_ids_sha256': digest(sorted(train_ids)),
                      'patient_groups_sha256': digest(sorted(train_groups))},
            'val': {'n': len(val), 'positive': 20, 'negative': 20,
                    'case_ids_sha256': digest(sorted(val_ids)),
                    'patient_groups_sha256': digest(sorted(val_groups))},
        },
        'fold_source': {'path': str(E15 / 'configs/folds.json'),
                        'sha256': sha256(E15 / 'configs/folds.json'), 'folds': fold_counts},
        'upstream': {
            'E13_audit_sha256': sha256(E13 / 'results/audit.json'),
            'E14_audit_sha256': sha256(E14 / 'results/audit.json'),
            'E15_audit_sha256': sha256(E15 / 'results/audit.json'),
            'fixed_generator': 'V5, existing audited cache only',
            'roi_cache': protocol['input']['roi_cache'],
            'roi_cache_sha256': protocol['input']['roi_cache_sha256'],
        },
        'identifiers': {
            'old_Test200_new_case_level_access': False,
            'new_Test80_access': False,
            'real_CTA_used_as_classifier_input': False,
            'V5_generator_retrained': False,
        },
        'token_weight_cases_checked': len(weight_records),
        'external_protocol': 'classifier-level OOF conditional on the frozen V5 generator',
    }
    atomic_json(RESULTS / 'audit.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(run_audit(), ensure_ascii=False, indent=2))

