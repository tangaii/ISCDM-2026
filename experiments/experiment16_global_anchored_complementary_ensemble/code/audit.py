"""Audit frozen E16 inputs and compatibility without opening old or new test data."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
E10 = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E12 = ROOT / 'experiments/experiment12_matched_domain_branch_audit_ncct_complement'
E14 = ROOT / 'experiments/experiment14_residual_aorta_deltafusion'
E15 = ROOT / 'experiments/experiment15_global_preserved_aortic_learning'
sys.path.insert(0, str(E10 / 'code/classifier'))
import common
import train_classifier


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_record(path: Path):
    return {'path': str(path.resolve()), 'size_bytes': path.stat().st_size, 'sha256': sha256(path)}


def check_cohort_predictions(path: Path, expected_n: int, expected_folds: bool):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    ids = [row['case_id'] for row in records]
    if len(records) != expected_n or len(set(ids)) != expected_n:
        raise ValueError(f'{path} does not contain exactly {expected_n} unique cases')
    if expected_folds and any(not row.get('fold') for row in records):
        raise ValueError(f'{path} lacks a fold identity')
    if any(not 0 <= float(row['probability']) <= 1 for row in records):
        raise ValueError(f'{path} contains an invalid probability')
    return {'n': len(records), 'case_ids_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
            'file': file_record(path)}


def append_summary(title: str, text: str):
    path = ROOT / '总结'
    lock_path = ROOT / '.experiment16_summary.lock'
    import fcntl
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = path.read_text(encoding='utf-8')
        if title in previous:
            return
        with path.open('a', encoding='utf-8') as out:
            out.write(f'\n\n## {title}\n\n{text.rstrip()}\n')
            out.flush()
            os.fsync(out.fileno())


def main():
    configs = E16 / 'configs'
    protocol = load(configs / 'protocol.json')
    protocol_sha = sha256(configs / 'protocol.json')
    if protocol_sha != (configs / 'protocol.sha256').read_text().split()[0]:
        raise ValueError('protocol SHA256 lock mismatch')

    e14_folds = E14 / 'configs/folds.json'
    folds_path = configs / 'folds.json'
    if sha256(e14_folds) != sha256(folds_path):
        raise ValueError('E16 folds do not match the audited E14 source')
    folds = load(folds_path)
    if len(folds['folds']) != 5 or len(set().union(*(set(f['held_ids']) for f in folds['folds']))) != 158:
        raise ValueError('frozen folds do not cover the 158 training patients exactly')
    held_ids = [case for fold in folds['folds'] for case in fold['held_ids']]
    if len(held_ids) != 158 or len(set(held_ids)) != 158:
        raise ValueError('frozen outer-held assignments are not a unique 158-case partition')

    e10_protocol = load(E10 / 'configs/protocol.json')
    e12_system = load(E12 / 'configs/final_system.json')
    members = {}
    expected_checkpoints = {503: 600, 1208: 800, 2026: 400}
    for seed, expected_steps in expected_checkpoints.items():
        directory = E10 / f'runs/G2_V5_DeltaFusion/seed{seed}'
        config = load(directory / 'config.json')
        training = load(directory / 'training.json')
        checkpoint = directory / 'best.pt'
        if (config['seed'] != seed or config['microbatch'] != 4 or config['precision'] != 'bf16'
                or config['effective_batch'] != 4 or config['backbone_lr'] != 8e-6
                or config['head_lr'] != 2e-4 or config['weight_decay'] != 0.05
                or training['status'] != 'COMPLETE' or training['best']['steps'] != expected_steps):
            raise ValueError(f'E10 System C signature/selected checkpoint does not match seed {seed}')
        role = f'classifier_{(503, 1208, 2026).index(seed)}'
        official = e12_system['weights'][role]
        if sha256(checkpoint) != official['sha256']:
            raise ValueError(f'E12 System C checkpoint hash differs for seed {seed}')
        if config['lineage']['generator_sha256'] != e10_protocol['classifier_lineage']['generator_sha256'] if 'classifier_lineage' in e10_protocol else False:
            raise ValueError(f'E10 generator lineage differs for seed {seed}')
        members[str(seed)] = {
            'path': str(checkpoint.resolve()), 'weight_sha256': sha256(checkpoint),
            'config_sha256': sha256(directory / 'config.json'), 'training_sha256': sha256(directory / 'training.json'),
            'checkpoint_signature': config, 'selected_checkpoint_steps': training['best']['steps'],
            'full_run_steps': training['steps'], 'full_epochs': training['epochs'],
            'microbatch': config['microbatch'], 'precision': config['precision'],
            'fixed_oof_epochs': {503: 15, 1208: 20, 2026: 10}[seed],
            'fixed_oof_updates': {503: 480, 1208: 640, 2026: 320}[seed],
            'initial_backbone_sha256': config['pretrained_sha256'],
        }

    # The E10 reader checks all 158 Train cache pairs and all 40 Val cache pairs.
    signature = train_classifier.lineage('V5', train_classifier.sha256(train_classifier.G1),
                                          train_classifier.sha256(train_classifier.REFINERS['V5']))
    train = train_classifier.samples('train', 'V5', signature)
    validation = train_classifier.samples('val', 'V5', signature)
    if len(train) != 158 or len(validation) != 40:
        raise ValueError('the audited E10 V5 paired caches are incomplete')

    old_e14 = load(E14 / 'configs/historical_evaluation_freeze.json')
    old_e15 = load(E15 / 'configs/historical_evaluation_freeze.json')
    permission_text = f"{old_e14.get('purpose', '')} {old_e15.get('purpose', '')}".lower()
    if 'descriptive' not in permission_text or 'only' not in permission_text:
        raise ValueError('historical use scope is not explicitly descriptive-only')
    old_access = {'status': 'HISTORICAL_DESCRIPTIVE_ONLY', 'development_gate_authorized': False,
                  'E14_permission_sha256': sha256(E14 / 'configs/historical_evaluation_freeze.json'),
                  'E15_permission_sha256': sha256(E15 / 'configs/historical_evaluation_freeze.json'),
                  'decision': 'No old_Test200 data or predictions will be used for candidate selection or deployment veto.'}

    prior_oof = {}
    for name, path in {
        'E14_G4': E14 / 'runs/OOF/G4/oof_predictions.csv',
        'E15_G1': E15 / 'runs/OOF/G1/oof_predictions.csv',
        'E15_G3': E15 / 'runs/OOF/G3/oof_predictions.csv',
        'E15_G5': E15 / 'runs/OOF/G5/oof_predictions.csv',
    }.items():
        prior_oof[name] = check_cohort_predictions(path, 158, True)

    official_rules = load(E12 / 'results/official_rules.json')
    result = {
        'status': 'PASS', 'audited_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'scope': 'minimum E16 dependency, lineage, cohort, and access audit',
        'protocol_sha256': protocol_sha, 'candidate_rules_sha256': sha256(configs / 'candidate_freeze.json'),
        'folds': {'path': str(folds_path.resolve()), 'sha256': sha256(folds_path),
                  'n_folds': 5, 'train_n': 158, 'held_unique_n': 158,
                  'excluded_duplicate_pairs': folds['exclusions']},
        'system_c_members': members, 'system_c_original_combination': 'mean of three FP64 member sigmoid probabilities',
        'v5_generator': {'status': 'fixed cache and signature verified', 'lineage': signature,
                         'train_cache_pairs': len(train), 'val_cache_pairs': len(validation),
                         'generator_training': 'not run'},
        'reused_oof_predictions': prior_oof, 'historical_permissions': old_access,
        'official_rule_audit': {'source': str((E12 / 'results/official_rules.json').resolve()),
                                'sha256': sha256(E12 / 'results/official_rules.json'),
                                'independent_ncct_or_decoupled_system_authority': official_rules.get('decoupled_g4d_system_c')},
        'new_Test80_access': False,
        'cohort_access': {'Train158': 'read for audited cache-pair verification and planned OOF training',
                          'Val40': 'read for audited cache-pair verification and frozen-model evaluation',
                          'old_Test200': 'not opened', 'new_Test80': 'not opened, enumerated, or accessed'},
        'local_git_metadata': 'absent',
        'remote_repository_head': '949b571b50b9be29c81e3d57d4cf10ff43d08bdc',
    }
    output = E16 / 'results/audit.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    state_path = E16 / 'run_state.json'
    state = load(state_path)
    state.update({'stage': 'AUDIT_PASS_FORMAL_TRAINING_READY', 'audit_sha256': sha256(output),
                  'updated_at': result['audited_at']})
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    append_summary('实验16协议与权限审计冻结（' + result['audited_at'] + '）',
        f"GACE协议SHA256 `{protocol_sha}`，五折与E14完全相同，SHA256 `{sha256(folds_path)}`。"
        f"核验E10 System C三个正式权重、600/800/400步检查点及microbatch 4、BF16训练签名，实际权重身份记录在`{output.relative_to(ROOT)}`。"
        f"E10现有Train158和Val40配对V5缓存均完成协议元数据审计。old_Test200既有授权仅覆盖冻结后的描述性评价，故E16开发门槛明确记为未授权，不会用作选优或否决。new_Test80未访问。")
    print(json.dumps({'status': 'PASS', 'audit': str(output), 'audit_sha256': sha256(output),
                      'protocol_sha256': protocol_sha, 'system_c_weights': len(members),
                      'reused_oof_systems': list(prior_oof), 'historical_gate': 'NOT_AUTHORIZED',
                      'new_Test80_access': False}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
