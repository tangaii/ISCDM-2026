"""Freeze the fixed-threshold shortlist and apply the E11 promotion gates."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from zoneinfo import ZoneInfo

from common import E11, ROOT, atomic_json, read_json
from runtime import LINEAGES, VERSION, audit_path, audited, checked_weights, identity, json_digest, sha256


RESULTS = ROOT / 'results'
CONFIGS = ROOT / 'configs'
SYSTEM_C = E11 / 'final_selection/system_C_v5_three_seed.json'
SYSTEM_A = E11 / 'final_selection/system_A.json'
G3A_REFERENCE = E11 / 'final_selection/historical_e09.json'
FALLBACK = 'System C'
DELTA_KEYS = ('auroc', 'score', 'acc', 'sen', 'spe', 'f1', 'brier')


def freeze_validation(values):
    protocol = read_json(CONFIGS / 'protocol.json')
    specs = protocol['selection']['candidates']
    eligible = ['System C', 'System A', 'E12-S1', 'E12-S2']
    order = sorted(eligible, key=lambda name: (-round(values[name]['score'], 12),
                    values[name]['logloss'], values[name]['brier'], len(specs[name]['members']), name))
    return {'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
            'split': 'Val40', 'n': 40, 'threshold': 0.5, 'protocol_sha256': sha256(CONFIGS / 'protocol.json'),
            'eligible_ranking': order, 'all_candidates': specs,
            'metrics': {name: values[name] for name in specs},
            'rule_not_verified': ['E12-S3'],
            'test_adaptation': 'No calibration, seed selection, threshold selection, or weight fitting'}


def check_system(config_file):
    config = read_json(config_file)
    members = config['classifier']['members']
    domain = config['generator']['domain']
    if {member['domain'] for member in members} != {domain}:
        raise ValueError(f'mismatched synthetic CTA domains in {config_file}')
    expected_combine = 'single' if len(members) == 1 else 'probability_mean'
    if config['classifier']['combine'] != expected_combine:
        raise ValueError(f'unexpected system combination rule in {config_file}')
    return config


def pinned_domains(frozen_systems, branch_audit):
    fusion = frozen_systems['System A']
    fusion_result = {}
    domain = fusion['generator']['domain']
    member, = fusion['classifier']['members']
    classifier_root = E11 / 'runs/G4-match/seed503'
    classifier_config = read_json(classifier_root / 'config.json')
    classifier_sha = fusion['weights'][member['role']]['sha256']
    published = read_json(classifier_root / 'test_metrics.json')['checkpoint']
    lineage = member['train_lineages'][domain]
    if (classifier_config['train_lineages'] != member['train_lineages']
            or member['checkpoint_signature_sha256'] != json_digest(classifier_config)
            or published['sha256'] != classifier_sha or published['path'] != fusion['weights'][member['role']]['path']
            or fusion['generator']['v5_share'] != lineage['v5_share'] or lineage['protocol'] != VERSION
            or (lineage['v5'] | lineage['g3a']) != {key: fusion['weights'][key]
                                                    for key in lineage['v5'] | lineage['g3a']}):
        raise ValueError('System A training and matched generation lineage disagree')
    for split in ('train', 'val', 'test'):
        manifest = audited(split, domain)
        plain = audited(split, 'NCCT')
        if (any(item['lineage'] != lineage or any(item[key] != plain[case][key]
                                                  for key in ('source', 'bounds', 'label', 'spacing_z'))
                for case, item in manifest.items())
                or (split != 'test' and classifier_config['cache_manifest_sha256'][f'{split}/{domain}']
                    != json_digest(manifest))):
            raise ValueError(f'System A matched cached lineage changed for {split}')
        path = audit_path(split, domain)
        fusion_result[split] = {**identity(path, sha256(path)), 'n': len(manifest)}

    reference = check_system(G3A_REFERENCE)
    g3a_weights = checked_weights(('g1', 'g3a_refiner'), reference['weights'])
    historical, = reference['classifier']['members']
    if (reference['generator']['domain'] != 'G3-A' or historical['train_lineages'] != LINEAGES['G3-A']
            or any(model['signature']['train_lineages']['G3-A'] != LINEAGES['G3-A']
                   for model in branch_audit['checkpoints'].values())):
        raise ValueError('historical G3-A generation and G2-C classification provenance disagree')
    return {'System A': {'lineage': lineage, 'cache_manifests': fusion_result, 'classifier': published,
                         'config': identity(SYSTEM_A, sha256(SYSTEM_A)), 'e12_probability': 'raw at 0.5'},
            'E12-S1': {'lineage': LINEAGES['V5'], 'models': ['G2-C-503', 'G2-C-1208']},
            'E12-S2': {'lineage': LINEAGES['G3-A'], 'models': ['G2-C-503', 'G2-C-1208'],
                       'generator_config': identity(G3A_REFERENCE, sha256(G3A_REFERENCE)),
                       'generation_weights': g3a_weights}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-validation', action='store_true')
    args = parser.parse_args()
    freeze_path = CONFIGS / 'candidate_freeze.json'
    if args.freeze_validation:
        val = read_json(RESULTS / 'val_candidate_metrics.json')
        atomic_json(freeze_path, freeze_validation(val))
        return
    measurements = read_json(RESULTS / 'candidate_metrics.json')
    frozen = read_json(freeze_path)
    if (frozen['protocol_sha256'] != sha256(CONFIGS / 'protocol.json')
            or any(result != measurements['splits']['val'][name] for name, result in frozen['metrics'].items())):
        raise ValueError('candidate protocol or Val40 results differ from the freeze')
    frozen_systems = {name: check_system(path) for name, path in (('System C', SYSTEM_C), ('System A', SYSTEM_A))}
    if frozen_systems['System C']['classifier']['calibration']['kind'] != 'raw':
        raise ValueError('fallback must use raw System C probabilities')
    domain_lineages = pinned_domains(frozen_systems, read_json(RESULTS / 'branch_audit.json'))
    historical = measurements['splits']['test']
    paired = read_json(RESULTS / 'paired_statistics.json')['splits']['test']
    baseline = historical[FALLBACK]
    records = {}
    for name, spec in frozen['all_candidates'].items():
        result = historical[name]
        delta = {key: result[key] - baseline[key] for key in DELTA_KEYS}
        gate = delta['score'] >= -1e-12 and delta['auroc'] >= -.001 - 1e-12
        status = ('RULE_NOT_VERIFIED' if name in frozen['rule_not_verified'] else 'COMPLETE')
        records[name] = {**spec, 'status': 'COMPLETE', 'rule_status': status, 'shared_scta': True,
                         'val': frozen['metrics'][name], 'old_test': result, 'old_test_delta_vs_System_C': delta,
                         'passes_old_test_gate': gate, 'comparison': paired.get(name, {}).get('vs_System_C')}
    promote = [name for name in frozen['eligible_ranking'] if name != FALLBACK
               and records[name]['passes_old_test_gate']]
    selected = promote[0] if promote else FALLBACK
    if selected != FALLBACK:
        raise ValueError(f'{selected} meets the gate but needs its own technically verified deployment configuration')
    weights = checked_weights(tuple(frozen_systems[selected]['weights']), frozen_systems[selected]['weights'])
    deployed = CONFIGS / 'final_system.json'
    source_digest = sha256(SYSTEM_C)
    if not deployed.is_file() or sha256(deployed) != source_digest:
        temporary = deployed.with_name(f'.{deployed.name}.{os.getpid()}.tmp')
        temporary.write_bytes(SYSTEM_C.read_bytes())
        temporary.replace(deployed)
    rule_path = RESULTS / 'official_rules.json'
    acceptance_path = RESULTS / 'inference_acceptance.json'
    acceptance = read_json(acceptance_path) if acceptance_path.is_file() else {}
    verified = (acceptance.get('status') == 'COMPLETE'
                and acceptance['configuration']['sha256'] == source_digest)
    for name, record in records.items():
        record['deployment_status'] = ('COMPLETE' if verified else 'PARTIAL') if name == selected else 'NO_GO'
    result = {
        'status': 'COMPLETE_WITH_LIMITATIONS',
        'selected': selected, 'fallback': FALLBACK, 'threshold': .5,
        'selection_reason': 'No eligible challenger met both historical development gates at fixed 0.5.',
        'validation_freeze': identity(freeze_path, sha256(freeze_path)),
        'old_test_gates': {'min_delta_score': 0, 'min_delta_auroc': -.001},
        'old_test_role': 'Historical development comparison, 200 previously used patients',
        'ranking': frozen['eligible_ranking'], 'candidates': records, 'weights': weights,
        'final_config': identity(deployed, source_digest),
        'source_config': identity(SYSTEM_C, source_digest),
        'official_rules': identity(rule_path, sha256(rule_path)),
        'matched_domain_provenance': domain_lineages,
        'generation_and_diagnosis_decoupled': False,
        'e12_s3': 'RULE_NOT_VERIFIED',
        'official_numeric_composite': None,
        'deployment_acceptance': 'COMPLETE' if verified else 'PARTIAL',
        'new_test80_accessed': False,
    }
    if verified:
        result['acceptance'] = identity(acceptance_path, sha256(acceptance_path))
    atomic_json(RESULTS / 'selection.json', result)
    print(f'{selected}, old development Score {baseline["score"]:.8f}')


if __name__ == '__main__':
    main()
