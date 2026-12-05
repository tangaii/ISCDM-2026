"""Prepare native NCCT inference probes and seal the deployment decision before old_Test200."""
from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from audit import OLD_EVAL
from geometry import REGION_PROTOCOL, VIEW_PROTOCOL
from model import ARCHITECTURE
from settings import E07, E09, E10, E12, FLEXICT, FLEXICT_SHA, PROTOCOL, ROOT, SYSTEM_C, atomic_json, now, read_json, sha256

RESULTS = ROOT / 'results'
CONFIGS = ROOT / 'configs'
FIXTURES = RESULTS / 'inference_fixtures.json'
CANDIDATE = CONFIGS / 'aaer_candidate.json'


def fallback_config():
    checksum = sha256(SYSTEM_C)
    artifact = read_json(SYSTEM_C)
    if checksum != 'a65667befddd38acd614f47b314a3a9e19ab84ab7e75928f57d8b75a209b78dc':
        raise ValueError('E12 production System C configuration is no longer at the verified SHA256')
    return {'config': str(SYSTEM_C), 'config_sha256': checksum, 'entrypoint': artifact['entrypoint'],
            'original_acceptance': str(E12 / 'results/inference_acceptance.json')}


def prepare():
    audit = read_json(RESULTS / 'audit.json')
    validation = audit['splits']['val']['cases']
    chosen = []
    for label in (0, 1):
        fixture = next(case for _, case in sorted(validation.items())
                       if case['row']['label'] == label and case['v5_geometry_source'] == 'native_verified')
        chosen.append(fixture)
    fixtures = {case['case_id']: {'source': case['source'], 'native_v5': case['v5_origin']['native'],
                                 'native_v5_sidecar': case['v5_origin']['sidecar'],
                                 'prior_manifest': case['prior_manifest']} for case in chosen}
    atomic_json(FIXTURES, {'cohort': 'Val40', 'selection': 'First V5-native-verified case by ID in each class',
                           'cases': fixtures})
    selected = read_json(RESULTS / 'val_selection.json')
    research = selected['acceptance_challenger']
    if research is None:
        return
    fallback = fallback_config()
    source_record = read_json(SYSTEM_C)
    roles = source_record['weights']
    code = ['settings.py', 'geometry.py', 'model.py', 'data.py', 'prediction.py', 'inference.py', 'v5_bridge.py']
    members = []
    for seed in (503, 1208):
        folder = ROOT / f'runs/{research}/seed{seed}'
        checkpoint = folder / 'best.pt'
        verification = read_json(folder / 'checkpoint_verification.json')
        if verification['status'] != 'PASS' or sha256(checkpoint) != verification['checkpoint_sha256']:
            raise ValueError('the step-600 member has not been verified')
        members.append({'seed': seed, 'path': str(checkpoint), 'sha256': verification['checkpoint_sha256'],
                        'config_sha256': sha256(folder / 'config.json')})
    cfg = {'schema': 'e13.inference.v1', 'system': research, 'name': 'AAER', 'threshold': .5,
           'architecture': ARCHITECTURE, 'generator': 'V5', 'preprocess': VIEW_PROTOCOL,
           'region_protocol': REGION_PROTOCOL, 'fusion': 'equal probabilities',
           'inference_inputs': ['NCCT', 'V5', 'NCCT-derived aortic prior'],
           'training_protocol_sha256': sha256(PROTOCOL),
           'members': members, 'system_c': fallback, 'official_flexict': {'path': str(FLEXICT), 'sha256': FLEXICT_SHA},
           'source_code_sha256': {name: sha256(ROOT / 'code' / name) for name in code},
           'upstream_classifier_code': {str(path): sha256(path) for path in (
               E09 / 'code/views.py', E09 / 'code/delta_fusion.py', E09 / 'code/common.py',
               E07 / 'vendor/flexict/flexi_ct/models.py')},
           'v5_weights_sha256': {r: roles[r]['sha256'] for r in ('v2', 'v4', 'v5_refiner')},
           'prior_weights': {r: roles[r] for r in ('totalseg_crop', 'totalseg_fast')},
           'entrypoint': str(ROOT / 'code/inference.py')}
    atomic_json(CANDIDATE, cfg)


def launch(probe):
    base = ROOT / 'runs/acceptance'
    base.mkdir(parents=True, exist_ok=True)
    if probe == 'fallback':
        args = [ROOT / 'code/v5_bridge.py', 'fallback-probe', FIXTURES, base / 'system_c']
    else:
        if not CANDIDATE.exists():
            return
        args = [ROOT / 'code/inference.py', '--config', CANDIDATE, '--verified-fixtures', FIXTURES,
                '--output-dir', base / 'aaer']
        for case in read_json(FIXTURES)['cases'].values():
            args.extend(('--input', case['source']['path']))
    subprocess.run([sys.executable, '-B', *map(str, args)], check=True)


def as_table(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return {r['case_id']: r for r in csv.DictReader(stream)}


def verify_candidate(cases):
    cfg = read_json(CANDIDATE)
    file = ROOT / 'runs/acceptance/aaer/inference_record.json'
    result = read_json(file)
    if (result['config_sha256'] != sha256(CANDIDATE) or result['status'] != 'COMPLETE'
            or result['case_count'] != len(cases) or result['weights'] != cfg['members']
            or {r['case_id'] for r in result['cases']} != set(cases)):
        raise ValueError('incomplete independent AAER acceptance')
    group = cfg['system']
    validation = read_json(RESULTS / 'audit.json')['splits']['val']['cases']
    models = {seed: as_table(ROOT / f'runs/{group}/seed{seed}/val_predictions.csv') for seed in (503, 1208)}
    errors = []
    for item in result['cases']:
        key = item['case_id']
        v = validation[key]
        if (item['source'] != v['source'] or item['crop_bounds_dhw'] != v['bounds']
                or item['source_aorta_mask_sha256'] != v['prior_mask_sha256']
                or item['roi_source_ncct_sha256'] != v['source']['sha256']
                or item['region_weights_sha256'] != v['region_weights_sha256']):
            raise ValueError(f'independent prior or crop differs from the training protocol at {key}')
        for variant in ('ncct', 'v5'):
            cached = np.load(v[variant]['path'], mmap_mode='r', allow_pickle=False)
            if hashlib.sha256(np.ascontiguousarray(cached)).hexdigest() != item['view_hu_sha256'][variant]:
                raise ValueError(f'independent physical HU/geometry differs at {key}/{variant}')
        reference = np.mean([float(rows[key]['probability']) for rows in models.values()])
        error = abs(reference - item['probability'])
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError(f'independent AAER probability differs at {key}: {error:g}')
        errors.append(float(error))
    return {'status': 'PASS', 'candidate': cfg['system'], 'n_cases': len(cases),
            'max_abs_probability_difference_vs_Val40': max(errors),
            'native_geometry_hu_prior_and_probability_verified': True,
            'inference_record': str(file), 'inference_record_sha256': sha256(file),
            'generation': 'Verified existing native V5 reused; a clean V5 generation was unnecessary for the two audited cases.',
            'labels_or_historical_prediction_csv_supplied_to_inference': False}


def verify_fallback(cases):
    folder = ROOT / 'runs/acceptance/system_c/inference'
    file = folder / 'inference_record.json'
    result = read_json(file)
    config = fallback_config()
    if result['status'] != 'COMPLETE' or set(result['case_ids']) != set(cases) or result['config_sha256'] != config['config_sha256']:
        raise ValueError('System C did not independently merge all fixed NCCT cases')
    validation = as_table(E10 / 'results/G2_V5_ensemble/val_predictions.csv')
    errors = []
    for case, fixture in cases.items():
        item = read_json(folder / 'case' / f'{case}.json')
        p = item['classification']['probability']
        error = abs(float(validation[case]['probability']) - p)
        if (not np.isfinite(error) or error > 1e-6 or item['source'] != fixture['source']
                or item['output_sha256'] != fixture['native_v5']['sha256']):
            raise ValueError(f'System C independent results differ for {case}')
        errors.append(float(error))
    return {'status': 'PASS', 'n_cases': len(cases), 'max_abs_probability_difference_vs_Val40': max(errors),
            'inference_record': str(file), 'inference_record_sha256': sha256(file),
            'original_entrypoint': config['entrypoint'], 'generator': 'verified existing V5 cache',
            'labels_or_historical_prediction_csv_supplied_to_inference': False}


def seal():
    cases = read_json(FIXTURES)['cases']
    out = {'fixtures': str(FIXTURES), 'started_selection_from': 'Val40', 'tests': {}}
    verification = {'System C': verify_fallback}
    if CANDIDATE.is_file():
        verification['AAER'] = verify_candidate
    for label, test in verification.items():
        try:
            out['tests'][label] = test(cases)
        except (FileNotFoundError, RuntimeError, KeyError, ValueError) as err:
            out['tests'][label] = {'status': 'PARTIAL', 'reason': str(err)}
    atomic_json(RESULTS / 'inference_acceptance.json', out)
    val = read_json(RESULTS / 'val_selection.json')
    rules = read_json(RESULTS / 'official_rules.json')
    aaer = out['tests'].get('AAER', {})
    can_promote = bool(val['preferred_challenger'] and aaer.get('status') == 'PASS'
                       and aaer.get('candidate') == val['preferred_challenger']
                       and rules['status'] == 'PUBLIC_INPUT_RULE_VERIFIED'
                       and out['tests']['System C']['status'] == 'PASS')
    production = (read_json(CANDIDATE) if can_promote else
                  {'schema': 'e13.inference.v1', 'system': 'System C', 'threshold': .5, 'system_c': fallback_config()})
    destination = CONFIGS / 'final_system.json'
    atomic_json(destination, production)
    selection = {**val, 'final_system': production['system'], 'independent_acceptance': out['tests'],
                 'public_input_rule': rules['status'], 'config': str(destination), 'config_sha256': sha256(destination),
                 'fallback': fallback_config(), 'frozen_at': now(),
                 'reason': ('Prespecified Val40 and mechanism gates, independent acceptance and public inputs all passed.'
                            if can_promote else 'System C retained under the prespecified Val40 and acceptance gates.'),
                 'historical_development_used_for_selection': False}
    selection_path = RESULTS / 'final_selection.json'
    atomic_json(selection_path, selection)
    freeze = read_json(OLD_EVAL)
    freeze.update({'final_config_sha256': sha256(destination), 'deployment_selection_record_sha256': sha256(selection_path)})
    atomic_json(OLD_EVAL, freeze)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'aaer', 'fallback', 'seal'))
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'seal':
        seal()
    else:
        launch(args.stage)


if __name__ == '__main__':
    main()

