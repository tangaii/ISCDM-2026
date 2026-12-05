"""Verify the existing data lineage and seal authorized Train158/Val40 identities."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from settings import (CACHE, CONFIGS, COUNTS, DATA, DHW, E03, E05, E07, E08, E09, E10, E11, E12,
                      E13, E13_COMMIT, E13_G4, EXCLUDED, FLEXICT, FLEXICT_SHA, GRID, PROTOCOL,
                      RESULTS, SEEDS, SYSTEM_C, V5_ROLES, VIEW_PROTOCOL, append_summary, atomic_json,
                      check_ref, digest, geometry, identity, now, read_json, real_file, require,
                      rows, sha256, state)

UPSTREAM_DEV = E13 / 'results/audit.json'
UPSTREAM_CTA = E13 / 'results/teacher_audit.json'
UPSTREAM_OLD = E13 / 'results/historical_audit.json'
MANIFEST = E10 / 'configs/case_manifest.csv'
FOLDS = CONFIGS / 'folds.json'
FIXTURES = CONFIGS / 'cold_fixtures.json'
DEV = RESULTS / 'audit.json'
LOCK = CONFIGS / 'protocol.sha256'


def file_ref(path):
    return identity(path, sha256(path))


def expected_ncct(split, case):
    return DATA / split / 'plain' / f'{case}_plain_0000.nii.gz'


def expected_cache(split, case, key, record):
    domain, exp = ('NCCT', E08) if key == 'ncct' else ('V5', E10)
    standard = exp / 'runs/G0_preparation/classifier_1p5mm' / split / domain / f'{case}.npy'
    if Path(record['path']) == standard:
        return standard
    candidate = Path(record['path'])
    require(key == 'v5' and candidate.is_relative_to(E11 / 'runs/G0/v5_repairs')
            and case in candidate.name and candidate.suffix == '.npy',
            f'cache outside approved paths for {split}/{case}/{key}')
    return candidate


def check_case(split, case, case_record, row, weights, contract):
    require(re.fullmatch(r'[A-Za-z0-9-]+', case) is not None and case not in EXCLUDED,
            f'invalid or excluded case {case}')
    source = case_record['source']
    n = check_ref(source, expected_ncct(split, case), content=False)
    require(row['source_ncct'] == str(n) and row['patient_group'] == case_record['row']['patient_group']
            and int(row['label']) == case_record['row']['label'], f'fixed cohort identity differs for {case}')
    image = nib.load(n, mmap=True)
    shape, affine, spacing = geometry.canonical_geometry(image)
    bounds = geometry.crop_geometry(shape, spacing)[-1]
    require(bounds == case_record['bounds'] and list(image.shape) == case_record['native_shape_xyz']
            and np.allclose(image.affine, case_record['native_affine'], rtol=0, atol=1e-5)
            and abs(spacing[2] - case_record['row']['spacing_z']) <= 1e-4,
            f'NCCT physical geometry differs for {case}')
    for key in ('ncct', 'v5'):
        cache = case_record[key]
        path = check_ref(cache, expected_cache(split, case, key, cache))
        side = path.with_suffix('.json')
        if not side.is_file():
            side = Path(str(path) + '.json')
        meta = read_json(real_file(side, side))
        require(meta['source_path'] == str(n) and meta['source_stamp'] == [source['size'], source['mtime_ns']]
                and meta['bounds_dhw'] == bounds and meta['shape_dhw'] == list(DHW)
                and meta['cache_sha256'] == cache['sha256'] and meta['dtype'] == 'float32',
                f'classifier array metadata differs for {case}/{key}')
        if key == 'ncct':
            require(meta['native_shape_xyz'] == list(shape)
                    and np.allclose(meta['native_affine_ras'], affine, atol=1e-5, rtol=0),
                    f'NCCT cache RAS lineage differs for {case}')
        else:
            require(all(meta.get(k) == v for k, v in contract['classifier']['members'][0]['train_lineages'].items()),
                    f'V5 classification view lineage differs for {case}')
    origin = case_record['v5_origin']
    require(case_record['prior_source_sha256'] == source['sha256'], f'ROI prior has different NCCT for {case}')
    known_weights = {role: contract['weights'][role] for role in V5_ROLES}
    if 'native' in origin:
        archived = E10 / 'runs/G1_generation' / ('output_test' if split == 'test' else 'output_dev')
        side = check_ref(origin['sidecar'], archived / f'{case}_enhance.nii.gz.json')
        proof = read_json(side)
        require(proof['source'] == {k: v for k, v in source.items() if k != 'sha256'}
                and proof['output_sha256'] == origin['native']['sha256']
                and proof['weights_sha256'] == {role: known_weights[role]['sha256'] for role in ('v2', 'v4', 'v5_refiner')}
                and proof['recipe'] == contract['generation_contract']['v5']['recipe']
                and proof['shape_xyz'] == list(image.shape)
                and np.allclose(proof['affine'], image.affine, atol=1e-5, rtol=0),
                f'V5 native sidecar identity differs for {case}')
    else:
        require(origin['source'] == source and origin['weights'] == known_weights
                and origin['protocol'] == contract['generation_contract']['v5']
                and origin['prior']['source'] == source, f'V5 native generation binding differs for {case}')
    prior_side = check_ref(case_record['prior_manifest'], E11 / f'runs/G0/verified_priors/{case}.json')
    prior = read_json(prior_side)
    require(prior['source'] == source and prior['cache'] == case_record['prior']
            and prior['hard_mask_sha256'] == case_record['prior_mask_sha256']
            and prior['segmentation']['weights'] == {k: known_weights[k] for k in ('totalseg_crop', 'totalseg_fast')},
            f'NCCT-only prior provenance differs for {case}')
    require(np.isfinite(weights).all() and (weights >= 0).all() and (weights <= 1).all()
            and (weights.reshape(2, -1).sum(axis=1) > 0).all()
            and hashlib.sha256(weights.tobytes()).hexdigest() == case_record['region_weights_sha256'],
            f'compact token contents differ for {case}')


def read_token_entries(audit, splits):
    known = E13 / 'cache' / ('old_test_region_token_masks.npz' if splits == ('test',) else 'region_token_masks.npz')
    path = check_ref(audit['token_weights'], known)
    with np.load(path, allow_pickle=False) as table:
        data = table['weights']
        result = {(str(split), str(case)): w for split, case, w in zip(table['split'], table['case_id'], data)}
        expected = {(split, case) for split in splits for case in audit['splits'][split]['cases']}
        require(tuple(table['grid']) == GRID and data.shape == (len(expected), 2, *GRID)
                and data.dtype == np.float32 and set(result) == expected, 'compact token scope or grid differ')
    return result


def distributions(values):
    array = np.asarray(values, dtype=np.float64)
    return {'mean': float(array.mean()), 'std': float(array.std()),
            'quantiles_0_10_50_90_100': np.quantile(array, [0, .1, .5, .9, 1]).tolist()}


def token_analysis(tokens, splits):
    answer = {}
    for split in splits:
        cases = {}
        for (kind, case), weights in tokens.items():
            if split != kind:
                continue
            w = weights.astype(np.float64).reshape(2, -1)
            s = w > 0
            w /= w.sum(axis=1, keepdims=True)
            entry = {'support_jaccard': float(np.sum(s[0] & s[1]) / np.sum(s[0] | s[1])),
                     'weight_cosine': float(np.dot(*w) / np.prod(np.linalg.norm(w, axis=1)))}
            for name, support, vector in zip(('aorta', 'peri'), s, w):
                entry.update({f'{name}_nonzero': int(support.sum()),
                              f'{name}_effective_n': float(1 / np.dot(vector, vector)),
                              f'{name}_max_fraction': float(vector.max()),
                              f'{name}_top5_mass': float(np.sort(vector)[-5:].sum()),
                              f'{name}_concentration': float(np.dot(vector, vector))})
            cases[case] = entry
        fields = next(iter(cases.values()))
        answer[split] = {'n': len(cases), 'cases': cases,
                         'statistics': {k: distributions([r[k] for r in cases.values()]) for k in fields}}
    return answer


def fold_validation(folds, train):
    held = []
    for part in folds:
        fit_ids, val_ids = part['train_ids'], part['held_ids']
        fit_groups = {train[i]['row']['patient_group'] for i in fit_ids}
        val_groups = {train[i]['row']['patient_group'] for i in val_ids}
        require(len(set(fit_ids)) == len(fit_ids) and len(set(val_ids)) == len(val_ids)
                and set(fit_ids).isdisjoint(val_ids) and set(fit_ids) | set(val_ids) == set(train)
                and fit_groups.isdisjoint(val_groups) and {train[i]['row']['label'] for i in val_ids} == {0, 1},
                f'fold {part["fold"]} violates patient separation or has one class')
        held.extend(val_ids)
    require([p['fold'] for p in folds] == list(range(1, 6)) and len(held) == len(train)
            and set(held) == set(train), 'each authorized train patient must appear in one outer-held fold')


def seal_folds(train):
    source = E03 / 'configs/g1_folds_seed0.json'
    original = read_json(source)
    folds = [{'fold': unit['fold'], 'train_ids': sorted(i for i in unit['train_ids'] if i not in EXCLUDED),
              'held_ids': sorted(i for i in unit['test_ids'] if i not in EXCLUDED)} for unit in original['folds']]
    method = 'E05 verified treatment of the E03 seed-0 folds'
    try:
        fold_validation(folds, train)
    except (KeyError, ValueError):
        from sklearn.model_selection import StratifiedGroupKFold
        seed = read_json(PROTOCOL)['oof']['fallback_fold_seed']
        cases = np.array(sorted(train))
        values = [train[i]['row'] for i in cases]
        groups = [v['patient_group'] for v in values]
        strata = [f'{v["label"]}/{v["equipment"]}' for v in values]
        if min(Counter(strata).values()) < 5:
            strata = [v['label'] for v in values]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        folds = [{'fold': i, 'train_ids': sorted(cases[a].tolist()), 'held_ids': sorted(cases[b].tolist())}
                 for i, (a, b) in enumerate(cv.split(cases, strata, groups), 1)]
        fold_validation(folds, train)
        method = f'StratifiedGroupKFold seed {seed}, with feasible label/device strata'
    for part in folds:
        held = [train[i]['row'] for i in part['held_ids']]
        part['held_labels'] = dict(Counter(str(r['label']) for r in held))
        part['held_equipment'] = dict(Counter(r['equipment'] for r in held))
    sealed = {'scope': read_json(PROTOCOL)['oof']['scope'], 'method': method,
              'source': file_ref(source), 'train_patient_ids_sha256': digest(sorted(train)),
              'exclusions': list(EXCLUDED), 'folds': folds}
    if FOLDS.exists():
        require(read_json(FOLDS) == sealed, 'frozen fold list changed')
    else:
        atomic_json(FOLDS, sealed)


def audit_teachers(train, upstream):
    proof = read_json(UPSTREAM_CTA)
    cases = proof['splits']['train']['cases']
    require(proof['status'] == 'PASS' and set(proof['splits']) == {'train'} and set(cases) == set(train),
            'pre-audited CTA cohort differs')
    for case, record in cases.items():
        check_ref(record['cta'], DATA / 'train/enhance' / f'{case}_enhance.nii.gz', content=False)
        require(record['paired_source'] == train[case]['source'] and record['bounds'] == train[case]['bounds']
                and record['int16_payload_crc_verified'] and record['selected_qc_pass']
                and record['selected_registration_pass'], f'CTA physical pairing differs for {case}')
    artifact = {}
    for seed in SEEDS:
        location = E13 / 'runs/Teacher' / f'seed{seed}'
        manifest = read_json(location / 'config.json')
        result = read_json(location / 'training.json')
        verified = read_json(location / 'checkpoint_verification.json')
        weight = location / 'best.pt'
        checksum = (location / 'best.sha256').read_text().split()[0]
        require(checksum == sha256(real_file(weight, weight)) == result['weight_sha256'] == verified['checkpoint_sha256']
                and result['status'] == 'COMPLETE' and verified['status'] == 'PASS'
                and result['step'] == 600 and result['epoch'] == 15 and result['n_unique_train'] == 158
                and result['samples_seen'] == 2400 and manifest['cohort'] == 'Train158' and manifest['train_n'] == 158
                and manifest['group'] == 'Teacher' and manifest['seed'] == seed and manifest['val_n'] == 0
                and manifest['backbone_sha256'] == FLEXICT_SHA
                and manifest['source_protocol_sha256'] == sha256(E13 / 'configs/protocol.json')
                and manifest['token_cache_sha256'] == upstream['token_weights']['sha256']
                and manifest['teacher_cta_lineage_sha256'] == sha256(UPSTREAM_CTA),
                f'E13 Teacher final identity differs for seed {seed}')
        artifact[str(seed)] = {'weight': identity(weight, checksum),
                               'config': file_ref(location / 'config.json'), 'training': file_ref(location / 'training.json'),
                               'verification': file_ref(location / 'checkpoint_verification.json'),
                               'target': 'aligned true CTA NCCT-aorta-weighted feature; Train158 only'}
    return {'status': 'PASS', 'audited_cta': file_ref(UPSTREAM_CTA), 'full_teachers': artifact}


def source_code_refs(contract):
    files = set(map(Path, contract['code_sha256']))
    for exp, names in [
        (E05, ['experiment.py']),
        (E09, ['views.py', 'delta_fusion.py', 'classification_metrics.py']),
        (E10, ['classifier/delta_fusion.py', 'classifier/views.py', 'classifier/aorta_views.py',
               'classifier/common.py', 'classifier/train_classifier.py', 'v5/aorta_v5.py', 'v5/aorta_v5_prior.py']),
        (E11, ['diagnosis.py', 'final_inference.py', 'generation_v5.py', 'runtime.py']),
        (E12, ['diagnosis.py', 'select_e12.py']),
        (E13, ['settings.py', 'model.py', 'data.py', 'geometry.py', 'train.py', 'prediction.py', 'analysis.py',
               'audit.py', 'inference.py', 'v5_bridge.py', 'deployment_audit.py', 'resources.py']),
    ]:
        files.update(exp / 'code' / name for name in names)
    if 'upstream_classifier_code' in read_json(E13_G4):
        files.update(map(Path, read_json(E13_G4)['upstream_classifier_code']))
    actual = {str(p): sha256(real_file(p, p)) for p in sorted(files)}
    require(all(actual[p] == h for p, h in contract['code_sha256'].items()), 'System C source identity changed')
    return actual


def historical_permission():
    freeze = read_json(CONFIGS / 'historical_evaluation_freeze.json')
    for file, sha in freeze['sealed_files'].items():
        require(sha256(real_file(file, file)) == sha, 'historical authorization freeze changed')
    require(freeze['status'] == 'FROZEN' and freeze['purpose'] == 'historical descriptive evaluation only'
            and set(str(path) for path in (PROTOCOL, CONFIGS / 'candidate_freeze.json', CONFIGS / 'final_system.json',
                 RESULTS / 'final_selection.json', RESULTS / 'calibration.json', RESULTS / 'oof_metrics.json'))
            .issubset(freeze['sealed_files']), 'incomplete historical authorization')
    return freeze


def run(historical=False):
    splits = ('test',) if historical else ('train', 'val')
    path = RESULTS / 'historical_audit.json' if historical else DEV
    upstream_path = UPSTREAM_OLD if historical else UPSTREAM_DEV
    if historical:
        historical_permission()
    frozen_prior = read_json(upstream_path)
    require(frozen_prior['status'] == 'PASS' and set(frozen_prior['splits']) == set(splits),
            'E13 audit must match the authorized source splits')
    tokens = read_token_entries(frozen_prior, splits)
    contract = read_json(SYSTEM_C)
    e10_rows = {split: {} for split in splits}
    for row in rows(MANIFEST):
        kind = row['split']
        require(kind in COUNTS, 'E10 manifest is not the audited three-cohort allowlist')
        if kind in splits:
            chosen = e10_rows[kind]
            require(row['id'] not in chosen, 'duplicate E10 allowlisted case')
            chosen[row['id']] = row
    require(file_ref(MANIFEST) == frozen_prior['cohort_references']['allowlist'], 'E10 case manifest identity changed')
    dataset = {s: frozen_prior['splits'][s]['cases'] for s in splits}
    result = {'status': 'PASS', 'validated': now(), 'protocol_sha256': sha256(PROTOCOL),
              'e13_audit': file_ref(upstream_path), 'e10_allowlist': file_ref(MANIFEST),
              'token_weights': frozen_prior['token_weights'], 'cache_lineage_sha256': frozen_prior['cache_lineage_sha256'],
              'splits': {}, 'excluded_pairs': list(EXCLUDED), 'isolated': 'new_Test80 untouched',
              'medical_image_reuse': 'existing audited images, no full cache created'}
    all_groups = set()
    tasks = []
    for split, cases in dataset.items():
        require(len(cases) == COUNTS[split] and set(e10_rows[split]) == set(cases), f'cohort differs for {split}')
        patient_groups = {r['row']['patient_group'] for r in cases.values()}
        label_counts = Counter(r['row']['label'] for r in cases.values())
        require(len(patient_groups) == len(cases) and all_groups.isdisjoint(patient_groups)
                and label_counts == ({0: 80, 1: 78} if split == 'train' else {0: len(cases)//2, 1: len(cases)//2}),
                f'patient groups or label count differs for {split}')
        all_groups.update(patient_groups)
        result['splits'][split] = {'n': len(cases), 'labels': dict(label_counts),
                                   'case_records_sha256': digest(cases), 'e13_registry': frozen_prior['splits'][split]['registry']}
        for ref in result['splits'][split]['e13_registry']:
            domain = Path(ref['path']).stem.rsplit('-', 1)[-1]
            require(domain in ('V5', 'NCCT'), 'unexpected cache registry domain')
            check_ref(ref, E11 / f'runs/G0/{split}-{domain}.json')
        tasks.extend((split, case, r, e10_rows[split][case], tokens[split, case], contract) for case, r in cases.items())
    with ThreadPoolExecutor(max_workers=3) as pool:
        for index, _ in enumerate(pool.map(lambda item: check_case(*item), tasks), 1):
            if index % 40 == 0 or index == len(tasks):
                print(f'lineage {index}/{len(tasks)}', flush=True)
    if historical:
        prior = read_json(UPSTREAM_DEV)['splits']
        dev_groups = {r['row']['patient_group'] for split in ('train', 'val') for r in prior[split]['cases'].values()}
        require(dev_groups.isdisjoint(all_groups), 'old test patient leakage')
    else:
        for role in ('flexict', *V5_ROLES):
            require(frozen_prior['weights'][role] == contract['weights'][role], f'declared upstream weight differs {role}')
            check_ref(contract['weights'][role])
        require(contract['weights']['flexict'] == {'path': str(FLEXICT), 'sha256': FLEXICT_SHA},
                'unexpected initialized backbone file')
        result['teacher'] = audit_teachers(dataset['train'], frozen_prior)
        result['upstream'] = {'e13_git_reference': E13_COMMIT,
                              'system_c': file_ref(SYSTEM_C), 'frozen_e13_g4': file_ref(E13_G4),
                              'e13_protocol': file_ref(E13 / 'configs/protocol.json'),
                              'e05_exclusion_source': file_ref(E05 / 'report.md'),
                              'code_sha256': source_code_refs(contract),
                              'weights': {role: contract['weights'][role] for role in ('flexict', *V5_ROLES)},
                              'generator_protocol': contract['generation_contract']['v5']}
        seal_folds(dataset['train'])
        result['folds'] = file_ref(FOLDS)
        val = dataset['val']
        choices = {min((case for case, r in val.items() if r['row']['label'] == label),
                       key=lambda case: (int(np.prod(val[case]['native_shape_xyz'])), case)): label
                   for label in (1, 0)}
        fixtures = {'selection': read_json(PROTOCOL)['deployment']['cold_fixtures'],
                    'cases': {case: {'label': label, 'source': val[case]['source']} for case, label in choices.items()}}
        for case, fixture in fixtures['cases'].items():
            check_ref(fixture['source'], expected_ncct('val', case))
        atomic_json(FIXTURES, fixtures)
        result['cold_fixtures'] = file_ref(FIXTURES)
        atomic_json(RESULTS / 'token_region_analysis.json', {
            'grid': list(GRID), 'effective_n': '1 / sum(normalized_weight^2)',
            'feature_similarity': 'No reusable full-region feature cache was required.',
            'splits': token_analysis(tokens, splits)})
        LOCK.write_text(result['protocol_sha256'] + '  protocol.json\n')
    atomic_json(path, result)
    if not historical:
        append_summary('协议冻结与 G0 谱系审计',
                       f'正式协议 `{PROTOCOL.relative_to(PROTOCOL.parents[3])}`，SHA256 `{result["protocol_sha256"]}`。'
                       'Train158 78 阳、80 阴，Val40 20 阳、20 阴。E05 两个异常重复病例继续排除。'
                       '复核 198 对 NCCT/V5 分类缓存实际 SHA、来源空间及 NCCT 主动脉软 Token 谱系。'
                       '沿用 E05 核验的五折，匹配 E13 双 seed 第 600 步 Teacher。'
                       '已冻结两例 Val40 冷启动病例。new_Test80 保持隔离。')
        state('G0_DATA_PASS', status='RUNNING', audit_sha256=sha256(path))
    print(path, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', action='store_true')
    run(parser.parse_args().historical)
