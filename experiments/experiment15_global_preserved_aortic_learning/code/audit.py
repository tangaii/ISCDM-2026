"""Read-only E14 lineage adapters used by the E15 classifier."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

from settings import (CONFIGS, DATA, E08, E10, E11, E12, E13, E14, E14_CACHE, EXCLUDED,
                      FLEXICT_SHA, GRID, PREPROCESS, PROTOCOL, RESULTS, ROOT, SEEDS, SYSTEM_C,
                      UPSTREAM_AUDIT, UPSTREAM_FOLDS, UPSTREAM_PROTOCOL, append_summary, atomic_json,
                      check_ref, digest, drop, identity, now, read_json, real_file, require, sha256, state,
                      verify_code_manifest)

DEV = UPSTREAM_AUDIT
FOLDS = UPSTREAM_FOLDS
UPSTREAM_CTA = E13 / 'results/teacher_audit.json'

def expected_ncct(split, case):
    return DATA / split / 'plain' / f'{case}_plain_0000.nii.gz'

def expected_cache(split, case, key, record):
    domain, exp = ('NCCT', E08) if key == 'ncct' else ('V5', E10)
    standard = exp / 'runs/G0_preparation/classifier_1p5mm' / split / domain / f'{case}.npy'
    candidate = Path(record['path'])
    if candidate == standard:
        return standard
    require(key == 'v5' and candidate.is_relative_to(E11/'runs/G0/v5_repairs')
            and case in candidate.name and candidate.suffix == '.npy', 'unrecognized classifier cache path')
    return candidate

def read_token_entries(audit, splits):
    source = E13/'cache'/('old_test_region_token_masks.npz' if splits == ('test',) else 'region_token_masks.npz')
    check_ref(audit['token_weights'], source)
    import numpy as np
    with np.load(source, allow_pickle=False) as table:
        data = table['weights']
        result = {(str(split), str(case)): w for split, case, w in zip(table['split'], table['case_id'], data)}
        expected = {(split, case) for split in splits for case in audit['splits'][split]['cases']}
        require(tuple(table['grid']) == GRID and data.dtype == np.float32
                and data.shape == (len(expected), 2, *GRID) and set(result) == expected,
                'token grid, dtype, or cohort changed')
        return result

def historical_permission():
    freeze = read_json(CONFIGS/'historical_evaluation_freeze.json')
    require(freeze['status'] == 'FROZEN' and freeze['purpose'] == 'old_Test200 descriptive only'
            and all(str(p) in freeze['sealed_files'] for p in (PROTOCOL, CONFIGS/'final_system.json',
                     RESULTS/'final_selection.json', RESULTS/'oof_metrics.json')), 'incomplete E15 historical freeze')
    for path, value in freeze['sealed_files'].items():
        require(sha256(real_file(path, path)) == value, f'historical freeze changed: {path}')
    return freeze

def fold_validation(folds, train):
    ids = set(train)
    held = []
    for part in folds:
        fit, out = set(part['train_ids']), set(part['held_ids'])
        require(fit.isdisjoint(out) and fit | out == ids, f'fold {part["fold"]} identity mismatch')
        held.extend(out)
    require(len(held) == len(ids) and set(held) == ids, 'OOF coverage mismatch')

def file_ref(path):
    return identity(path, sha256(path))

def verified_member(base, group, seed, fold, fit_ids, held_ids, ref, upstream):
    cfg = read_json(base/'config.json')
    run = read_json(base/'training.json')
    proof = read_json(base/'checkpoint_verification.json')
    n = 600 if fold is None else 480
    p = base/'best.pt'
    require((cfg['group'], cfg['seed'], cfg['fold'], cfg['updates']) == (group, seed, fold, n)
            and cfg['epochs'] == 15 and cfg['fit_case_ids_sha256'] == digest(fit_ids)
            and cfg['held_ids_sha256'] == digest(held_ids) and cfg['train_n'] == len(fit_ids)
            and cfg['held_n'] == len(held_ids) and cfg['backbone_sha256'] == FLEXICT_SHA
            and cfg['protocol_sha256'] == upstream['protocol_sha256']
            and cfg['e14_data_audit_sha256'] == sha256(UPSTREAM_AUDIT)
            and cfg['cache_lineage_sha256'] == upstream['cache_lineage_sha256']
            and cfg['token_sha256'] == upstream['token_weights']['sha256']
            and cfg['preprocess'] == PREPROCESS and cfg['folds_sha256'] == (sha256(FOLDS) if fold else None),
            f'incompatible lineage {base}')
    require(run['status'] == 'COMPLETE' and proof['status'] == 'PASS' and proof['strict_load']
            and run['step'] == proof['step'] == n and run['sample_presentations'] == n*4
            and run['training_config_sha256'] == proof['config_sha256'] == sha256(base/'config.json')
            and proof['weight_sha256'] == run['weight_sha256'] == (base/'best.sha256').read_text().split()[0],
            f'incomplete formal checkpoint {base}')
    if ref is not None:
        split = 'val' if fold is None else 'held'
        require(ref['config_sha256'] == proof['config_sha256'] and ref['sha256'] == proof['weight_sha256']
                and ref['predictions_sha256'] == proof['predictions_sha256'] == sha256(base/f'{split}_predictions.csv'),
                f'E14 published reference differs {base}')
    else:
        require(group == 'Teacher' and cfg['cta_audit_sha256'] == upstream['teacher']['audited_cta']['sha256'],
                'Teacher CTA lineage differs')
    require(sha256(real_file(p, p)) == proof['weight_sha256'], f'weight checksum differs {base}')
    return {'path':str(p), 'sha256':proof['weight_sha256'], 'config_sha256':proof['config_sha256'],
            'step':n, 'fold':fold, 'seed':seed, 'group':group,
            'fit_ids_sha256':cfg['fit_case_ids_sha256'], 'held_ids_sha256':cfg['held_ids_sha256'],
            'predictions_sha256':proof.get('predictions_sha256')}

def audit_development():
    code_manifest_sha256=verify_code_manifest()
    published = read_json(E14/'results/artifact_manifest.json')['files']
    required = ['configs/protocol.json','configs/folds.json','configs/final_system.json']
    required += [f'results/{n}.json' for n in ('audit','model_preflight','reference_checkpoints','val_metrics',
                                                'oof_metrics','val_mechanisms','final_selection','cleanup')]
    required += [f'code/{n}.py' for n in ('settings','audit','model','data','train','prediction','teacher','oof',
                                          'evaluate','calibration','selection','inference','deployment_audit','resource_runner')]
    for rel in required:
        require(sha256(E14/rel) == published[rel], f'E14 archived file identity changed {rel}')
    e14 = read_json(UPSTREAM_AUDIT)
    prior = read_json(check_ref(e14['e13_audit'], E13/'results/audit.json'))
    require(set(prior['splits']) == {'train','val'}, 'development-only audit expected')
    require(read_json(E14/'results/cleanup.json')['all_fixed_final_checkpoints_retained'], 'E14 cleanup receipt missing')
    tokens = read_token_entries(prior, ('train','val'))
    splits = {}
    checked = []
    patients = set()
    for split, labels in (('train',{0:80,1:78}),('val',{0:20,1:20})):
        cases = prior['splits'][split]['cases']
        groups = {r['row']['patient_group'] for r in cases.values()}
        require(Counter(r['row']['label'] for r in cases.values()) == labels
                and len(groups) == len(cases) and groups.isdisjoint(patients) and set(EXCLUDED).isdisjoint(cases)
                and digest(cases) == e14['splits'][split]['case_records_sha256'], f'{split} cohort differs')
        patients.update(groups)
        for record in e14['splits'][split]['e13_registry']:
            check_ref(record)
        for i, (case,r) in enumerate(sorted(cases.items())):
            w = tokens[split,case]
            require(hashlib.sha256(w.tobytes()).hexdigest() == r['region_weights_sha256'], f'ROI bytes changed {case}')
            for k in ('ncct','v5'):
                record = r[k]
                path = real_file(record['path'], expected_cache(split, case, k, record))
                if i in (0,len(cases)//2,len(cases)-1) or identity(path) != {a:b for a,b in record.items() if a != 'sha256'}:
                    check_ref(record, path)
                    checked.append(str(path))
                drop(path)
        splits[split] = {'n':len(cases),'labels':labels,'case_ids_sha256':digest(sorted(cases))}
    folds = read_json(FOLDS)['folds']
    require(sha256(CONFIGS/'folds.json') == sha256(FOLDS), 'E15 folds differ from E14')
    fold_validation(folds, prior['splits']['train']['cases'])
    for row in folds:
        fit, held = ([prior['splits']['train']['cases'][i]['row'] for i in row[k]] for k in ('train_ids','held_ids'))
        require(len(fit) in (126,127) and len(held) in (31,32)
                and {r['patient_group'] for r in fit}.isdisjoint(r['patient_group'] for r in held), 'fold patient group leak')
    proof = read_json(check_ref(e14['teacher']['audited_cta'], UPSTREAM_CTA))
    require(set(proof['splits']) == {'train'} and set(proof['splits']['train']['cases']) == set(prior['splits']['train']['cases']),
            'full Teacher CTA cohort differs')
    full_refs = read_json(E14/'results/val_metrics.json')['members']
    fold_refs = read_json(E14/'results/oof_metrics.json')['groups']
    references, teachers = {}, {}
    for fold, fit, held in [(None,sorted(prior['splits']['train']['cases']),sorted(prior['splits']['val']['cases']))] + [
                              (f['fold'],f['train_ids'],f['held_ids']) for f in folds]:
        for seed in SEEDS:
            base = E14/'runs' if fold is None else E14/'runs/OOF'/f'fold{fold}'
            for group in (('G1','G2','G4','G6') if fold is None else ('G1','G4','G6')):
                ref = full_refs[group][str(seed)] if fold is None else fold_refs[group]['folds'][str(fold)]['members'][str(seed)]
                references[f'{fold or "full"}/{group}/{seed}'] = verified_member(
                    base/group/f'seed{seed}',group,seed,fold,fit,held,ref,e14)
            if fold is None:
                ref = e14['teacher']['full_teachers'][str(seed)]
                for key in ('weight','config','training','verification'):
                    check_ref(ref[key])
                cfg, tr = (read_json(ref[k]['path']) for k in ('config','training'))
                require(cfg['seed'] == seed and cfg['cohort'] == 'Train158' and cfg['train_n'] == 158
                        and cfg['val_n'] == 0 and tr['step'] == 600 and tr['status'] == 'COMPLETE'
                        and cfg['cache_lineage_sha256'] == e14['cache_lineage_sha256']
                        and cfg['token_cache_sha256'] == e14['token_weights']['sha256']
                        and cfg['teacher_cta_lineage_sha256'] == e14['teacher']['audited_cta']['sha256'],
                        'incompatible full Teacher')
                t = {'sha256':ref['weight']['sha256'],'path':ref['weight']['path'],'config_sha256':ref['config']['sha256'],'step':600}
            else:
                t = verified_member(base/'Teacher'/f'seed{seed}','Teacher',seed,fold,fit,[],None,e14)
            target = E14_CACHE/'teacher_targets'/('full' if fold is None else f'fold{fold}')/f'seed{seed}.pt'
            side = target.with_suffix('.json')
            meta = read_json(side)
            require(meta['status'] == 'COMPLETE' and meta['fold'] == fold and meta['seed'] == seed
                    and meta['ordered_fit_ids_sha256'] == digest(fit) and meta['target_shape'] == [len(fit),4,864]
                    and meta['protocol_sha256'] == e14['protocol_sha256']
                    and meta['flip_axes'] == [[],[-2],[-1],[-1,-2]]
                    and meta['teacher_eval_mode'] and meta['teacher_parameters_frozen'] and not meta['teacher_has_gradients']
                    and all(meta['teacher'][k] == t[k] for k in ('sha256','path','config_sha256','step'))
                    and sha256(target) == meta['sha256'], 'incompatible Teacher targets')
            teachers[f'{fold or "full"}/{seed}'] = {**t,'target_path':str(target),'target_sha256':meta['sha256'],
                                                      'manifest_sha256':sha256(side),'fit_ids_sha256':digest(fit)}
        print(f'audited upstream models and Teacher targets: {fold or "full"}',flush=True)
    for group in ('G1','G4','G6'):
        require(sha256(E14/'runs/OOF'/group/'oof_predictions.csv') == fold_refs[group]['predictions_sha256'],
                'E14 complete OOF prediction identity changed')
    refs = read_json(E14/'results/reference_checkpoints.json')
    for ref in refs['system_c']['data'].values():
        check_ref(ref)
    for ref in refs['e13']['G4'].values():
        check_ref(ref)
        require(sha256(ref['config_path']) == ref['config_sha256'], 'E13 G4 config changed')
    sources = {str(E14/rel):published[rel] for rel in required}
    for file in [E10/'code/classifier'/n for n in ('delta_fusion.py','train_classifier.py','views.py')] + [
                 E13/'code'/n for n in ('settings.py','data.py','model.py','geometry.py','resources.py')]:
        value = sha256(file)
        require(e14['upstream']['code_sha256'].get(str(file),value) == value, f'upstream code changed {file}')
        sources[str(file)] = value
    record = {'status':'PASS','at':now(),'protocol_sha256':sha256(PROTOCOL),'folds_sha256':sha256(FOLDS),
              'code_manifest_sha256':code_manifest_sha256,
              'e14_commit_reference':'8b94795b70d2d9c7a124d58f91c89f27782c182b','local_source_sha256':sources,
              'splits':splits, 'references':references,'teachers':teachers,'system_c':refs['system_c'],
              'e13_g4':refs['e13']['G4'],'cache_lineage_sha256':e14['cache_lineage_sha256'],
              'token_cache':e14['token_weights'],'cache_content_verified':checked,
              'cache_identity_rule':'E14 audited SHA256 and current size/mtime; content check on sampled files and all changed stamps',
              'new_Test80_access':False}
    atomic_json(RESULTS/'audit.json',record)
    atomic_json(CONFIGS/'dependencies.json',{'audit':file_ref(RESULTS/'audit.json'),
                'e15_code_manifest':file_ref(CONFIGS/'code_manifest.json'),'sources':sources,
                'protocol':file_ref(PROTOCOL),'folds':file_ref(FOLDS),'read_only':True,
                'reproduction_entrypoints':['code/preflight.py','code/resource_runner.py'],
                'preserved_freezes':[file_ref(p) for p in (SYSTEM_C,E13/'configs/final_system.json',E14/'configs/final_system.json')]})
    append_summary('协议冻结与复用审计',f'GPAL 固定使用 E14 的 Train158、Val40 和五折。V5 与 NCCT 主动脉 Token 权重沿用既有缓存。已核验 {len(references)} 个 E14 正式分类器、12 个 Teacher 权重及匹配的四翻转目标。E15 G1 全量复用 E14 G2。协议 SHA256 `{sha256(PROTOCOL)}`。new_Test80 未访问。')
    state('PROTOCOL_AND_REUSE_AUDITED',status='RUNNING',protocol_sha256=sha256(PROTOCOL))

if __name__ == '__main__':
    audit_development()
