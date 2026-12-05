"""Assemble only complete five-fold, double-seed Classifier-level OOF predictions."""
from __future__ import annotations

import argparse

import torch

from audit import DEV, FOLDS, fold_validation
from data import cohort, samples
from evaluate import member_ref
from metrics import checked_rows, combine, measure_rows
from prediction import checkpoint, predict, torch_runtime
from settings import (CONFIGS, PROTOCOL, RESULTS, RUNS, SEEDS, append_summary, atomic_csv,
                      atomic_json, digest, now, read_json, require, run_dir, sha256, state)
from teacher import target_paths


def provenance(group, seed, fold, fit, held):
    ref = member_ref(group, seed, fold)
    output = run_dir(group, seed, fold)
    config = read_json(output/'config.json')
    verification = read_json(output/'checkpoint_verification.json')
    replay = read_json(output/'separate_replay.json')
    require(config['folds_sha256'] == sha256(FOLDS)
            and config['fit_case_ids_sha256'] == digest([s['case_id'] for s in fit])
            and config['held_ids_sha256'] == digest([s['case_id'] for s in held])
            and config['fit_patient_groups_sha256'] == digest(sorted(s['row']['patient_group'] for s in fit))
            and config['train_n'] == len(fit) and config['held_n'] == len(held)
            and verification['reloaded_n'] == len(held)
            and verification['max_absolute_reloaded_logit_difference'] == 0.
            and replay['status']=='PASS' and replay['n_unique']==len(held)
            and replay['weight_sha256']==ref['sha256'] and replay['predictions_sha256']==ref['predictions_sha256']
            and replay['max_abs_logit_difference']==0.
            and sha256(output/'best.pt') == ref['sha256'], 'fold training or independent replay identity differs')
    ref['separate_replay_sha256'] = sha256(output/'separate_replay.json')
    if group in ('G4','G6'):
        source = run_dir('Teacher', seed, fold)
        teacher = read_json(source/'config.json')
        proof = read_json(source/'checkpoint_verification.json')
        targets, target_manifest = target_paths(seed, fold)
        record = read_json(target_manifest)
        require(teacher['fold'] == fold and teacher['seed'] == seed and teacher['group'] == 'Teacher'
                and teacher['fit_case_ids_sha256'] == config['fit_case_ids_sha256'] and teacher['held_n'] == 0
                and teacher['cta_audit_sha256'] == read_json(DEV)['teacher']['audited_cta']['sha256']
                and proof['status'] == 'PASS' and proof['step'] == teacher['updates']
                and record == config['teacher_targets'] and record['fold'] == fold
                and record['teacher']['path'] == str(source/'best.pt')
                and record['teacher']['sha256'] == proof['weight_sha256'] == sha256(source/'best.pt')
                and record['sha256'] == sha256(targets), 'wrong fold Teacher or unavailable fold isolation evidence')
        ref['teacher'] = {'sha256': proof['weight_sha256'], 'config': sha256(source/'config.json'),
                          'target_sha256': record['sha256'], 'training_case_ids_sha256': teacher['fit_case_ids_sha256']}
    return ref


def replay_member_predictions(seed, device):
    candidates = read_json(CONFIGS/'candidate_freeze.json')['candidates']
    for group in candidates:
        for f in range(1,6):
            output = run_dir(group,seed,f)
            ref = member_ref(group,seed,f)
            _, held = cohort(f)
            dest = output/'separate_replay.json'
            if dest.is_file():
                previous=read_json(dest)
                require(previous['weight_sha256']==ref['sha256']
                        and previous['predictions_sha256']==ref['predictions_sha256']
                        and previous['n_unique']==len(held) and previous['status']=='PASS',
                        'existing independent replay refers to a different OOF member')
                continue
            model, _ = checkpoint(output/'best.pt',device,ref)
            original = checked_rows(output/'held_predictions.csv',held)
            predicted = predict(model,held,device)
            difference = max(abs(float(a['logit'])-b['logit']) for a,b in zip(original,predicted,strict=True))
            require(difference==0., f'new process OOF predictions differ for {group} {seed} fold {f}')
            atomic_json(dest, {'status':'PASS','at':now(),'n_unique':len(held),'max_abs_logit_difference':difference,
                               'weight_sha256':ref['sha256'],'predictions_sha256':ref['predictions_sha256']})
            del model
            torch.cuda.empty_cache()
            print(group,seed,'fold',f,'independent held replay PASS',flush=True)


def collect():
    frozen_path = CONFIGS/'candidate_freeze.json'
    frozen = read_json(frozen_path)
    protocol = read_json(PROTOCOL)
    require(frozen['status'] == 'FROZEN' and frozen['protocol_sha256'] == sha256(PROTOCOL)
            and frozen['folds_sha256'] == sha256(FOLDS)
            and frozen['val_metrics_sha256'] == sha256(RESULTS/'val_metrics.json'),
            'OOF must use the frozen Val-only candidate plan')
    train = samples('train')
    id_order = [s['case_id'] for s in train]
    folds = read_json(FOLDS)['folds']
    fold_validation(folds, {s['case_id']:s for s in train})
    groups = {}
    for group in frozen['candidates']:
        staged = {}
        listing = {seed: {} for seed in SEEDS}
        fold_results = {}
        missing = []
        for f in range(1, 6):
            fit, held = cohort(f)
            if any(not (run_dir(group, seed, f)/'separate_replay.json').exists() for seed in SEEDS):
                missing.append(f)
                continue
            records = []
            refs = {}
            for seed in SEEDS:
                ref = provenance(group, seed, f, fit, held)
                rows = checked_rows(run_dir(group, seed, f)/'held_predictions.csv', held)
                records.append(rows)
                refs[str(seed)] = ref
                for row in rows:
                    require(row['case_id'] not in listing[seed], 'duplicate seed OOF patient')
                    listing[seed][row['case_id']] = row
            ensemble = combine(held, records, SEEDS)
            for row in ensemble:
                require(row['case_id'] not in staged, 'duplicate integrated OOF patient')
                staged[row['case_id']] = {**row, 'fold': f}
            fold_results[str(f)] = {'train_n': len(fit), 'held_n': len(held),
                                    'ensemble': measure_rows(ensemble), 'members': refs,
                                    'seed_metrics': {str(seed):measure_rows(r) for seed,r in zip(SEEDS,records)}}
        if missing:
            groups[group] = {'status': 'PARTIAL' if staged else 'NOT_RUN', 'missing_folds': missing,
                             'n_available': len(staged), 'folds': fold_results}
            continue
        require(len(staged) == 158 and set(staged) == set(id_order)
                and all(set(listing[s]) == set(id_order) for s in SEEDS), 'incomplete pooled OOF')
        report = [staged[i] for i in id_order]
        output = RUNS/'OOF'/group
        output.mkdir(parents=True, exist_ok=True)
        atomic_csv(output/'oof_predictions.csv', report)
        results = {'status': 'COMPLETE', 'scope': protocol['oof']['scope'], 'ensemble': measure_rows(report),
                   'n_unique': len(staged), 'folds': fold_results, 'predictions_sha256': sha256(output/'oof_predictions.csv'),
                   'seed_metrics': {str(seed):measure_rows([listing[seed][i] for i in id_order]) for seed in SEEDS}}
        atomic_json(output/'oof_metrics.json', results)
        groups[group] = results
        print(group, results['ensemble']['auroc'], results['ensemble']['ba'], flush=True)
    path = RESULTS/'oof_metrics.json'
    status = 'COMPLETE' if all(x['status'] == 'COMPLETE' for x in groups.values()) else 'PARTIAL'
    atomic_json(path, {'status': status, 'scope': protocol['oof']['scope'], 'finalized': now(),
                       'candidate_freeze_sha256': sha256(frozen_path), 'folds_sha256': sha256(FOLDS),
                       'limitations': ['V5 was fit upstream on Train160, including outer-held patients.',
                                       'The classification cohort represents one hospital.'],
                       'groups': groups})
    if status == 'COMPLETE':
        append_summary('分类器级五折 OOF 完成',
                       '三组候选各得 158 名唯一患者的双 seed 折外概率。V5 固定且上游使用过原 Train160。'
                       '如有蒸馏，目标仅来自对应折内 Teacher。\n\n'
                       + '| 组别 | AUROC | BA | ACC | LogLoss |\n|---|---:|---:|---:|---:|\n'
                       + '\n'.join('| '+g+' | '+' | '.join(f'{r["ensemble"][k]:.5f}' for k in
                                                               ('auroc','ba','acc','logloss'))+' |' for g,r in groups.items()))
        state('OOF_COMPLETE', oof_metrics_sha256=sha256(path))
    return status


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    if args.replay_seed is None:
        raise SystemExit(0 if collect() == 'COMPLETE' else 75)
    torch_runtime()
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'OOF replay requires one assigned PPU')
    replay_member_predictions(args.replay_seed,torch.device('cuda:0'))
