"""Independently load final models and evaluate exact authorized cohorts."""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from audit import DEV, historical_permission
from data import samples
from metrics import checked_rows, combine, measure_rows
from prediction import checkpoint, predict, publish, torch_runtime
from settings import (CONFIGS, E10, E13, GROUPS, PROTOCOL, RESULTS, ROOT, SEEDS, append_summary,
                      atomic_json, now, read_json, require, run_dir, sha256, state)


def member_ref(group, seed, fold=None):
    base = run_dir(group, seed, fold)
    training = read_json(base / 'training.json')
    config = read_json(base / 'config.json')
    verified = read_json(base / 'checkpoint_verification.json')
    digest = (base / 'best.sha256').read_text().split()[0]
    split = 'val' if fold is None else 'held'
    prediction = base / f'{split}_predictions.csv'
    want = 600 if fold is None else 15*((config['train_n']+3)//4)
    require(training['status'] == 'COMPLETE' and verified['status'] == 'PASS'
            and training['step'] == verified['step'] == config['updates'] == want
            and config['group'] == group and config['seed'] == seed and config['fold'] == fold
            and config['protocol_sha256'] == sha256(PROTOCOL)
            and training['weight_sha256'] == verified['weight_sha256'] == digest
            and verified['config_sha256'] == training['training_config_sha256'] == sha256(base/'config.json')
            and verified['predictions_sha256'] == sha256(prediction),
            f'completed model and formal predictions disagree for {group} {seed} fold {fold}')
    return {'group': group, 'seed': seed, 'fold': fold, 'path': str(base/'best.pt'),
            'step': want, 'sha256': digest, 'config_sha256': verified['config_sha256'],
            'predictions_sha256': verified['predictions_sha256']}


def references(split, cohort):
    names = ('System C', 'E13 G4', 'E13 G5', 'E13 G6')
    e13_split = 'val' if split == 'val' else 'old_test'
    official_e13 = read_json(E13 / 'results' / ('val_metrics.json' if split == 'val' else 'old_test_metrics.json'))
    groups = {}
    for name in names:
        seed_ids = (503,1208,2026) if name == 'System C' else SEEDS
        target = (E10 / 'results/G2_V5_ensemble' if name == 'System C' else E13 / 'runs' / name.split()[1])
        combined_path = target / f'{split if name == "System C" else e13_split}_predictions.csv'
        published = checked_rows(combined_path, cohort)
        members = []
        sources = {}
        for seed in seed_ids:
            loc = (E10 / f'results/G2_V5_seed{seed}' if name == 'System C' else target / f'seed{seed}')
            path = loc / f'{split if name == "System C" else e13_split}_predictions.csv'
            records = checked_rows(path, cohort)
            key = f'{name.split()[1]} seed{seed}' if name != 'System C' else None
            if key and key in official_e13.get('provenance', {}):
                require(sha256(path) == official_e13['provenance'][key]['predictions_sha256'],
                        f'historical seed probabilities changed at {path}')
            members.append(records)
            sources[str(seed)] = {'path': str(path), 'sha256': sha256(path)}
        combined = combine(cohort, members, seed_ids)
        require(np.max(np.abs([r['probability'] - float(p['probability'])
                               for r,p in zip(combined, published)])) <= 1e-12,
                f'frozen ensemble membership differs from published official probabilities: {name}')
        for item, old in zip(combined, published):
            item['probability'] = float(old['probability'])
            item['predicted_label_0_5'] = int(float(old['probability']) >= .5)
        groups[name] = {'predictions': combined, 'ensemble': measure_rows(combined),
                        'seed_metrics': {str(seed): measure_rows(r) for seed,r in zip(seed_ids, members)},
                        'sources': {'ensemble': {'path': str(combined_path), 'sha256': sha256(combined_path)},
                                    'members': sources}}
    return groups


def eval_members(mode, seed, device):
    reference = historical_permission() if mode == 'test' else None
    split = 'old_test' if mode == 'test' else 'val_recheck'
    data = samples(mode)
    for group in GROUPS:
        ref = member_ref(group, seed)
        if reference is not None:
            require(ref == reference['members'][group][str(seed)], 'historical evaluation member differs from freeze')
        out = run_dir(group, seed)
        if (out / f'{split}_metrics.json').exists():
            metadata = read_json(out / f'{split}_metrics.json')
            require(metadata['weight_sha256'] == ref['sha256']
                    and (mode != 'test' or (metadata['cohort_freeze_sha256'] == sha256(CONFIGS/'historical_evaluation_freeze.json')
                         and metadata['predictions_sha256'] == sha256(out/f'{split}_predictions.csv'))),
                    'existing evaluation relates to a different frozen study')
            continue
        model, cfg = checkpoint(out / 'best.pt', device, ref)
        predicted = predict(model, data, device, detail=mode == 'val')
        if mode == 'val':
            original = checked_rows(out/'val_predictions.csv', data)
            maximum = max(abs(float(a['logit'])-b['logit']) for a,b in zip(original,predicted,strict=True))
            require(maximum == 0., f'independent Val40 recheck differs for {group} seed {seed}')
            verification = read_json(out / 'checkpoint_verification.json')
            verification['independent_val_after_all_runs'] = {'status': 'PASS', 'n': len(predicted),
                                                                'max_abs_logit_diff': maximum}
            atomic_json(out / 'checkpoint_verification.json', verification)
        split_path = out / f'{split}_predictions.csv'
        publish(out, split, predicted, source=mode, weight_sha256=ref['sha256'], step=cfg['updates'])
        metrics_ref = out / f'{split}_metrics.json'
        atomic_json(metrics_ref, {**read_json(metrics_ref), 'predictions_sha256': sha256(split_path),
                                  'cohort_freeze_sha256': sha256(CONFIGS/'historical_evaluation_freeze.json')
                                  if mode == 'test' else None})
        del model
        torch.cuda.empty_cache()
        print(group, seed, mode, len(predicted), flush=True)


def full_index():
    val = samples('val')
    baseline = references('val', val)
    results = {name: {k:v for k,v in group.items() if k != 'predictions'} for name,group in baseline.items()}
    members = {}
    for group in GROUPS:
        reloaded = []
        member = {}
        for seed in SEEDS:
            path = run_dir(group, seed)
            ref = member_ref(group, seed)
            verified = read_json(path/'checkpoint_verification.json')
            require(verified['independent_val_after_all_runs']['status'] == 'PASS', 'full Val40 independent replay required')
            reloaded.append(checked_rows(path/'val_predictions.csv', val))
            member[str(seed)] = ref
        combined = combine(val, reloaded, SEEDS)
        publish(run_dir(group, SEEDS[0]).parent, 'val', combined, method='double-seed equal probability raw')
        members[group] = member
        results[group] = {'ensemble': measure_rows(combined),
                          'seed_metrics': {str(seed): measure_rows(row) for seed,row in zip(SEEDS,reloaded)}}
    for seed in SEEDS:
        records = [read_json(run_dir(group,seed)/'training.json') for group in GROUPS]
        cfg = [read_json(run_dir(group,seed)/'config.json') for group in GROUPS]
        require(len({r['initial_global_sha256'] for r in records}) == 1
                and len({r['sample_augmentation_stream_sha256'] for r in cfg}) == 1,
                'same-seed training fairness differs')
    result_path = RESULTS/'val_metrics.json'
    atomic_json(result_path, {'status': 'COMPLETE', 'cohort': 'Val40', 'threshold': .5,
                              'metrics': results, 'members': members})
    rank = sorted(GROUPS[1:], key=lambda g: (-results[g]['ensemble']['auroc'], -results[g]['ensemble']['ba'],
                                             -results[g]['ensemble']['acc'], results[g]['ensemble']['logloss'], g))
    protocol = read_json(PROTOCOL)
    candidates = ['G1', *rank[:protocol['oof']['top_local_candidates']]]
    freeze = {'status': 'FROZEN', 'frozen_at': now(), 'used_cohort': 'Val40',
              'protocol_sha256': sha256(PROTOCOL), 'val_metrics_sha256': sha256(result_path),
              'folds_sha256': read_json(DEV)['folds']['sha256'], 'candidates': candidates,
              'local_ranking': rank, 'rank_rule': protocol['oof']['val_order'],
              'rank_metrics': {g:results[g]['ensemble'] for g in GROUPS},
              'fold_teacher_required': any(g in ('G4','G6') for g in candidates),
              'members': {g: members[g] for g in candidates}}
    path = CONFIGS/'candidate_freeze.json'
    if path.exists():
        prev = read_json(path)
        require({**freeze, 'frozen_at': prev['frozen_at']} == prev, 'Val-only candidate freeze already differs')
    else:
        atomic_json(path, freeze)
    append_summary('Val40 双 seed 评价及 OOF 候选冻结',
                   '冻结顺序为 ' + '、'.join(candidates) + '。筛选只使用 Val40 双 seed 原始等权概率。\n\n'
                   + '| 组别 | AUROC | ACC | SEN | SPE | Brier | LogLoss |\n|---|---:|---:|---:|---:|---:|---:|\n'
                   + '\n'.join(f'| {g} | '+ ' | '.join(format(results[g]['ensemble'][k],'.5f')
                                      for k in ('auroc','acc','sen','spe','brier','logloss'))+' |' for g in ['System C',*GROUPS]))
    state('OOF_CANDIDATES_FROZEN', candidate_freeze_sha256=sha256(path))
    print('OOF candidates', candidates, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('val','test','val-index'))
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.mode == 'val-index':
        full_index()
    else:
        require(args.seed is not None, 'choose an independently assigned seed')
        torch_runtime()
        require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'one BF16 PPU required')
        eval_members(args.mode, args.seed, torch.device('cuda:0'))
