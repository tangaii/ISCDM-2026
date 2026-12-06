"""Assemble fixed-step Val40 predictions and compatible frozen references."""
from __future__ import annotations

from pathlib import Path

from metrics import checked_rows, combine, measure_rows
from settings import (E14, RESULTS, RUNS, SEEDS, append_summary, atomic_csv, atomic_json,
                      now, read_json, require, run_dir, sha256)
from data import samples


def member(group, seed, cohort):
    if group == 'G1':
        source = E14/'runs/G2'/f'seed{seed}'
        ref = read_json(RESULTS/'audit.json')['references'][f'full/G2/{seed}']
    else:
        source = run_dir(group, seed)
        record = read_json(source/'training.json')
        verification = read_json(source/'checkpoint_verification.json')
        require(record['status'] == 'COMPLETE' and verification['status'] == 'PASS'
                and record['step'] == verification['step'] == 600
                and record['weight_sha256'] == verification['weight_sha256'] == sha256(source/'best.pt')
                and verification['config_sha256'] == sha256(source/'config.json'),
                f'fixed full checkpoint is incomplete for {group}/{seed}')
        ref = {'path':str(source/'best.pt'),'sha256':record['weight_sha256'],
               'config_sha256':sha256(source/'config.json'),'step':600}
    pred = source/'val_predictions.csv'
    expected = ref.get('predictions_sha256')
    if expected is not None:
        require(sha256(pred) == expected, f'published prediction changed for {group}/{seed}')
    rows = checked_rows(pred, cohort)
    return rows, {'path':ref['path'],'sha256':ref['sha256'],'config_sha256':ref['config_sha256'],
                  'predictions_sha256':sha256(pred),'step':600}


def main():
    cohort = samples('val')
    upstream = read_json(E14/'results/val_metrics.json')
    groups = {}
    historical = {}
    for name in ('System C','E13 G4','G1','G2','G4','G6'):
        value = upstream['metrics'][name]
        historical[name] = {'method':'frozen upstream reference','ensemble':value['ensemble'],
                            'seed_metrics':value['seed_metrics']}
    historical['E14 G2']={'method':'frozen E14 G2, reused as E15 G1 full members',
        'ensemble':upstream['metrics']['G2']['ensemble'],
        'seed_metrics':upstream['metrics']['G2']['seed_metrics']}
    for group in ('G1','G2','G3','G4','G5','G6A','G6B'):
        seeds = (503,1208,2026) if group == 'G6B' else SEEDS
        records, refs = [], {}
        missing = []
        for seed in seeds:
            try:
                rows, ref = member(group,seed,cohort)
            except (FileNotFoundError,KeyError,ValueError) as error:
                missing.append({'seed':seed,'reason':str(error)})
                continue
            records.append(rows);refs[str(seed)]=ref
        if missing:
            groups[group]={'status':'PARTIAL' if records else 'NOT_RUN','missing':missing,
                           'complete_members':refs}
            continue
        ensemble=combine(cohort,records,seeds)
        target=RUNS/group/'val_ensemble_predictions.csv'
        atomic_csv(target,ensemble)
        groups[group]={'status':'COMPLETE','method':('fixed frozen global/local probability average' if group.startswith('G6')
            else 'equal arithmetic mean of sigmoid fixed-step seed logits'),'seeds':list(seeds),
            'members':refs,'seed_metrics':{str(seed):measure_rows(rows) for seed,rows in zip(seeds,records)},
            'ensemble':measure_rows(ensemble),'predictions_path':str(target),
            'predictions_sha256':sha256(target)}
    result={'status':'COMPLETE' if all(item['status']=='COMPLETE' for item in groups.values()) else 'PARTIAL',
            'cohort':'Val40','threshold':.5,'at':now(),'historical_references':historical,
            'groups':groups,'new_Test80_access':False}
    atomic_json(RESULTS/'val_metrics.json',result)
    if result['status']=='COMPLETE':
        table=['| 系统 | AUROC | ACC | SEN | SPE | BA | Brier | LogLoss |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,item in historical.items():
            metric=item['ensemble'];table.append('| '+name+' | '+' | '.join(f'{metric[k]:.4f}' for k in
                ('auroc','acc','sen','spe','ba','brier','logloss'))+' |')
        for name,item in groups.items():
            metric=item['ensemble'];table.append('| E15 '+name+' | '+' | '.join(f'{metric[k]:.4f}' for k in
                ('auroc','acc','sen','spe','ba','brier','logloss'))+' |')
        append_summary('全量 Val40 固定末步评价完成','\n'.join(table)+
            '\n\nVal40 指标在冻结训练协议下作开发描述，未用于epoch、阈值或超参数选择。')
    print(result['status'],flush=True)
    return 0 if result['status']=='COMPLETE' else 75


if __name__=='__main__':
    raise SystemExit(main())
