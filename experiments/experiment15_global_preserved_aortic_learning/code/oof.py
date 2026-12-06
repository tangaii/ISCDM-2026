"""Assemble complete frozen five-fold E15 predictions from fixed endpoints."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from data import cohort, samples
from metrics import checked_rows, combine, measure_rows
from settings import (CONFIGS, E14, RESULTS, RUNS, SEEDS, append_summary, atomic_csv, atomic_json,
                      digest, now, read_json, require, run_dir, sha256)


def fold_result(group, seed, fold, fit, held):
    out = run_dir(group, seed, fold)
    config = read_json(out/'config.json')
    proof = read_json(out/'checkpoint_verification.json')
    training = read_json(out/'training.json')
    weight = out/'best.pt'
    prediction = out/'held_predictions.csv'
    require(config['group'] == group and config['seed'] == seed and config['fold'] == fold
            and config['updates'] == 480 and config['epochs'] == 15
            and config['protocol_sha256'] == sha256(CONFIGS/'protocol.json')
            and config['folds_sha256'] == sha256(CONFIGS/'folds.json')
            and config['fit_case_ids_sha256'] == digest([s['case_id'] for s in fit])
            and config['fit_patient_groups_sha256'] == digest(sorted(s['row']['patient_group'] for s in fit))
            and config['held_ids_sha256'] == digest([s['case_id'] for s in held])
            and config['train_n'] == len(fit) and config['held_n'] == len(held),
            f'fold training scope or identity mismatch for {group}/seed{seed}/fold{fold}')
    require(training['status'] == 'COMPLETE' and proof['status'] == 'PASS',
            f'fold checkpoint verification incomplete for {group}/seed{seed}/fold{fold}')
    require(training['step'] == proof['step'] == 480 and training['sample_presentations'] == 480*4
            and training['weight_sha256'] == proof['weight_sha256'] == sha256(weight)
            and proof['config_sha256'] == sha256(out/'config.json')
            and proof['predictions_sha256'] == sha256(prediction),
            f'fold fixed-budget artifact mismatch for {group}/seed{seed}/fold{fold}')
    records=checked_rows(prediction,held)
    require(len(records)==len(held),'held predictions are incomplete')
    return records, {'weight_path':str(weight),'weight_sha256':sha256(weight),
        'config_sha256':sha256(out/'config.json'),'prediction_sha256':sha256(prediction),
        'step':480,'fit_ids_sha256':config['fit_case_ids_sha256'],
        'held_ids_sha256':config['held_ids_sha256']}


def pooled_components(rows_by_seed,case_order):
    lookups=[{row['case_id']:row for row in rows} for rows in rows_by_seed]
    output=[]
    for case in case_order:
        sample=lookups[0][case]
        result={'case_id':case,'label':int(sample['label']),'fold':int(sample['fold'])}
        for name in ('global','raw_local','effective_local','shuffled','uniform'):
            key=f'{name}_logit'
            if all(key in lookup[case] and lookup[case][key] not in ('',None) for lookup in lookups):
                probs=[expit(np.float64(lookup[case][key])) for lookup in lookups]
                result[f'{name}_probability']=float(np.mean(probs,dtype=np.float64))
        output.append(result)
    return output


def assemble_group(group,plan,train):
    case_order=[item['case_id'] for item in train]
    by_seed={seed:{} for seed in SEEDS}
    ensemble_records={}
    fold_reports={}
    provenance={}
    for fold in range(1,6):
        fit,held=cohort(fold)
        member_rows=[]; member_refs={}
        for seed in SEEDS:
            rows,ref=fold_result(group,seed,fold,fit,held)
            for row in rows:
                require(row['case_id'] not in by_seed[seed],f'duplicate OOF row {group}/{seed}/{row["case_id"]}')
                row['fold']=fold
                row['seed']=seed
                by_seed[seed][row['case_id']]=row
            member_rows.append(rows);member_refs[str(seed)]=ref
        fold_ensemble=combine(held,member_rows,SEEDS)
        for row in fold_ensemble:
            row['fold']=fold
            require(row['case_id'] not in ensemble_records,'duplicate OOF ensemble patient')
            ensemble_records[row['case_id']]=row
        fold_reports[str(fold)]={'fit_n':len(fit),'held_n':len(held),
            'fit_ids_sha256':digest([s['case_id'] for s in fit]),
            'held_ids_sha256':digest([s['case_id'] for s in held]),
            'seed_metrics':{str(seed):measure_rows(rows) for seed,rows in zip(SEEDS,member_rows)},
            'ensemble':measure_rows(fold_ensemble),'members':member_refs}
    require(all(set(values)==set(case_order) for values in by_seed.values())
            and set(ensemble_records)==set(case_order),'OOF rows do not cover exactly Train158')
    ordered_seeds=[[values[case] for case in case_order] for values in by_seed.values()]
    ordered_ensemble=[ensemble_records[case] for case in case_order]
    all_rows=[row for seed_rows in ordered_seeds for row in seed_rows]
    all_rows_by_case=[{row['case_id']:row for row in seed_rows} for seed_rows in ordered_seeds]
    component_rows=pooled_components(ordered_seeds,case_order)
    destination=RUNS/'OOF'/group
    destination.mkdir(parents=True,exist_ok=True)
    atomic_csv(destination/'oof_predictions.csv',ordered_ensemble)
    atomic_csv(destination/'oof_member_predictions.csv',all_rows)
    atomic_csv(destination/'oof_components.csv',component_rows)
    pooled_seed_metrics={str(seed):measure_rows(rows) for seed,rows in zip(SEEDS,ordered_seeds)}
    pooled_global=[{'case_id':case,'label':int(all_rows_by_case[0][case]['label']),
                    'probability':float(np.mean([expit(np.float64(values[case]['global_logit'])) for values in all_rows_by_case]))}
                   for case in case_order]
    result={'status':'COMPLETE','scope':'CLASSIFIER_LEVEL_OOF_WITH_FIXED_GENERATOR','n_unique':158,
        'positive':sum(int(item['row']['label']) for item in train),'negative':158-sum(int(item['row']['label']) for item in train),
        'folds_sha256':sha256(CONFIGS/'folds.json'),'protocol_sha256':sha256(CONFIGS/'protocol.json'),
        'ensemble':measure_rows(ordered_ensemble),'seed_metrics':pooled_seed_metrics,
        'global_only':measure_rows(pooled_global),'folds':fold_reports,
        'predictions_path':str(destination/'oof_predictions.csv'),
        'predictions_sha256':sha256(destination/'oof_predictions.csv'),
        'member_predictions_sha256':sha256(destination/'oof_member_predictions.csv'),
        'components_sha256':sha256(destination/'oof_components.csv'),
        'upstream_limitations':['V5 is fixed and was trained on the original Train160, including outer-held patients.',
            'Train158 and Val40 represent one hospital and reuse the prior E14 development partition.'],
        'fold_provenance':{str(f):v['members'] for f,v in fold_reports.items()}}
    atomic_json(destination/'oof_metrics.json',result)
    return result


def main():
    plan=read_json(CONFIGS/'oof_plan.json')
    require(plan['status']=='FROZEN_BEFORE_TRAINING' and plan['groups']==['G1','G2','G3','G4','G5','G6A']
            and plan['protocol_sha256']==sha256(CONFIGS/'protocol.json')
            and plan['folds_sha256']==sha256(CONFIGS/'folds.json'),'frozen full OOF plan differs')
    train=samples('train')
    existing=read_json(E14/'results/oof_metrics.json')['groups']
    reports={}
    for group in plan['groups']:
        reports[group]=assemble_group(group,plan,train)
        print(group,reports[group]['ensemble']['auroc'],reports[group]['ensemble']['ba'],flush=True)
    historical={name:{'status':'COMPLETE','ensemble':record['ensemble']}
                for name,record in existing.items() if name in ('G1','G4','G6')}
    historical['E14 G2']={'status':'NOT_RUN','reason':'E14 G2 had no complete compatible OOF'}
    historical['G6B']={'status':'NOT_APPLICABLE','reason':'System C frozen bases lack matching folds'}
    status='COMPLETE' if all(reports[name]['status']=='COMPLETE' for name in plan['groups']) else 'PARTIAL'
    output={'status':status,'scope':'CLASSIFIER_LEVEL_OOF_WITH_FIXED_GENERATOR','at':now(),
        'plan_sha256':sha256(CONFIGS/'oof_plan.json'),'folds_sha256':sha256(CONFIGS/'folds.json'),
        'historical_references':historical,'groups':reports,'new_Test80_access':False}
    atomic_json(RESULTS/'oof_metrics.json',output)
    if status=='COMPLETE':
        rows=['| 组别 | AUROC | ACC | SEN | SPE | BA | Brier | LogLoss |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
        for group,item in reports.items():
            metric=item['ensemble']
            rows.append('| E15 '+group+' | '+' | '.join(f'{metric[key]:.4f}' for key in
                ('auroc','acc','sen','spe','ba','brier','logloss'))+' |')
        append_summary('G1—G5 与 G6A 完整双 seed 五折 OOF',
            '\n'.join(rows)+'\n\n所有 158 例均为一次 outer-held 预测。结果为 classifier-level OOF with fixed generator，'
            '折外病例在V5上游生成器曾参与的Train160范围内。')
    print(status,flush=True)
    return 0 if status=='COMPLETE' else 75


if __name__=='__main__':
    raise SystemExit(main())
