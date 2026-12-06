"""GPAL branch, residual, Teacher, space-sensitivity and paired analyses."""
from __future__ import annotations

from pathlib import Path
from scipy.special import expit
from scipy.stats import binomtest,pearsonr,spearmanr
import numpy as np

from data import samples
from metrics import checked_rows,combine,measure,measure_rows
from settings import (CONFIGS,E14,RESULTS,RUNS,SEEDS,append_summary,atomic_json,
                      read_json,require,run_dir,sha256)

DIFF=('auroc','ba','acc','sen','spe','brier','logloss')


def paired_correlation(left,right):
    if np.std(left)==0 or np.std(right)==0:return {'pearson':None,'spearman':None}
    return {'pearson':float(pearsonr(left,right).statistic),
            'spearman':float(spearmanr(left,right).statistic)}


def metric_draws(y,p,z,indices):
    n=len(y);r=len(indices);weight=np.zeros((r,n),dtype=np.float64)
    np.add.at(weight,(np.arange(r)[:,None],indices),1.)
    positive=y==1;negative=~positive
    wp,wn=weight[:,positive],weight[:,negative]
    np_,nn=wp.sum(1),wn.sum(1)
    pred=p>=.5
    result={'acc':(weight@(pred==y))/(np_+nn),
            'brier':(weight@((p-y)**2))/(np_+nn),
            'logloss':(weight@(-np.where(y,np.log(np.clip(p,1e-15,1)),
                                      np.log(np.clip(1-p,1e-15,1)))))/(np_+nn)}
    onehot=(z[positive,None]>z[None,negative]).astype(np.float64)
    onehot+=.5*(z[positive,None]==z[None,negative])
    auc=np.einsum('bi,ij,bj->b',wp,onehot,wn)/(np_*nn)
    sen=(wp@pred[positive].astype(float))/np_
    spe=(wn@(~pred[negative]).astype(float))/nn
    result.update(auroc=auc,sen=sen,spe=spe,ba=(sen+spe)/2)
    return result


def paired_comparison(left,right,baseline_name,candidate_name,seed):
    y,p,z=left['arrays'];yb,pb,zb=right['arrays']
    require(np.array_equal(y,yb) and np.array_equal(left['ids'],right['ids'])
            and len(y)==len(p)==len(pb),'paired prediction patients do not align')
    stats=measure(y,p,z);base=measure(yb,pb,zb)
    rng=np.random.default_rng(seed);indices=rng.integers(0,len(y),size=(2000,len(y)))
    cand_draws=metric_draws(y,p,z,indices);base_draws=metric_draws(yb,pb,zb,indices)
    delta={name:stats[name]-base[name] for name in DIFF}
    interval={name:{'ci95_percentile':np.quantile(cand_draws[name]-base_draws[name],[.025,.975]).tolist(),
                    'valid_replicates':2000} for name in DIFF}
    correct=(p>=.5)==y;correct_base=(pb>=.5)==y
    left_only=int((correct&~correct_base).sum());right_only=int((~correct&correct_base).sum())
    return {'candidate':candidate_name,'reference':baseline_name,'delta':delta,'bootstrap_patient':interval,
            'candidate_metrics':stats,'reference_metrics':base,'candidate_only_correct':left_only,
            'reference_only_correct':right_only,'both_correct':int((correct&correct_base).sum()),
            'both_incorrect':int((~correct&~correct_base).sum()),
            'mcnemar_exact_p':float(binomtest(left_only,left_only+right_only,.5).pvalue)
                if left_only+right_only else 1.,
            'probability_correlation':paired_correlation(p,pb)}


def arrays_from(rows,prefix=''):
    y=np.asarray([int(row['label']) for row in rows],dtype=np.int64)
    probability=np.asarray([float(row[f'{prefix}probability']) for row in rows],dtype=np.float64)
    key=f'{prefix}logit'
    score=np.asarray([float(row[key]) for row in rows],dtype=np.float64) if key in rows[0] else probability
    ids=np.asarray([row['case_id'] for row in rows])
    return {'ids':ids,'arrays':(y,probability,score)}


def val_members(group,seed,val):
    if group=='G1':
        output=RUNS/'G1'/f'seed{seed}'/'val_predictions.csv'
        ref=read_json(output.parent/'reference_replay.json') if (output.parent/'reference_replay.json').exists() else None
        if ref:
            require(ref['status']=='PASS' and ref['source_weight_sha256']==
                    read_json(RESULTS/'audit.json')['references'][f'full/G2/{seed}']['sha256'],
                    'G1 development replay identity differs')
            return checked_rows(output,val)
        old=E14/'runs/G2'/f'seed{seed}'/'val_predictions.csv'
        return checked_rows(old,val)
    return checked_rows(run_dir(group,seed)/'val_predictions.csv',val)


def oof_members(group,train):
    path=RUNS/'OOF'/group/'oof_member_predictions.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        import csv
        rows=list(csv.DictReader(stream))
    result={}
    for seed in SEEDS:
        selected=[row for row in rows if int(row['seed'])==seed]
        selected=checked_rows_from_train(selected,train)
        result[seed]=selected
    return result


def checked_rows_from_train(rows,train):
    expected={sample['case_id']:sample for sample in train};by_id={}
    for row in rows:
        case=row['case_id']
        require(case in expected and case not in by_id and int(row['label'])==expected[case]['row']['label'],
                'OOF component record is duplicated or unauthorized')
        by_id[case]=row
    require(set(by_id)==set(expected),'OOF component records are incomplete')
    return [by_id[sample['case_id']] for sample in train]


def combine_members(cohort,member_rows,prefix=''):
    return combine(cohort,member_rows,SEEDS,prefix)


def ensemble_for(scope,group,cohort):
    if scope=='val':
        rows=RUNS/group/'val_ensemble_predictions.csv'
        return checked_rows(rows,cohort)
    return checked_rows(RUNS/'OOF'/group/'oof_predictions.csv',cohort)


def global_reference(scope,cohort,group='G1'):
    if scope=='val':
        refs=[checked_rows(E14/'runs/G1'/f'seed{seed}'/'val_predictions.csv',cohort) for seed in SEEDS]
        return combine(cohort,refs,SEEDS)
    return checked_rows(E14/'runs/OOF/G1/oof_predictions.csv',cohort)


def historical_reference(scope,group,cohort):
    if scope=='val':
        member=[checked_rows(E14/'runs'/group/f'seed{seed}'/'val_predictions.csv',cohort) for seed in SEEDS]
        return combine(cohort,member,SEEDS)
    return checked_rows(E14/'runs/OOF'/group/'oof_predictions.csv',cohort)


def summary_distribution(values):
    x=np.asarray(values,dtype=np.float64)
    if len(x)==0:return {'n':0}
    return {'n':int(len(x)),'mean':float(x.mean()),'median':float(np.median(x)),
            'std':float(x.std()),'p90':float(np.quantile(x,.9)),
            'p95':float(np.quantile(x,.95)),'min':float(x.min()),'max':float(x.max())}


def mechanism_for(scope,cohort,groups):
    reports={}
    baseline=global_reference(scope,cohort,'G1')
    y=np.asarray([int(row['label']) for row in baseline])
    global_base=np.asarray([float(row['probability']) for row in baseline])
    base_ok=(global_base>=.5)==y
    for group in groups:
        if scope=='val':
            members=[val_members(group,seed,cohort) for seed in SEEDS]
        else:
            members_by_seed=oof_members(group,cohort)
            members=[members_by_seed[seed] for seed in SEEDS]
        full=combine_members(cohort,members)
        global_only=combine_members(cohort,members,'global_')
        local=combine_members(cohort,members,'raw_local_')
        effective=combine_members(cohort,members,'effective_local_')
        _,pfull,_=array_values(full);_,pglobal,_=array_values(global_only)
        ok=(pfull>=.5)==y;good=(pglobal>=.5)==y
        residual=np.asarray([[float(row['raw_local_logit']) for row in member] for member in members])
        effective_residual=np.asarray([[float(row['effective_local_logit']) for row in member] for member in members])
        item={'full':measure_rows(full),'global_only':measure_rows(global_only),
            'local_logit_diagnostic_only':measure_rows(local),
            'effective_local_logit_diagnostic_only':measure_rows(effective),
            'global_path_delta_vs_E14_G1':{metric:measure_rows(global_only)[metric]-measure_rows(baseline)[metric]
                for metric in DIFF},
            'full_minus_global':{metric:measure_rows(full)[metric]-measure_rows(global_only)[metric]
                for metric in DIFF},
            'global_correct_full_wrong':int((good&~ok).sum()),
            'global_wrong_full_correct':int((~good&ok).sum()),
            'both_wrong':int((~good&~ok).sum()),'both_correct':int((good&ok).sum()),
            'probability_change_mean_abs':float(np.abs(pfull-pglobal).mean()),
            'residual_by_seed':{str(seed):{'raw_all':summary_distribution(residual[i]),
                'raw_positive':summary_distribution(residual[i][y==1]),
                'raw_negative':summary_distribution(residual[i][y==0]),
                'effective_all':summary_distribution(effective_residual[i]),
                'effective_positive':summary_distribution(effective_residual[i][y==1]),
                'effective_negative':summary_distribution(effective_residual[i][y==0])}
                for i,seed in enumerate(SEEDS)}}
        if group=='G5':
            item['bounded_tau']=2.
            item['saturation_rate_abs_ge_0_95_tau']=float((np.abs(effective_residual)>=1.9).mean())
            item['high_confidence_errors']={'global':int((((pglobal>=.9)|(pglobal<=.1))&~good).sum()),
                'full':int((((pfull>=.9)|(pfull<=.1))&~ok).sum())}
        if group.startswith('G6A'):
            item['frozen_global_max_abs_logit_difference_vs_E14_G1']=(
                frozen_global_difference(scope,cohort,members))
        reports[group]=item
    return reports


def array_values(rows):
    return (np.asarray([int(r['label']) for r in rows]),
            np.asarray([float(r['probability']) for r in rows],dtype=np.float64),
            np.asarray([float(r['logit']) for r in rows],dtype=np.float64))


def frozen_global_difference(scope,cohort,members):
    reference=global_reference(scope,cohort,'G1')
    rows=combine_members(cohort,members,'global_')
    require([r['case_id'] for r in reference]==[r['case_id'] for r in rows],
            'frozen global row order differs')
    return max(abs(float(a['logit'])-float(b['logit'])) for a,b in zip(reference,rows,strict=True))


def spatial_sensitivity(cohort):
    outputs={}
    for group in ('G1','G2','G3','G4','G5','G6A','G6B'):
        if group=='G6B':seeds=(503,1208,2026)
        else:seeds=SEEDS
        members=[];spatial_available=True
        for seed in seeds:
            file=run_dir(group,seed)/'val_predictions.csv'
            rows=checked_rows(file,cohort)
            if 'shuffled_logit' not in rows[0] or 'uniform_logit' not in rows[0]:spatial_available=False
            members.append(rows)
        if not spatial_available:
            outputs[group]={'status':'NOT_AVAILABLE','reason':'saved full-validation forward has no spatial perturbation logits'}
            continue
        result={}
        for name,prefix in (('aorta',''),('weight_multiset_permuted','shuffled_'),('valid_tokens_uniform','uniform_')):
            merged=combine(cohort,members,seeds,prefix)
            result[name]={'metrics':measure_rows(merged),
                'mean_abs_probability_change_vs_aorta':float(np.mean([abs(float(a['probability'])-float(b['probability']))
                    for a,b in zip(merged,combine(cohort,members,seeds),strict=True)]))}
        outputs[group]={'status':'COMPLETE','scope':'fixed-model single-backbone-forward spatial sensitivity',
            'valid_token_restriction':'uniform and permutation support limited to non-padding tokens',
            'conditions':result}
    return outputs


def paired_analysis():
    val=samples('val');train=samples('train')
    val_predictions={}
    oof_predictions={}
    for group in ('G1','G2','G3','G4','G5','G6A'):
        val_predictions[group]=array_packet(ensemble_for('val',group,val))
        oof_predictions[group]=array_packet(ensemble_for('oof',group,train))
    for scope,cohort,storage in (('val',val,val_predictions),('oof',train,oof_predictions)):
        for ref in ('G1','G4','G6'):
            raw=historical_reference(scope,ref,cohort)
            storage[f'E14 {ref}']=array_packet(raw)
        if scope=='val':
            for seed in SEEDS:
                rows=checked_rows(E14/'runs/G2'/f'seed{seed}'/'val_predictions.csv',val)
            storage['E14 G2']=array_packet(combine(val,[checked_rows(E14/'runs/G2'/f'seed{s}'/'val_predictions.csv',val)
                                                        for s in SEEDS],SEEDS))
    comparisons=(('G1','E14 G1'),('G1','E14 G4'),('G2','G1'),('G2','E14 G4'),
                 ('G3','G1'),('G3','E14 G4'),('G4','G2'),('G4','G3'),('G4','G1'),
                 ('G4','E14 G4'),('G5','G4'),('G5','E14 G4'),('G6A','E14 G1'),
                 ('G6A','E14 G4'))
    e14_spec=read_json(E14/'configs/protocol.json')['metrics']
    result={'status':'COMPLETE','bootstrap_draws':e14_spec['bootstrap_draws'],
        'bootstrap_seed':e14_spec['bootstrap_seed'],'multiple_comparison_control':'NOT_APPLIED_EXPLORATORY',
        'limitations':['Patient-level paired bootstrap resamples fixed predictions and not retraining or candidate selection.',
            'Val40 and Train158 are single-center and not suitable for hospital-cluster bootstrap.',
            'The classification OOF conditions on a generator fitted on upstream Train160.'],
        'comparisons':{scope:{f'{left} vs {right}':paired_comparison(storage[left],storage[right],right,left,
            int(e14_spec['bootstrap_seed'])+index)
            for index,(left,right) in enumerate(comparisons) if left in storage and right in storage}
            for scope,storage in (('val40',val_predictions),('oof158',oof_predictions))}}
    atomic_json(RESULTS/'paired_statistics.json',result)
    return result


def array_packet(rows):
    y,p,z=array_values(rows)
    return {'ids':np.asarray([r['case_id'] for r in rows]),'arrays':(y,p,z)}


def main():
    val=samples('val');train=samples('train')
    groups=('G1','G2','G3','G4','G5','G6A')
    global_results={'val40':mechanism_for('val',val,groups),
                    'oof158':mechanism_for('oof',train,groups)}
    interaction={scope:{metric:global_results[scope]['G4']['full'][metric]
            -global_results[scope]['G3']['full'][metric]
            -global_results[scope]['G2']['full'][metric]
            +global_results[scope]['G1']['full'][metric]
            for metric in DIFF}
        for scope in ('val40','oof158')}
    result={'status':'COMPLETE','at':read_json(RESULTS/'oof_metrics.json')['at'],
        'protocol_sha256':sha256(CONFIGS/'protocol.json'),
        'global_preservation':global_results,
        'teacher_global_interaction_g4_minus_g3_minus_g2_plus_g1':interaction,
        'spatial_sensitivity_val40':spatial_sensitivity(val),
        'teacher_training_alignment':teacher_alignment(groups),
        'lightweight_gradient_diagnostics':gradient_diagnostics(),
        'limits':['Teacher cosine uses training-range augmented inputs and is not a validation or external Teacher assessment.',
                  'Spatial permutation is a fixed-model sensitivity test, not a retrained causal ablation.',
                  'The OOF estimate conditions on fixed V5 generator trained on larger Train160.']}
    atomic_json(RESULTS/'mechanism_analysis.json',result)
    paired=paired_analysis()
    append_summary('全局保持与必要机制及配对统计',
        f"全局/完整分支及 G5 有界残差分析在 Val40 与 158 例折外预测上完成。五折交互作用为 Teacher 与全局监督的差分中的差分，详见 `results/mechanism_analysis.json`。"
        f"病例级配对Bootstrap使用 2000 次重采样，检验和置信区间属固定预测的探索性比较。见 `results/paired_statistics.json`。")
    print('mechanism and paired analysis complete',flush=True)
    return 0


def gradient_diagnostics():
    result={'scope':'one shared parameter backbone.norm.weight at fixed full-training steps 100 and 400',
            'groups':{}}
    for group in ('G1','G2','G3','G4','G5'):
        if group=='G1':
            result['groups'][group]={'status':'NOT_APPLICABLE_REUSED_E14_G2'}
            continue
        record=read_json(run_dir(group,503)/'training.json')
        diagnostics=record.get('gradient_diagnostics',{})
        result['groups'][group]={'status':'COMPLETE' if set(diagnostics)=={'100','400'} else 'PARTIAL',
                                 'seed':503,'nodes':diagnostics}
    return result


def teacher_alignment(groups):
    output={}
    for scope in ('full','OOF'):
        output[scope]={}
        for group in ('G2','G4','G5'):
            seeds={}
            for seed in SEEDS:
                metrics=read_json(run_dir(group,seed,None if scope=='full' else 1)/'epoch_metrics.json')
                if scope=='full':
                    epochs=metrics['train_epochs']
                    selected=epochs[-1]['kd']
                    seeds[str(seed)]={'final_epoch_kd':selected,'estimated_mean_cosine':1.-selected}
                else:
                    by_fold={}
                    for fold in range(1,6):
                        item=read_json(run_dir(group,seed,fold)/'epoch_metrics.json')['train_epochs'][-1]
                        by_fold[str(fold)]={'final_epoch_kd':item['kd'],'estimated_mean_cosine':1.-item['kd']}
                    seeds[str(seed)]={'folds':by_fold}
            output[scope][group]=seeds
    return output


if __name__=='__main__':
    raise SystemExit(main())
