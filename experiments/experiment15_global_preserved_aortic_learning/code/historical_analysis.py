"""Paired old_Test200 description after the final E15 freeze."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr

from data import samples
from metrics import checked_rows, measure
from settings import (CONFIGS, E14, RESULTS, RUNS, append_summary, atomic_json,
                      read_json, require, sha256)
from historical import subgroup_records

METRICS=('auroc','acc','sen','spe','ba','brier','logloss')
NEW=('G1','G2','G3','G4','G5','G6A','G6B')
REFERENCES=('System C','E13 G4','E14 G1','E14 G2','E14 G4','E14 G6')


def with_cohort_metadata(rows, cohort):
    metadata={str(item['case_id']):{
        'hospital':item['row']['hospital'],
        'equipment':item['row']['equipment'],
        'spacing_z_mm':str(item['row']['spacing_z'])}
        for item in cohort}
    enriched=[]
    for row in rows:
        item=dict(row)
        item.update({key:value for key,value in metadata[str(row['case_id'])].items()
                     if key not in item})
        enriched.append(item)
    return enriched


def bootstrap_weights(cohort, draws, seed):
    n=len(cohort)
    rng=np.random.default_rng(seed)
    sample=rng.integers(0,n,size=(draws,n))
    patient=np.zeros((draws,n),dtype=np.float64)
    np.add.at(patient,(np.arange(draws)[:,None],sample),1.)
    hospitals=np.asarray([str(item['row']['hospital']) for item in cohort])
    centers,indices=np.unique(hospitals,return_inverse=True)
    if len(centers)<2:
        return patient,None,int(len(centers))
    selected=rng.integers(0,len(centers),size=(draws,len(centers)))
    counts=np.zeros((draws,len(centers)),dtype=np.float64)
    np.add.at(counts,(np.arange(draws)[:,None],selected),1.)
    return patient,counts[:,indices],int(len(centers))


def boot_metrics(y,p,z,weight):
    positive=y==1
    negative=~positive
    wp,wn=weight[:,positive],weight[:,negative]
    npos,nneg=wp.sum(1),wn.sum(1)
    valid=(npos>0)&(nneg>0)
    pred=p>=.5
    clipped=np.clip(p,np.finfo('float64').eps,1-np.finfo('float64').eps)
    loss=-np.where(y==1,np.log(clipped),np.log1p(-clipped))
    output={'acc':weight@(pred==y)/(npos+nneg),
            'brier':weight@((p-y)**2)/(npos+nneg),
            'logloss':weight@loss/(npos+nneg)}
    output['sen']=np.full(len(weight),np.nan)
    output['spe']=np.full(len(weight),np.nan)
    output['auroc']=np.full(len(weight),np.nan)
    output['sen'][npos>0]=wp[npos>0]@pred[positive].astype(float)/npos[npos>0]
    output['spe'][nneg>0]=wn[nneg>0]@(~pred[negative]).astype(float)/nneg[nneg>0]
    score_pairs=(z[positive,None]>z[None,negative]).astype(np.float64)
    score_pairs+=.5*(z[positive,None]==z[None,negative])
    output['auroc'][valid]=np.einsum('bi,ij,bj->b',wp[valid],score_pairs,wn[valid],optimize=True)/(npos[valid]*nneg[valid])
    output['ba']=(output['sen']+output['spe'])/2
    return output


def packet(rows):
    y=np.asarray([int(row['label']) for row in rows],dtype=np.int64)
    p=np.asarray([float(row['probability']) for row in rows],dtype=np.float64)
    z=np.asarray([float(row.get('logit',row['probability'])) for row in rows],dtype=np.float64)
    return y,p,z


def correlation(a,b):
    if np.std(a)==0 or np.std(b)==0:
        return {'pearson':None,'spearman':None}
    return {'pearson':float(pearsonr(a,b).statistic),
            'spearman':float(spearmanr(a,b).statistic)}


def paired(left,right,cache):
    y,p,z=left['packet'];yr,pr,zr=right['packet']
    require(np.array_equal(y,yr),'old_Test200 paired labels differ')
    correct=(p>=.5)==y
    reference_correct=(pr>=.5)==y
    left_only=int((correct&~reference_correct).sum())
    right_only=int((~correct&reference_correct).sum())
    intervals={}
    for scope in ('patient','hospital'):
        left_draw=cache[left['name']][scope]
        right_draw=cache[right['name']][scope]
        if left_draw is None or right_draw is None:
            intervals[scope]=None
            continue
        intervals[scope]={}
        for key in METRICS:
            delta=left_draw[key]-right_draw[key]
            valid=delta[np.isfinite(delta)]
            intervals[scope][key]={'ci95_percentile':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
                                   'valid_replicates':int(len(valid))}
    return {'candidate':left['name'],'reference':right['name'],
        'delta':{key:measure(y,p,z)[key]-measure(yr,pr,zr)[key] for key in METRICS},
        'bootstrap':intervals,'candidate_only_correct':left_only,
        'reference_only_correct':right_only,'both_correct':int((correct&reference_correct).sum()),
        'both_incorrect':int((~correct&~reference_correct).sum()),
        'mcnemar_exact_p':float(binomtest(left_only,left_only+right_only,.5).pvalue)
            if left_only+right_only else 1.,'probability_correlation':correlation(p,pr)}


def main():
    freeze=CONFIGS/'historical_evaluation_freeze.json'
    require(freeze.is_file() and read_json(freeze)['status']=='FROZEN'
            and read_json(freeze)['old_Test200_may_not_change_selection'],
            'old_Test200 paired analysis requires the final sealed system')
    result=read_json(RESULTS/'old_test_metrics.json')
    require(result['status']=='COMPLETE' and result['freeze_sha256']==sha256(freeze),
            'old_Test200 result is incomplete or belongs to another freeze')
    cohort=samples('test')
    e14=read_json(E14/'results/old_test_metrics.json')
    systems={}
    for name in NEW:
        path=RUNS/name/'old_test_predictions.csv'
        systems[name]={'name':name,'packet':packet(checked_rows(path,cohort))}
    aliases={'System C':'System C','E13 G4':'E13 G4','E14 G1':'G1','E14 G2':'G2',
             'E14 G4':'G4','E14 G6':'G6'}
    for name,legacy_name in aliases.items():
        source=e14['references'].get(legacy_name)
        if source is None and legacy_name in e14['systems']:
            source=e14['per_seed'][legacy_name]
        record=e14['references'].get(legacy_name)
        if record is not None:
            path=Path(record['sources']['ensemble']['path'])
            require(sha256(path)==record['sources']['ensemble']['sha256'],
                    f'historical reference changed for {name}')
        else:
            path=E14/'runs'/legacy_name/'old_test_predictions.csv'
        systems[name]={'name':name,'packet':packet(checked_rows(path,cohort))}
    patient_w,hospital_w,centers=bootstrap_weights(cohort,2000,240615)
    cache={}
    for name,item in systems.items():
        y,p,z=item['packet']
        cache[name]={'patient':boot_metrics(y,p,z,patient_w),
                     'hospital':None if hospital_w is None else boot_metrics(y,p,z,hospital_w)}
    pairs=[]
    for candidate in NEW:
        for reference in ('System C','E14 G4'):
            pairs.append((candidate,reference))
    pairs.append(('G1','E14 G1'))
    comparisons={}
    for candidate,reference in pairs:
        comparisons[f'{candidate} vs {reference}']=paired(systems[candidate],systems[reference],cache)
    output={'status':'COMPLETE','cohort':'old_Test200','freeze_sha256':sha256(freeze),
        'draws':2000,'seed':240615,'hospital_clusters':centers,
        'hospital_ci_status':'ESTIMATED_DESCRIPTIVE' if centers>1 else 'INDETERMINATE_SINGLE_CENTER',
        'comparisons':comparisons,
        'limitations':['Intervals resample fixed predictions and do not capture retraining or selection uncertainty.',
                       'Hospital clusters are few and intervals are descriptive.',
                       'Historical data were consulted only after the deployment freeze.'],
        'new_Test80_access':False}
    atomic_json(RESULTS/'old_test_paired.json',output)
    subgroup_path=RESULTS/'old_test_subgroups.json'
    subgroup_result=read_json(subgroup_path)
    reference_sources={
        'System C':Path(e14['references']['System C']['sources']['ensemble']['path']),
        'E13 G4':Path(e14['references']['E13 G4']['sources']['ensemble']['path']),
        'E13 G5':Path(e14['references']['E13 G5']['sources']['ensemble']['path']),
        'E13 G6':Path(e14['references']['E13 G6']['sources']['ensemble']['path']),
        'E14 G1':E14/'runs/G1/old_test_predictions.csv',
        'E14 G2':E14/'runs/G2/old_test_predictions.csv',
        'E14 G4':E14/'runs/G4/old_test_predictions.csv',
        'E14 G6':E14/'runs/G6/old_test_predictions.csv'}
    for name,path in reference_sources.items():
        rows=with_cohort_metadata(checked_rows(path,cohort),cohort)
        subgroup_result['groups'][name]=subgroup_records(rows)
    subgroup_result['reference_source_note']='Frozen upstream predictions and E14 cache references, analyzed only after the E15 freeze.'
    atomic_json(subgroup_path,subgroup_result)
    append_summary('old_Test200病例配对与医院聚类描述',
        f"冻结后按2000次病例及医院簇重采样完成配对分析。医院簇数为{centers}，区间仅作固定预测的描述，完整结果见 `results/old_test_paired.json`。")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
