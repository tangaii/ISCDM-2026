"""Aggregate compact fixed perturbation predictions into G1-G6 metrics."""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
OUT = E16 / 'runs/ensembles'
RESULTS = E16 / 'results'


def read(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def metric(y, p):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float); pred = p >= .5
    pos, neg = int(y.sum()), int((y == 0).sum()); tp = int((pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum()); fp = neg-tn; fn = pos-tp
    sen = tp/pos if pos else None; spe = tn/neg if neg else None
    clip = np.clip(p, np.finfo(float).eps, 1-np.finfo(float).eps)
    return {'n':len(y),'positive':pos,'negative':neg,'auroc':float(roc_auc_score(y,p)) if pos and neg else None,
            'auprc':float(average_precision_score(y,p)) if pos else None,'acc':(tp+tn)/len(y),
            'ba':(sen+spe)/2 if sen is not None and spe is not None else None,'sen':sen,'spe':spe,
            'f1':2*tp/max(2*tp+fp+fn,1),'brier':float(np.mean((p-y)**2)),
            'logloss':float(-np.mean(np.where(y,np.log(clip),np.log1p(-clip)))),'tn':tn,'fp':fp,'fn':fn,'tp':tp}


def source_rows(path):
    records = read(path); result = {}
    for row in records:
        key = (row['stress'], row['case_id'], row['seed'], row['group'])
        if key in result: raise ValueError(f'duplicate stress member {key}')
        result[key] = row
    return records, result


def main():
    clean = {row['case_id']: row for row in read(OUT/'oof_predictions.csv')}
    if len(clean) != 158: raise ValueError('clean OOF must be complete before stress aggregation')
    sources = {}
    expected = {'system_c': 158*3*4, 'e15': 158*2*2*4, 'e14': 158*2*4}
    for name in ('system_c','e15','e14'):
        records, lookup = source_rows(OUT/f'stress_{name}.csv')
        if len(records) != expected[name]: raise ValueError(f'{name} stress row count {len(records)} != {expected[name]}')
        sources[name] = lookup
    conditions = ('thickness','blur','noise_gain')
    groups = ['G1','G2','G3','G4','G5','G6']
    outputs = {group:{'conditions':{},'clean':metric([int(row['label']) for row in clean.values()],[float(row[f'{group}_probability']) for row in clean.values()])} for group in groups}
    for stress in conditions:
        cases = sorted(clean)
        y = np.asarray([int(clean[case]['label']) for case in cases])
        pc=[]; pr1=[]; pr3=[]; pr4=[]
        for case in cases:
            pc.append(np.mean([float(sources['system_c'][(stress,case,str(seed),'G1')]['probability']) for seed in (503,1208,2026)]))
            pr1.append(np.mean([float(sources['e15'][(stress,case,str(seed),'G1')]['probability']) for seed in (503,1208)]))
            pr3.append(np.mean([float(sources['e15'][(stress,case,str(seed),'G3')]['probability']) for seed in (503,1208)]))
            pr4.append(np.mean([float(sources['e14'][(stress,case,str(seed),'G4')]['probability']) for seed in (503,1208)]))
        pc=np.asarray(pc);pr1=np.asarray(pr1);pr3=np.asarray(pr3);pr4=np.asarray(pr4)
        probabilities={'G1':pc,'G2':(pc+pr1)/2,'G3':(2*pc+pr1)/3,'G4':(2*pc+pr3)/3,'G5':(2*pc+pr4)/3,'G6':pc+np.clip((pr1-pc)/3,-.15,.15)}
        for group,p in probabilities.items():
            outputs[group]['conditions'][stress]=metric(y,p)
            outputs[group]['conditions'][stress]['mean_abs_probability_shift_vs_clean']=float(np.mean(np.abs(p-np.asarray([float(clean[c][f'{group}_probability']) for c in cases]))))
    for group in groups:
        stress_metrics=outputs[group]['conditions']
        outputs[group]['worst_stress_ba']=min(item['ba'] for item in stress_metrics.values())
        outputs[group]['worst_stress_sen']=min(item['sen'] for item in stress_metrics.values())
        outputs[group]['worst_stress_spe']=min(item['spe'] for item in stress_metrics.values())
        outputs[group]['worst_stress_auroc']=min(item['auroc'] for item in stress_metrics.values())
        outputs[group]['stress_ba_drop_vs_clean']=outputs[group]['clean']['ba']-outputs[group]['worst_stress_ba']
        outputs[group]['stress_sen_drop_vs_clean']=outputs[group]['clean']['sen']-outputs[group]['worst_stress_sen']
    result={'status':'COMPLETE','scope':'158-case OOF fixed classifier-level simulated acquisition perturbation','at':datetime.now().astimezone().isoformat(timespec='seconds'),
            'stressors':{'thickness':'E13 3.5 mm z PSF','blur':'E13 3x3x3 average blend .35','noise_gain':'E13 gain 1.07 + bias 45 HU + sd22 correlated/independent noise'},
            'member_rows':expected,'groups':outputs,'new_Test80_access':False,'old_Test200_access':False,
            'limitations':['Simulation uses fixed V5 classifier inputs and cannot establish real hospital or generator cross-distribution generalization.']}
    atomic(RESULTS/'robustness_metrics.json',result)
    state=json.loads((E16/'run_state.json').read_text());state.update({'stage':'ROBUSTNESS_COMPLETE','updated_at':result['at'],'robustness_metrics_sha256':__import__('hashlib').sha256((RESULTS/'robustness_metrics.json').read_bytes()).hexdigest()});atomic(E16/'run_state.json',state)
    print(json.dumps({'status':'COMPLETE','groups':{g:{'worst_stress_ba':outputs[g]['worst_stress_ba'],'worst_stress_sen':outputs[g]['worst_stress_sen']} for g in groups}},ensure_ascii=False),flush=True)


if __name__ == '__main__':main()
