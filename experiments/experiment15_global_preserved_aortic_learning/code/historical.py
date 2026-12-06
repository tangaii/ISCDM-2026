"""Run the one-time frozen old_Test200 descriptive evaluation."""
from __future__ import annotations

import argparse
import csv
import fcntl
from pathlib import Path

import numpy as np
import torch

from data import samples
from metrics import checked_rows,combine,measure,measure_rows
from prediction import load_model,predict,torch_runtime
from settings import (CONFIGS,E14,RESULTS,RUNS,SEEDS,atomic_csv,atomic_json,now,read_json,
                      require,run_dir,sha256,state,append_summary)

ALL=('System C','E13 G4','E14 G1','E14 G2','E14 G4','E14 G6','G1','G2','G3','G4','G5','G6A','G6B')
NEW=('G1','G2','G3','G4','G5','G6A','G6B')


def old_rows_for_e14(group,seed,cohort):
    source_group={'E14 G1':'G1','E14 G2':'G2','E14 G4':'G4','E14 G6':'G6'}[group]
    return checked_rows(E14/'runs'/source_group/f'seed{seed}'/'old_test_predictions.csv',cohort)


def threshold_points(y,p):
    values=np.unique(np.r_[0.,p,1.])
    points=[]
    for threshold in values:
        pred=p>=threshold
        pos=y==1;neg=~pos
        sen=float((pred[pos]).mean()) if pos.any() else None
        spe=float((~pred[neg]).mean()) if neg.any() else None
        points.append((threshold,sen,spe))
    valid_sen=[x for x in points if x[2] is not None and x[2]>=.85]
    valid_spe=[x for x in points if x[1] is not None and x[1]>=.89]
    return {'sen_at_spe85':max(valid_sen,key=lambda x:(x[1],x[2],-x[0]))[1] if valid_sen else None,
            'spe_at_sen89':max(valid_spe,key=lambda x:(x[2],x[1],-x[0]))[2] if valid_spe else None}


def high_confidence(rows):
    return int(sum(((float(row['probability'])>=.9)|(float(row['probability'])<=.1))
                   and int(row['predicted_label_0_5'])!=int(row['label']) for row in rows))


def run_group(group,cohort,device):
    seeds=(503,1208,2026) if group=='G6B' else SEEDS
    members=[];refs={}
    for seed in seeds:
        if group=='G1':
            rows=old_rows_for_e14('E14 G2',seed,cohort)
            ref=read_json(RESULTS/'audit.json')['references'][f'full/G2/{seed}']
            source=E14/'runs/G2'/f'seed{seed}'/'old_test_predictions.csv'
        elif group.startswith('E14 '):
            rows=old_rows_for_e14(group,seed,cohort)
            ref=read_json(RESULTS/'audit.json')['references'][f'full/{group.split()[-1]}/{seed}']
            source=E14/'runs'/group.split()[-1]/f'seed{seed}'/'old_test_predictions.csv'
        else:
            model,ref=load_model(group,seed,device)
            rows=predict(model,cohort,device,spatial=False,release=True)
            out=run_dir(group,seed)
            atomic_csv(out/'old_test_predictions.csv',rows)
            atomic_json(out/'old_test_metrics.json',{'status':'COMPLETE','metrics':measure_rows(rows),
                'fixed_step':600,'weight_sha256':ref.get('weight_sha256',ref.get('sha256')),
                'predictions_sha256':sha256(out/'old_test_predictions.csv')})
            del model
            torch.cuda.empty_cache()
            source=out/'old_test_predictions.csv'
        members.append(rows)
        refs[str(seed)]={'path':str(source),'sha256':sha256(source),
                         'weight_sha256':ref.get('weight_sha256',ref.get('sha256'))}
    merged=combine(cohort,members,seeds)
    target=RUNS/group/'old_test_predictions.csv'
    atomic_csv(target,merged)
    return {'status':'COMPLETE','method':'equal arithmetic mean of member probabilities',
            'seeds':list(seeds),'seed_metrics':{str(s):measure_rows(r) for s,r in zip(seeds,members)},
            'ensemble':measure_rows(merged),'high_confidence_errors':high_confidence(merged),
            'roc_workpoints':threshold_points(np.asarray([int(x['label']) for x in merged]),
                                              np.asarray([float(x['probability']) for x in merged])),
            'members':refs,'predictions_path':str(target),'predictions_sha256':sha256(target)}


def subgroup_records(rows):
    result={}
    y=np.asarray([int(r['label']) for r in rows])
    for field in ('equipment','hospital'):
        values=sorted({r[field] for r in rows})
        result[field]={}
        for value in values:
            part=[r for r in rows if r[field]==value]
            yy=np.asarray([int(r['label']) for r in part]);pp=np.asarray([float(r['probability']) for r in part])
            record={'n':len(part),'positive':int(yy.sum()),'negative':int((yy==0).sum()),
                    'metrics':measure(yy,pp) if len(np.unique(yy))==2 else measure(yy,pp),
                    'single_class_auroc_not_interpretable':len(np.unique(yy))<2}
            result[field][str(value)]=record
    spacing=np.asarray([float(r['spacing_z_mm']) for r in rows])
    bins=[('<=1.5',spacing<=1.5),('1.5-3.0',(spacing>1.5)&(spacing<=3.)),('>3.0',spacing>3.)]
    # Preserve tiny subgroup sizes and allow single-class metric outputs with AUROC=None.
    result['spacing_z_mm']={}
    for entry in bins:
        name,mask=entry
        part=[r for r,keep in zip(rows,mask,strict=True) if keep]
        if not part:continue
        yy=np.asarray([int(r['label']) for r in part]);pp=np.asarray([float(r['probability']) for r in part])
        result['spacing_z_mm'][name]={'n':len(part),'positive':int(yy.sum()),'negative':int((yy==0).sum()),
            'metrics':measure(yy,pp),'single_class_auroc_not_interpretable':len(np.unique(yy))<2}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',nargs='+',choices=ALL,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--merge',action='store_true')
    args=parser.parse_args()
    freeze=CONFIGS/'historical_evaluation_freeze.json'
    require(freeze.is_file() and read_json(freeze)['status']=='FROZEN',
            'old_Test200 is locked until E15 final freeze')
    output=RESULTS/'old_test_metrics.json'
    if output.exists() and not args.merge:
        raise ValueError('old_Test200 evaluation is already published and may run only once')
    if not args.merge:
        cohort=samples('test');torch_runtime();device=torch.device(args.device)
        require(device.type=='cuda' and torch.cuda.is_bf16_supported(),'old_Test200 requires BF16 PPU')
        partial_path=RESULTS/'old_test_partial.json'
        lock_path=RUNS/'historical_partial.lock'
        for group in args.groups:
            result=run_group(group,cohort,device)
            with lock_path.open('a') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                previous=read_json(partial_path) if partial_path.exists() else {
                    'status':'PARTIAL','groups':{},'freeze_sha256':sha256(freeze),'new_Test80_access':False}
                require(previous['freeze_sha256']==sha256(freeze),'historical group belongs to another freeze')
                previous['groups'][group]=result
                previous['updated_at']=now()
                atomic_json(partial_path,previous)
            print(group,result['ensemble']['auroc'],flush=True)
        # The merge step is separate so two PPU shards can write distinct groups.
        return 0
    partial=read_json(RESULTS/'old_test_partial.json')
    groups=partial['groups'];cohort=samples('test')
    require(partial['freeze_sha256']==sha256(freeze),'historical partial result belongs to another freeze')
    refs={}
    e14_metrics=read_json(E14/'results/old_test_metrics.json')
    for name in ('System C','E13 G4','E13 G5','E13 G6','G1','G2','G4','G5','G6'):
        if name in e14_metrics['systems']:
            methods={'E13 G4':'E13 G4: Global + Aorta + Peri-aorta + Feature Delta',
                     'E13 G5':'E13 G5: E13 G4 + Real CTA Teacher',
                     'E13 G6':'E13 G6: E13 G5 + Acquisition Consistency'}
            refs[name]={'status':'COMPLETE','method':methods.get(name,'frozen upstream descriptive reference'),
                        'ensemble':e14_metrics['systems'][name]}
    refs['E14 G1']=refs['G1'];refs['E14 G2']=refs['G2'];refs['E14 G4']=refs['G4'];refs['E14 G6']=refs['G6']
    # E15 G1 reuses the E14 G2 ROI-residual checkpoints. Keep its alias distinct
    # from the historical E14 G1 global-only reference in the published table.
    if 'E14 G2' in refs:
        refs['G1']=dict(refs['E14 G2'],method='E15 G1: E14 G2 ROI-residual members reused')
    all_groups={**refs,**groups}
    output_record={'status':'COMPLETE' if all(g in all_groups for g in ALL) else 'PARTIAL',
        'cohort':'old_Test200','purpose':'frozen post-selection historical description only',
        'freeze_sha256':sha256(freeze),'groups':all_groups,
        'generation':{'source':'validated frozen V5 protocol results reused','roi_mae_hu':107.742,
                      'roi_psnr_db':30.837,'roi_ssim':0.767310},
        'new_Test80_access':False}
    atomic_json(output,output_record)
    atomic_json(RESULTS/'old_test_subgroups.json',{
        'status':output_record['status'],'freeze_sha256':sha256(freeze),
        'groups':{name:subgroup_records(checked_rows(RUNS/name/'old_test_predictions.csv',cohort))
                  for name in groups if (RUNS/name/'old_test_predictions.csv').exists()},
        'confounding_note':'Hospital, equipment and case composition are confounded. Single-class subgroup AUROC is not interpretable.',
        'new_Test80_access':False})
    Path(RESULTS/'old_test_partial.json').unlink(missing_ok=True)
    append_summary('冻结后 old_Test200 历史描述性评价',
        '最终系统和回退策略冻结后执行一次old_Test200描述性评价。结果与设备/医院/层间距亚组见 `results/old_test_metrics.json` 和 `results/old_test_subgroups.json`，未用于反向选模。')
    state('HISTORICAL_EVALUATED',old_test_metrics_sha256=sha256(output))
    return 0 if output_record['status']=='COMPLETE' else 1


if __name__=='__main__':
    raise SystemExit(main())
