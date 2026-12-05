"""Fixed-branch, stress, paired and subgroup analyses for the sealed study."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import roc_curve
import torch
from torch.nn import functional as F

from audit import DEV, distributions, historical_permission
from calibration import apply
from data import case_input, samples
from evaluate import member_ref, references
from metrics import arrays, checked_rows, combine, measure, measure_rows
from model import RDeltaFusion, weighted_pool
from prediction import amp, checkpoint, predict, publish, torch_runtime
from settings import (CONFIGS, GROUPS, PROTOCOL, RESULTS, RUNS, SEEDS, append_summary, atomic_json,
                      now, read_json, require, run_dir, sha256, state)
from teacher import FLIPS, read_targets

STRESSORS = ('thickness','blur','noise_gain')
FACTORIAL = ('G3','G4','G5','G6')
DIAGNOSTIC = ('auroc','acc','sen','spe','ba','f1','brier','logloss','ece')
PAIRED = ('auroc', 'ba', 'acc', 'sen', 'spe', 'brier', 'logloss')
DEVELOPMENT_PAIRS = RESULTS/'development_paired_statistics.json'


def pairs(x,y):
    x,y = np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if np.std(x) == 0 or np.std(y) == 0:
        return {'pearson':None,'spearman':None}
    return {'pearson':float(pearsonr(x,y).statistic),'spearman':float(spearmanr(x,y).statistic)}


def differences(a,b):
    return {metric: (a[metric]-b[metric] if a[metric] is not None and b[metric] is not None else None)
            for metric in DIAGNOSTIC}


@torch.inference_mode()
def teacher_similarity(model, fit, target, device):
    model.eval()
    e = []
    where = FLIPS.index(())
    for i,sample in enumerate(fit):
        images,w = case_input(sample,device)
        with amp(device):
            image = images[1][None]
            features = model.backbone(image,is_training=True)['x_norm_patchtokens']
        pooled,_,_,_ = weighted_pool(w[None],features,features,False,False)
        e.append(float(F.cosine_similarity(pooled.cpu(),target[i,where][None],dim=1).item()))
    return np.asarray(e)


def mechanisms_on_device(seed, device):
    val, fit = samples('val'), samples('train')
    target, signature = read_targets(seed, fit, None)
    initial = RDeltaFusion(('aorta',), pretrained=True).to(device).eval()
    start = teacher_similarity(initial,fit,target,device)
    del initial
    outcomes = {}
    for group in FACTORIAL:
        base = run_dir(group,seed)
        net,_ = checkpoint(base/'best.pt',device,member_ref(group,seed))
        similarity = teacher_similarity(net,fit,target,device)
        outcomes[group] = {'final':distributions(similarity), 'final_minus_initial':distributions(similarity-start)}
        for stress in STRESSORS:
            rows = predict(net,val,device,stress=stress)
            publish(base, f'val_stress_{stress}',rows, physical_perturbation=stress)
        del net
        torch.cuda.empty_cache()
        print('mechanisms',group,seed,flush=True)
    atomic_json(RESULTS/f'teacher_mechanism_seed{seed}.json',
                {'scope':'Train158 student clean sCTA vs E13 matched-seed clean real CTA ROI',
                 'target_sha256':signature['sha256'],'n':len(fit),'initial_official_scta':distributions(start),
                 'groups':outcomes,'boundary':'Training-set feature alignment. No Val40 true CTA used.'})


def mechanisms_summary():
    val = samples('val')
    loaded = read_json(RESULTS/'val_metrics.json')['metrics']
    control = loaded['G1']['ensemble']
    result = {}
    perturb = {}
    for group in GROUPS:
        base = RUNS/group
        seed_rows = [checked_rows(base/f'seed{s}'/'val_recheck_predictions.csv', val) for s in SEEDS]
        full = combine(val, seed_rows, SEEDS)
        global_only = combine(val, seed_rows, SEEDS, 'base_')
        no_hu = combine(val,seed_rows,SEEDS,'no_hu_')
        yf,pf,_ = arrays(full)
        _,pb,_ = arrays(global_only)
        acc_full, acc_base = (pf>=.5)==yf, (pb>=.5)==yf
        signed = np.asarray([[float(r['local_logit']) for r in member] for member in seed_rows])
        full_stats = measure_rows(full)
        global_stats = measure_rows(global_only)
        outcome = {'full':full_stats,'global_only':global_stats,'full_minus_global':differences(full_stats,global_stats),
                   'trained_global_minus_G1':differences(global_stats,control),
                   'no_hu':measure_rows(no_hu),'full_minus_no_hu':differences(full_stats,measure_rows(no_hu)),
                   'full_correct_base_wrong':int((acc_full & ~acc_base).sum()),
                   'full_wrong_base_correct':int((~acc_full & acc_base).sum()),
                   'absolute_error_reduced_n':int((abs(pf-yf)<abs(pb-yf)).sum()),
                   'absolute_error_increased_n':int((abs(pf-yf)>abs(pb-yf)).sum()),
                   'residual_distributions_per_seed':{str(seed):{'all':distributions(r), 'abs_all':distributions(abs(r)),
                                                   'positive':distributions(r[yf==1]),'negative':distributions(r[yf==0])}
                                                     for seed,r in zip(SEEDS,signed)}}
        if group in ('G3','G4','G5','G6'):
            blocked = combine(val,seed_rows,SEEDS,'no_absolute_')
            blocked_stats = measure_rows(blocked)
            _,pn,_ = arrays(blocked)
            gaps = [float(r['absolute_gap']) for member in seed_rows for r in member]
            outcome['absolute_delta_mask'] = {
                'masked':blocked_stats,'full_minus_masked':differences(full_stats,blocked_stats),
                'mean_abs_probability_change':float(np.abs(pf-pn).mean()),'changed_labels':int(((pf>=.5)!=(pn>=.5)).sum()),
                'pool_abs_minus_abs_pool_case_mean':distributions(gaps)}
        result[group] = outcome
        if group in FACTORIAL:
            perturb[group] = {}
            for key in STRESSORS:
                stress_rows = [checked_rows(base/f'seed{s}'/f'val_stress_{key}_predictions.csv',val) for s in SEEDS]
                alternate = combine(val,stress_rows,SEEDS)
                _, ps,_ = arrays(alternate)
                statistics = measure_rows(alternate)
                perturb[group][key] = {'clean':full_stats, 'perturbed':statistics,
                                       'perturbed_minus_clean':differences(statistics,full_stats),
                                       'probability_absolute_change':distributions(abs(pf-ps)),
                                       'changed_labels':int(((pf>=.5)!=(ps>=.5)).sum())}
    comparisons = [ ('local_residual','G2','G1'), ('absolute_delta','G3','G2'), ('teacher','G4','G3'),
                    ('robust_without_teacher','G5','G3'), ('robust_with_teacher','G6','G4'),
                    ('teacher_with_robust','G6','G5'), ('joint','G6','G3') ]
    effects = {name:{'contrast':f'{a} - {b}',
                     'clean_val':differences(result[a]['full'],result[b]['full']),
                     'stress_val':{key:differences(perturb[a][key]['perturbed'],perturb[b][key]['perturbed'])
                                   for key in STRESSORS} if a in perturb and b in perturb else None}
               for name,a,b in comparisons}
    interaction = {'clean_val':{m:result['G6']['full'][m]-result['G4']['full'][m]-
                                  result['G5']['full'][m]+result['G3']['full'][m] for m in DIAGNOSTIC},
                   'stress_val':{s:{m:perturb['G6'][s]['perturbed'][m]-perturb['G4'][s]['perturbed'][m]-
                                      perturb['G5'][s]['perturbed'][m]+perturb['G3'][s]['perturbed'][m]
                                    for m in DIAGNOSTIC} for s in STRESSORS}}
    output = {'status':'COMPLETE','n':len(val),'groups':result,'factorial_effects':effects,'factorial_interaction':interaction,
              'fixed_perturbations':perturb,
              'teacher_features':{str(s):read_json(RESULTS/f'teacher_mechanism_seed{s}.json') for s in SEEDS},
              'limits':['Fixed-checkpoint masking measures dependence. Independently fit groups address training effects.',
                        'Abs-patch versus linear AAER differences have no matched separately trained linear residual arm.',
                        'Dual-view BCE plus consistency are jointly contrasted against single-view supervision.',
                        'Teacher consistency may provide acquisition denoising as well as privileged feature alignment.']}
    atomic_json(RESULTS/'val_mechanisms.json',output)
    append_summary('主动脉残差、绝对差异、Teacher 与双视图机制分析',
                   '完成 Val40 固定权重屏蔽与 G3–G6 的 2×2 对照。各扰动均按病例复算 AUROC、ACC、SEN、SPE 与概率偏移。'
                   '训练队列的 Teacher 特征余弦以官方初始化与四组最终权重作比较。详见 results/val_mechanisms.json。')


def patient_draws(n, rng, draws):
    idx = rng.integers(0,n,size=(draws,n))
    weight = np.zeros((draws,n),dtype=np.float64)
    np.add.at(weight,(np.arange(draws)[:,None],idx),1)
    return weight


def hospital_draws(hospitals,rng,draws):
    distinct, labels = np.unique(hospitals,return_inverse=True)
    return (patient_draws(len(distinct),rng,draws)[:,labels] if len(distinct)>1 else None), len(distinct)


def boot_metrics(w,y,p,z):
    yp = y==1
    by_pos, by_neg = w[:,yp],w[:,~yp]
    pos, neg = by_pos.sum(axis=1), by_neg.sum(axis=1)
    selected = (pos>0) & (neg>0)
    clipped = np.clip(p,np.finfo('float64').eps,1-np.finfo('float64').eps)
    probability_loss = -np.where(y,np.log(clipped),np.log1p(-clipped))
    compare = (z[yp,None]>z[None,~yp]).astype(np.float64)
    compare += .5*(z[yp,None]==z[None,~yp])
    decision = p>=.5
    out = {'acc':w@((decision==y).astype(float))/(pos+neg),
           'brier':w@((p-y)**2)/(pos+neg),
           'logloss':w@probability_loss/(pos+neg)}
    out['auroc'] = np.full(len(pos),np.nan)
    out['sen'] = np.full(len(pos),np.nan)
    out['spe'] = np.full(len(pos),np.nan)
    out['auroc'][selected] = ((by_pos[selected]@compare)*by_neg[selected]).sum(1)/(pos[selected]*neg[selected])
    out['sen'][pos>0] = by_pos[pos>0]@decision[yp].astype(float)/pos[pos>0]
    out['spe'][neg>0] = by_neg[neg>0]@(~decision[~yp]).astype(float)/neg[neg>0]
    out['ba'] = 0.5 * (out['sen'] + out['spe'])
    return out


def paired(systems, comparisons, metadata, spec):
    n = len(metadata)
    labels = np.asarray([r['row']['label'] for r in metadata],dtype=int)
    hospitals = [r['row']['hospital'] for r in metadata]
    reps = spec['bootstrap_draws']
    rng = np.random.default_rng(spec['bootstrap_seed'])
    patient = patient_draws(n,rng,reps)
    hospital, centers = hospital_draws(hospitals,rng,reps)
    estimates = {}
    for name, predictions in systems.items():
        y,p,z = arrays(predictions)
        require(len(y)==n and np.array_equal(y,labels)
                and [r.get('case_id',r.get('id')) for r in predictions] == [r['case_id'] for r in metadata],
                'paired patient order or label differs')
        basis = p if z is None else z
        estimates[name] = {'correct':(p>=.5)==y,'p':p,'point':measure(y,p,z),
                           'patient':boot_metrics(patient,y,p,basis),
                           'hospital':None if hospital is None else boot_metrics(hospital,y,p,basis)}
    output = {}
    for a,b in comparisons:
        left,right = estimates[a],estimates[b]
        los, ros = left['correct'],right['correct']
        l_unique, r_unique = int((los & ~ros).sum()),int((ros & ~los).sum())
        case = {scope:{metric:None for metric in PAIRED} for scope in ('patient','hospital')}
        for scope in ('patient','hospital'):
            if left[scope] is None:
                continue
            for metric in PAIRED:
                delta = left[scope][metric]-right[scope][metric]
                good = delta[np.isfinite(delta)]
                case[scope][metric] = {'ci95_percentile':np.quantile(good,[.025,.975]).tolist() if len(good) else None,
                                       'valid_replicates':len(good)}
        output[f'{a} vs {b}'] = {
            'delta':{metric:left['point'][metric]-right['point'][metric] for metric in PAIRED},
            'bootstrap':case,'left_only_correct':l_unique,'right_only_correct':r_unique,
            'both_incorrect':int((~los & ~ros).sum()),'both_correct':int((los & ros).sum()),
            'probability_correlation':pairs(left['p'],right['p']),
            'mcnemar_exact_p':float(binomtest(l_unique,l_unique+r_unique,.5).pvalue) if l_unique+r_unique else 1.}
    return {'n':n,'draws':reps,'seed':spec['bootstrap_seed'],'hospital_clusters':centers,
            'hospital_ci_status':'ESTIMATED_DESCRIPTIVE' if centers>1 else 'INDETERMINATE_SINGLE_CENTER',
            'comparisons':output}


def subgroup(systems,metadata):
    def spacing(s):
        return '<=1 mm' if s<=1 else '(1,2] mm' if s<=2 else '>2 mm'
    by = defaultdict(list)
    for i,item in enumerate(metadata):
        line = item['row']
        by['hospital',line['hospital']].append(i)
        by['equipment',line['equipment']].append(i)
        by['spacing',spacing(line['spacing_z'])].append(i)
    report = {}
    for (kind,level),ix in sorted(by.items()):
        info = [metadata[i]['row']['label'] for i in ix]
        report.setdefault(kind,{})[level] = {'n':len(ix),'positive':sum(info),'negative':len(ix)-sum(info),
                                             'metrics':{name:measure_rows([rows[i] for i in ix])
                                                        for name,rows in systems.items()}}
    return report


def probability_profile(records):
    y,p,z = arrays(records)
    approx = z is None
    if approx:
        x = np.clip(p,np.finfo('float64').eps,1-np.finfo('float64').eps)
        z = np.log(x)-np.log1p(-x)
    assigned = p>=.5
    failures = assigned!=y
    confidence = np.where(assigned,p,1-p)
    high = confidence>=.9
    fpr,tpr,_ = roc_curve(y,z,drop_intermediate=False)
    x = np.unique(fpr)
    y_roc = np.array([max(tpr[fpr==a]) for a in x])
    t = np.unique(tpr)
    false_min = np.array([min(fpr[tpr==a]) for a in t])
    seed_cols = sorted(key for key in records[0] if key.startswith('seed') and key.endswith('_probability'))
    seed_pair = {}
    for i,a in enumerate(seed_cols):
        for b in seed_cols[i+1:]:
            seed_pair[f'{a}/{b}'] = pairs([float(r[a]) for r in records], [float(r[b]) for r in records])
    error_n = int(failures.sum())
    return {'logit_basis':'approximate clipped probability logit' if approx else 'stable FP64 ensemble log-odds from original member logits',
            'positive':distributions(z[y==1]),'negative':distributions(z[y==0]),
            'confidence_threshold':.9,'high_confidence_error_n':int((failures & high).sum()),
            'high_confidence_all_fraction':float((failures & high).mean()),
            'high_confidence_fraction_of_errors':float((failures & high).sum()/error_n) if error_n else None,
            'mean_confidence_when_wrong':float(confidence[failures].mean()) if error_n else None,
            'sen_at_spe85_interpolated':float(np.interp(.15,x,y_roc)),
            'spe_at_sen89_interpolated':float(1-np.interp(.89,t,false_min)),
            'seed_probability_correlation':seed_pair}


def development_pairs():
    spec = read_json(PROTOCOL)['metrics']
    val_data = samples('val')
    values = {name:item['predictions'] for name,item in references('val',val_data).items()}
    values.update({g:checked_rows(RUNS/g/'val_predictions.csv',val_data) for g in GROUPS})
    calibration = RESULTS/'calibration.json'
    cal = read_json(calibration)['group_results']
    values.update({g+' Platt':checked_rows(RUNS/g/'val_calibrated_predictions.csv',val_data)
                   for g,it in cal.items() if it.get('parameters',{}).get('status')=='FIT'})
    references_val = ('System C','E13 G4','G1')
    val_pairs = [(g,ref) for g in values if g not in ('System C','E13 G4','E13 G5','E13 G6')
                 for ref in references_val if g != ref]
    atomic_json(RESULTS/'val_subgroups.json',subgroup(values,val_data))
    train = samples('train')
    oof_path = RESULTS/'oof_metrics.json'
    oof = read_json(oof_path)['groups']
    held = {g:checked_rows(RUNS/'OOF'/g/'oof_predictions.csv',train)
            for g,r in oof.items() if r['status']=='COMPLETE'}
    require('G1' in held, 'paired OOF control missing')
    atomic_json(DEVELOPMENT_PAIRS, {
        'status':'COMPLETE', 'at':now(), 'sources':{str(path):sha256(path) for path in
                                                    (RESULTS/'val_metrics.json', oof_path, calibration)},
        'val40':paired(values,val_pairs,val_data,spec),
        'oof158':paired(held,[(g,'G1') for g in held if g!='G1'],train,spec),
        'note':'Paired descriptive percentile intervals. Margins are engineering criteria.'})
    print('development paired intervals', list(held), flush=True)


def historical():
    freeze = historical_permission()
    cohort = samples('test')
    cal = read_json(RESULTS/'calibration.json')['group_results']
    references_test = references('test',cohort)
    reference_audit = read_json(RESULTS/'reference_checkpoints.json')
    for name in ('E13 G4','E13 G5','E13 G6'):
        group = name.split()[1]
        for seed in SEEDS:
            ref = reference_audit['e13'][group][str(seed)]
            require(sha256(ref['config_path'])==ref['config_sha256'] and sha256(ref['path'])==ref['sha256'],
                    'historical reference classifier changed since its audit')
    models = {name:item['predictions'] for name,item in references_test.items()}
    reference_meta = {name:{k:v for k,v in item.items() if k!='predictions'} for name,item in references_test.items()}
    contributions = {}
    for group in GROUPS:
        val = []
        for seed in SEEDS:
            base = run_dir(group,seed)
            dest=base/'old_test_predictions.csv'
            info=read_json(base/'old_test_metrics.json')
            require(info['cohort_freeze_sha256']==sha256(CONFIGS/'historical_evaluation_freeze.json')
                    and info['weight_sha256']==freeze['members'][group][str(seed)]['sha256']
                    and info['predictions_sha256']==sha256(dest), 'historical result not linked to sealed member')
            val.append(checked_rows(dest,cohort))
        models[group]=combine(cohort,val,SEEDS)
        publish(RUNS/group,'old_test',models[group],evaluation='frozen historical descriptive')
        contributions[group]={'seed_metrics':{str(s):measure_rows(r) for s,r in zip(SEEDS,val)}}
        if group in cal and cal[group].get('parameters',{}).get('status')=='FIT':
            calibrated=apply(models[group],cal[group]['parameters'])
            models[group+' Platt']=calibrated
            publish(RUNS/group,'old_test_calibrated',calibrated,calibration_enabled_on_val=cal[group]['enabled'])
    stats = {k:measure_rows(v) for k,v in models.items()}
    report = {'status':'COMPLETE','cohort':'old_Test200','purpose':freeze['purpose'], 'frozen_at':freeze['frozen_at'],
              'freeze_sha256':sha256(CONFIGS/'historical_evaluation_freeze.json'),
              'reference_checkpoints_sha256':sha256(RESULTS/'reference_checkpoints.json'),
              'systems':stats, 'references':reference_meta,'per_seed':contributions,
              'calibration_is_deployed':{g:r['enabled'] for g,r in cal.items()},
              'probability_profiles':{name:probability_profile(r) for name,r in models.items()},
              'generation':{'source':'validated frozen V5 protocol results reused','roi_mae_hu':107.742,
                            'roi_psnr_db':30.837,'roi_ssim':.767310}}
    atomic_json(RESULTS/'old_test_metrics.json',report)
    spec=read_json(PROTOCOL)['metrics']
    test_pairs=[(g,ref) for g in [*GROUPS,*[k for k in models if k.endswith('Platt')]]
                for ref in ('System C','E13 G4','G1') if g!=ref]
    test_pairs += [(k,'System C') for k in ('E13 G4','E13 G5','E13 G6')]
    test_result=paired(models,test_pairs,cohort,spec)
    atomic_json(RESULTS/'old_test_subgroups.json',subgroup(models,cohort))
    dev = read_json(DEVELOPMENT_PAIRS)
    require(dev['status']=='COMPLETE' and sha256(DEVELOPMENT_PAIRS)==freeze['sealed_files'][str(DEVELOPMENT_PAIRS)],
            'development comparisons have changed after the freeze')
    atomic_json(RESULTS/'paired_statistics.json',{'status':'COMPLETE','val40':dev['val40'],'oof158':dev['oof158'],
                                                'development_sha256':sha256(DEVELOPMENT_PAIRS),
                                                'old_test200':test_result,
                                                'note':'Paired descriptive percentile intervals. Reused developmental cohorts, not independent test.'})
    append_summary('冻结后 old_Test200 历史描述性比较',
                   '在部署配置和选优记录封存后，复用 old_Test200 缓存完成一次六组全量双 seed 历史评价。'
                   '另报告预先拟合的 OOF Platt 对应值、概率饱和、设备/医院/层间距分层和 2,000 次配对重采样。'
                   'Val40 与 OOF 均只有一个医院，医院聚类区间不可估计。')
    state('HISTORICAL_COMPLETE',old_test_metrics_sha256=sha256(RESULTS/'old_test_metrics.json'))
    print('historical',len(cohort),{k:round(m['auroc'],5) for k,m in stats.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('mechanisms','mechanism-index','development-pairs','historical-index'))
    cli.add_argument('--seed',type=int,choices=SEEDS)
    args=cli.parse_args()
    if args.mode=='mechanisms':
        require(args.seed is not None and torch.cuda.device_count()==1,'mechanism worker requires one assigned accelerator and seed')
        torch_runtime()
        mechanisms_on_device(args.seed,torch.device('cuda:0'))
    elif args.mode=='mechanism-index':
        mechanisms_summary()
    elif args.mode=='development-pairs':
        development_pairs()
    else:
        historical()
