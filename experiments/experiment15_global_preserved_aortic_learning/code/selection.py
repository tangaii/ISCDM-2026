"""Apply the frozen E15 replacement gates and seal final deployment state."""
from __future__ import annotations

from pathlib import Path

from settings import (CONFIGS, E14, E11, FLEXICT_SHA, PROTOCOL, RESULTS, RUNS, SYSTEM_C,
                      append_summary, atomic_json, now, read_json, require, run_dir, sha256, state)

CANDIDATES=('G1','G2','G3','G4','G5','G6A')
ORDER={name:index for index,name in enumerate(CANDIDATES)}
TASK='NCCT_TO_V5_AORTA_CLASSIFICATION'


def complete_oof(record):
    return (record.get('status')=='COMPLETE' and record.get('n_unique')==158
            and record.get('ensemble',{}).get('n')==158 and len(record.get('folds',{}))==5
            and sum(int(v.get('held_n',0)) for v in record['folds'].values())==158)


def oof_gates(candidate,reference,margins):
    checks={}
    for key,delta in margins.items():
        if key in ('brier','logloss'):
            checks[key]=candidate[key] <= reference[key]+delta+1e-12
        else:
            checks[key]=candidate[key] >= reference[key]-delta-1e-12
    return checks


def val_gates(candidate,reference,margins):
    checks={}
    for key,delta in margins.items():
        checks[key]=candidate[key] >= reference[key]-delta-1e-12
    return checks


def improvement(candidate,reference,spec):
    gain=spec['oof_gain']
    return {
        'A_auroc':candidate['auroc'] >= reference['auroc']+gain['auroc']-1e-12,
        'B_balanced_accuracy':candidate['ba'] >= reference['ba']+gain['ba']-1e-12,
        'C_sensitivity_with_specificity_floor':candidate['sen'] >= reference['sen']+gain['sen_with_spe_floor']['sen']-1e-12
            and candidate['spe'] >= reference['spe']-gain['sen_with_spe_floor']['spe_drop_max']-1e-12,
        'D_probability_quality_without_diagnostic_regression':
            all(candidate[key] >= reference[key]-1e-12 for key in ('auroc','ba','sen','spe'))
            and candidate['brier'] <= reference['brier']-gain['probability']['brier']+1e-12
            and candidate['logloss'] <= reference['logloss']-gain['probability']['logloss']+1e-12,
    }


def system_c_refs(audit):
    data=audit['system_c']['data']
    return [{'seed':seed,'path':data[f'classifier_{index}']['path'],
             'sha256':data[f'classifier_{index}']['sha256']}
            for index,seed in enumerate((503,1208,2026))]


def member_refs(group,audit):
    result=[]
    for seed in ((503,1208,2026) if group=='G6B' else (503,1208)):
        if group=='G1':
            ref=audit['references'][f'full/G2/{seed}']
            result.append({'seed':seed,'path':ref['path'],'sha256':ref['sha256'],
                           'config_sha256':ref['config_sha256']})
        elif group=='E14 G4':
            ref=audit['references'][f'full/G4/{seed}']
            result.append({'seed':seed,'path':ref['path'],'sha256':ref['sha256'],
                           'config_sha256':ref['config_sha256']})
        elif group=='System C':
            result.extend(system_c_refs(audit))
            break
        else:
            out=run_dir(group,seed)
            config=read_json(out/'config.json')
            training=read_json(out/'training.json')
            require(training['status']=='COMPLETE' and training['step']==600
                    and training['weight_sha256']==sha256(out/'best.pt'),
                    f'{group}/{seed} is not a verified fixed-step member')
            record={'seed':seed,'path':str(out/'best.pt'),'sha256':sha256(out/'best.pt'),
                    'config_sha256':sha256(out/'config.json')}
            if group.startswith('G6'):
                record['frozen_base']=config['frozen_base']
            result.append(record)
    return result


def candidate_config(group,audit,global_fallback):
    # The compact E15 reuse audit points to E14 checkpoints. V5's immutable
    # recipe and weight manifest are recorded in the authoritative E14 audit.
    upstream=read_json(E14/'results/audit.json')['upstream']
    refs=member_refs(group,audit)
    return {
        'schema':'e15.gpal.production.v1','phase':'CANDIDATE_FROZEN','status':'FROZEN',
        'recommendation':group,'protocol_sha256':sha256(PROTOCOL),'backbone_sha256':FLEXICT_SHA,
        'generator':{'domain':'V5','protocol':upstream['generator_protocol'],'weights':upstream['weights'],
                     'entrypoint':str(E11/'code/generation_v5.py')},
        'generation_attempts':2,'classification_threshold':0.5,'members':refs,
        'fallback_strategy':'same_model_global' if global_fallback else 'System C',
        'fallback':{'System C':{'members':system_c_refs(audit),'configuration':audit['system_c']['configuration'],
                               'config_sha256':audit['system_c']['config_sha256']},
                    'same_model_global':{'criteria':'Val40 global-only path satisfies E15 G4 diagnostic tolerances and System C Brier/LogLoss tolerances'}},
        'probability':'arithmetic mean of member sigmoid probabilities in FP64',
        'fixed_threshold':0.5,'selection_scope':'Val40 and complete classifier-level OOF only',
        'new_Test80_access':False,
    }


def development_selection():
    protocol=read_json(PROTOCOL)
    val=read_json(RESULTS/'val_metrics.json')
    oof=read_json(RESULTS/'oof_metrics.json')
    require(val['cohort']=='Val40' and val['threshold']==0.5,'Val40 protocol differs')
    ref_oof=read_json(E14/'results/oof_metrics.json')['groups']['G4']['ensemble']
    ref_val=read_json(E14/'results/val_metrics.json')['metrics']['G4']['ensemble']
    system_c=read_json(E14/'results/val_metrics.json')['metrics']['System C']['ensemble']
    spec=protocol['selection']
    evaluations={}
    for group in CANDIDATES:
        vrec=val['groups'].get(group,{})
        orec=oof['groups'].get(group,{})
        if vrec.get('status')!='COMPLETE' or not complete_oof(orec):
            evaluations[group]={'status':'NOT_ELIGIBLE_INCOMPLETE','val_status':vrec.get('status'),
                                'oof_status':orec.get('status')}
            continue
        vm=vrec['ensemble'];om=orec['ensemble']
        oof_checks=oof_gates(om,ref_oof,spec['oof_max_drop'])
        val_checks=val_gates(vm,ref_val,spec['val_max_drop_vs_e14_g4'])
        probability_checks={key:vmargin(vm,system_c,key,margin)
                            for key,margin in spec['val_probability_max_drop_vs_system_c'].items()}
        gains=improvement(om,ref_oof,spec)
        global_fallback=False
        mechanisms_path=RESULTS/'mechanism_analysis.json'
        if mechanisms_path.is_file():
            global_metrics=read_json(mechanisms_path)['global_preservation']['val40'][group]['global_only']
            global_fallback=(all(val_gates(global_metrics,ref_val,spec['val_max_drop_vs_e14_g4']).values())
                and all(vmargin(global_metrics,system_c,key,margin)
                        for key,margin in spec['val_probability_max_drop_vs_system_c'].items()))
        numeric=all(oof_checks.values()) and all(val_checks.values()) and all(probability_checks.values()) and any(gains.values())
        evaluations[group]={'status':'NUMERICALLY_ELIGIBLE' if numeric else 'NO_GO_NUMERIC',
            'oof_checks_vs_e14_g4':oof_checks,'val_checks_vs_e14_g4':val_checks,
            'val_probability_checks_vs_system_c':probability_checks,'oof_gain_checks':gains,
            'oof_delta_vs_e14_g4':metric_delta(om,ref_oof),'val_delta_vs_e14_g4':metric_delta(vm,ref_val),
            'val_delta_vs_system_c':metric_delta(vm,system_c),'oof':om,'val':vm,
            'global_only_val':(read_json(mechanisms_path)['global_preservation']['val40'][group]['global_only']
                               if mechanisms_path.is_file() else None),
            'global_only_roi_fallback_qualified':global_fallback}
    eligible=[g for g in CANDIDATES if evaluations[g]['status']=='NUMERICALLY_ELIGIBLE']
    sizes={}
    for group in eligible:
        refs=member_refs(group,read_json(RESULTS/'audit.json'))
        sizes[group]=sum(Path(ref['path']).stat().st_size for ref in refs)
    eligible.sort(key=lambda group:(-evaluations[group]['oof']['ba'],-evaluations[group]['oof']['auroc'],
        -min(evaluations[group]['oof']['sen'],evaluations[group]['oof']['spe']),
        evaluations[group]['oof']['brier'],evaluations[group]['oof']['logloss'],
        -evaluations[group]['val']['ba'],-evaluations[group]['val']['auroc'],
        evaluations[group]['val']['brier'],len(member_refs(group,read_json(RESULTS/'audit.json'))),
        sizes[group],ORDER[group]))
    audit=read_json(RESULTS/'audit.json')
    acceptance_groups=[*eligible,'E14 G4']
    for group in acceptance_groups:
        fallback=(evaluations[group]['global_only_roi_fallback_qualified'] if group in evaluations else False)
        config=candidate_config(group,audit,fallback)
        atomic_json(CONFIGS/f'production_candidate_{group.replace(" ","")}.json',config)
    record={'status':'SEALED_BEFORE_DEPLOYMENT','at':now(),'protocol_sha256':sha256(PROTOCOL),
        'val_metrics_sha256':sha256(RESULTS/'val_metrics.json'),'oof_metrics_sha256':sha256(RESULTS/'oof_metrics.json'),
        'mechanism_analysis_sha256':sha256(RESULTS/'mechanism_analysis.json') if (RESULTS/'mechanism_analysis.json').exists() else None,
        'reference':'E14 G4 on OOF and Val40, System C Brier/LogLoss guard on Val40',
        'numeric_evaluations':evaluations,'ranked_numeric_candidates':eligible,
        'acceptance_candidates':acceptance_groups,'member_weight_bytes':sizes,
        'decision':'PENDING_PRODUCTION_ACCEPTANCE','old_Test200_used':False,'new_Test80_access':False}
    atomic_json(RESULTS/'selection_predeployment.json',record)
    append_summary('E15开发证据与生产候选冻结',
        f"按协议固定的OOF、Val40硬门槛及收益门槛，数值候选排序为 {', '.join(eligible) if eligible else '无'}。"
        '此时尚未作替换决定，生产入口身份验收和最终冻结仍待完成。old_Test200 未参与。')
    state('PREDEPLOYMENT_FROZEN',ranked_numeric_candidates=eligible,
          selection_predeployment_sha256=sha256(RESULTS/'selection_predeployment.json'))
    return record


def vmargin(candidate,reference,key,margin):
    return candidate[key] <= reference[key]+margin+1e-12


def metric_delta(candidate,reference):
    return {key:candidate[key]-reference[key] for key in
            ('auroc','acc','sen','spe','ba','brier','logloss','ece')}


def freeze_final():
    require(not (CONFIGS/'historical_evaluation_freeze.json').exists(),'historical freeze already exists')
    numeric=read_json(RESULTS/'selection_predeployment.json')
    acceptance=read_json(RESULTS/'inference_acceptance.json')
    require(numeric['status']=='SEALED_BEFORE_DEPLOYMENT'
            and acceptance['candidate_config_hashes'],'predeployment or acceptance receipts are incomplete')
    ranked=numeric['ranked_numeric_candidates']
    accepted={name for name,record in acceptance['candidates'].items()
              if record.get('status')=='PASS'
              and record.get('fresh_end_to_end',{}).get('status')=='PASS'}
    winner=next((name for name in ranked if name in accepted),None)
    decision='GO_REPLACEMENT' if winner else 'NO_GO_REPLACEMENT'
    final_name=winner or 'E14 G4'
    candidate_file=CONFIGS/f'production_candidate_{final_name.replace(" ","")}.json'
    require(candidate_file.is_file() and final_name in accepted,
            'selected final system did not pass production acceptance')
    final=read_json(candidate_file)
    final.update(phase='FROZEN',frozen_at=now(),selection=decision,
                 recommendation=final_name,acceptance_sha256=sha256(RESULTS/'inference_acceptance.json'))
    atomic_json(CONFIGS/'final_system.json',final)
    result={'status':'FROZEN','at':final['frozen_at'],'decision':decision,
        'recommended_submission':final_name,'retained_e14_g4':str(E14/'configs/final_system.json'),
        'preserved_system_c':str(SYSTEM_C),
        'preserved_e13_g4':'/model/ISCDM-2026/experiments/experiment13_aorta_aware_patch_evidence/configs/final_system.json',
        'numeric_selection_sha256':sha256(RESULTS/'selection_predeployment.json'),
        'ranked_numeric_candidates':ranked,'production_accepted_candidates':sorted(accepted),
        'acceptance_sha256':sha256(RESULTS/'inference_acceptance.json'),
        'final_system_sha256':sha256(CONFIGS/'final_system.json'),'old_Test200_used':False,
        'new_Test80_access':False}
    atomic_json(RESULTS/'final_selection.json',result)
    sealed_paths=[PROTOCOL,CONFIGS/'folds.json',CONFIGS/'oof_plan.json',CONFIGS/'final_system.json',
        RESULTS/'audit.json',RESULTS/'model_preflight.json',RESULTS/'val_metrics.json',RESULTS/'oof_metrics.json',
        RESULTS/'mechanism_analysis.json',RESULTS/'paired_statistics.json',RESULTS/'selection_predeployment.json',
        RESULTS/'inference_acceptance.json',RESULTS/'final_selection.json',RESULTS/'resource_audit.json']
    sealed={str(path):sha256(path) for path in sealed_paths if path.is_file()}
    freeze={'status':'FROZEN','frozen_at':now(),'purpose':'old_Test200 descriptive only',
            'sealed_files':sealed,'decision':decision,'recommendation':final_name,
            'threshold':0.5,'probability':'FP64 arithmetic mean of member probabilities',
            'old_Test200_may_not_change_selection':True,'new_Test80_access':False}
    atomic_json(CONFIGS/'historical_evaluation_freeze.json',freeze)
    append_summary('最终系统及历史评价权限冻结',
        f"决定 `{decision}`，冻结系统为 {final_name}。替换判定仅使用预设OOF/Val40规则及生产工程验收，"
        '随后才授权old_Test200一次性描述性评价。')
    state('DEPLOYMENT_FROZEN',decision=decision,final_system_sha256=sha256(CONFIGS/'final_system.json'),
          historical_freeze_sha256=sha256(CONFIGS/'historical_evaluation_freeze.json'))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','freeze'))
    args=parser.parse_args()
    if args.mode=='prepare':
        development_selection()
    else:
        freeze_final()
