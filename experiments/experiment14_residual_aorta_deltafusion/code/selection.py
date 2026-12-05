"""Apply the prespecified replacement criteria before authorizing historical evaluation."""
from __future__ import annotations

import argparse

from audit import DEV, FIXTURES, FOLDS
from data import samples
from inference import DEPLOYMENT_UPSTREAM
from metrics import checked_rows, combine, measure_rows
from settings import (ARCHITECTURE, CONFIGS, E13_G4, FLEXICT_SHA, PREPROCESS,
                      PROTOCOL, RESULTS, ROOT, RUNS, SEEDS, SYSTEM_C, append_summary, atomic_json,
                      now, read_json, real_file, require, sha256, state)

NUMERICAL = RESULTS/'selection_predeployment.json'
TRIAL = CONFIGS/'acceptance_system.json'
FINAL = CONFIGS/'final_system.json'
DECISION = RESULTS/'final_selection.json'
ACCEPTANCE = RESULTS/'inference_acceptance.json'
DEV_PAIRS = RESULTS/'development_paired_statistics.json'


def meets(metrics, baseline, margins):
    return {name: (metrics[name] <= baseline[name] + d + 1e-12 if name in ('brier','logloss')
                   else metrics[name] >= baseline[name] - d - 1e-12) for name,d in margins.items()}


def delta_metrics(candidate, ref):
    return {k: candidate[k] - ref[k] for k in ('auroc','ba','acc','sen','spe','f1','brier','logloss','ece')}


def raw_global(group):
    cohort = samples('val')
    rows = [checked_rows(RUNS/group/f'seed{seed}'/'val_recheck_predictions.csv', cohort) for seed in SEEDS]
    return measure_rows(combine(cohort, rows, SEEDS, 'base_'))


def member_config(group, members, calibration):
    return {'group': group, 'members': [members[group][str(seed)] for seed in SEEDS],
            'combine': 'equal_seed_probabilities', 'threshold': .5, 'calibration': calibration}


def create():
    protocol = read_json(PROTOCOL)
    spec = protocol['selection']
    updates = read_json(RESULTS/'val_metrics.json')
    oof = read_json(RESULTS/'oof_metrics.json')
    cal = read_json(RESULTS/'calibration.json')
    paired = read_json(DEV_PAIRS)
    require(oof['candidate_freeze_sha256'] == sha256(CONFIGS/'candidate_freeze.json')
            and cal['oof_metrics_sha256'] == sha256(RESULTS/'oof_metrics.json')
            and paired['status'] == 'COMPLETE'
            and all(sha256(path) == h for path,h in paired['sources'].items()), 'invalid development source chain')
    baseline = updates['metrics']['System C']['ensemble']
    e13 = updates['metrics']['E13 G4']['ensemble']
    control = oof['groups']['G1'].get('ensemble')
    evaluations = {}
    for group, item in oof['groups'].items():
        if item['status'] != 'COMPLETE' or control is None:
            evaluations[group] = {'status': 'NOT_ELIGIBLE_OOF_INCOMPLETE'}
            continue
        raw = updates['metrics'][group]['ensemble']
        cal_result = cal['group_results'][group]
        selected_val = cal_result['val']['calibrated'] if cal_result['enabled'] else raw
        margins = meets(selected_val, baseline, spec['val_max_drop'])
        oof_record = item['ensemble']
        oof_margins = meets(oof_record, control, spec['oof_max_drop'])
        d_oof = delta_metrics(oof_record, control)
        d_val = delta_metrics(selected_val, baseline)
        val_equal_or_better = all(d_val[m] >= -1e-12 for m in ('auroc','ba','acc','sen','spe','f1')) and (
            d_val['brier'] <= 1e-12 and d_val['logloss'] <= 1e-12)
        oof_improves = group != 'G1' and (
            d_oof['auroc']+1e-12 >= spec['promotion']['oof_auroc_gain']
            or d_oof['ba']+1e-12 >= spec['promotion']['oof_ba_gain'])
        val_improves = val_equal_or_better and (d_val['brier'] <= -.001+1e-12 or d_val['logloss'] <= -.005+1e-12)
        eligible = all(margins.values()) and all(oof_margins.values()) and (oof_improves or val_improves)
        evaluations[group] = {'status': 'ELIGIBLE_FOR_DEPLOYMENT_PROBE' if eligible else 'NO_GO_NUMERIC',
                              'oof_margins': oof_margins, 'val_margins': margins,
                              'promotion_oof': oof_improves, 'promotion_val': val_improves,
                              'oof_delta_vs_g1': d_oof, 'val_delta_vs_c': d_val,
                              'oof_paired_vs_g1': paired['oof158']['comparisons'].get(f'{group} vs G1'),
                              'val_delta_vs_e13_g4': delta_metrics(selected_val, e13),
                              'oof': oof_record, 'val': selected_val,
                              'mode': 'platt' if cal_result['enabled'] else 'raw',
                              'calibration': cal_result['parameters'] if cal_result['enabled'] else {'kind':'raw'},
                              'global_only_val': raw_global(group) if group != 'G1' else raw}
    eligible = [g for g in evaluations if evaluations[g]['status'] == 'ELIGIBLE_FOR_DEPLOYMENT_PROBE']
    def order(g):
        item = evaluations[g]
        o, v = item['oof'], item['val']
        return (-o['auroc'], -o['ba'], -v['auroc'], -v['ba'], -v['acc'],
                -min(v['sen'],v['spe']), v['brier'], v['logloss'], g != 'G1', g)
    eligible.sort(key=order)
    simplification = []
    if 'G1' in eligible:
        control_val = evaluations['G1']['val']
        for label in eligible[:eligible.index('G1')]:
            item = evaluations[label]
            d = item['oof_delta_vs_g1']
            v = delta_metrics(item['val'], control_val)
            if (abs(d['auroc']) < .005 and abs(d['ba']) < .025
                    and max(v['auroc']/.005, v['ba']/.025, v['acc']/.025, -v['brier']/.001,
                            -v['logloss']/.005) < 1.):
                simplification.append(label)
        for label in simplification:
            eligible.remove(label)
            eligible.insert(eligible.index('G1')+1, label)
    # Even a NO_GO outcome gets an original-NCCT probe of a formal local model.
    frozen_candidates = read_json(CONFIGS/'candidate_freeze.json')['candidates']
    probe = list(eligible)
    local_probe = next((g for g in frozen_candidates if g != 'G1'), None)
    for g in (local_probe, 'G1'):
        if g and g not in probe:
            probe.append(g)
    require(probe, 'no formal systems are available for cold verification')
    summary = {'status': 'SEALED_BEFORE_DEPLOYMENT', 'at': now(), 'numeric': evaluations, 'ranked_eligible': eligible,
               'simpler_g1_priority_over': simplification, 'probe_groups': probe,
               'reference': 'System C', 'val_metrics_sha256': sha256(RESULTS/'val_metrics.json'),
               'oof_metrics_sha256': sha256(RESULTS/'oof_metrics.json'),
               'development_pairs_sha256': sha256(DEV_PAIRS),
               'calibration_sha256': sha256(RESULTS/'calibration.json'), 'protocol_sha256': sha256(PROTOCOL)}
    atomic_json(NUMERICAL, summary)
    audit = read_json(DEV)
    upstream = audit['upstream']
    deployment_code = {str(ROOT/'code'/name):sha256(ROOT/'code'/name) for name in
                       ('inference.py','settings.py','audit.py','data.py','model.py','metrics.py',
                        'prediction.py','calibration.py')}
    g1 = evaluations['G1']
    g1_ok = 'val' in g1 and all(g1['val_margins'].values())
    systems = {g: member_config(g, updates['members'], evaluations[g].get('calibration', {'kind':'raw'}))
               for g in probe}
    for group, item in systems.items():
        base = evaluations[group].get('global_only_val')
        if group == 'G1':
            fallback = None
        elif base and all(meets(base, baseline, spec['val_max_drop']).values()):
            fallback = 'same_model_raw_base'
        elif g1_ok:
            fallback = 'G1_if_independently_accepted_else_System_C'
        else:
            fallback = 'System C'
        item['fallback'] = fallback
    cfg = {'schema': 'e14.ncct-only.v1', 'phase': 'ACCEPTANCE', 'architecture': ARCHITECTURE,
           'threshold': .5, 'preprocess': PREPROCESS, 'backbone_sha256': FLEXICT_SHA,
           'protocol_sha256': sha256(PROTOCOL), 'data_audit_sha256': sha256(DEV),
           'selection_sha256': sha256(NUMERICAL), 'cold_fixtures': audit['cold_fixtures'],
           'authorization': {'split': 'val', 'source': audit['e13_audit'], 'case_records_sha256': audit['splits']['val']['case_records_sha256']},
           'v5': {'weights': upstream['weights'], 'protocol': upstream['generator_protocol'],
                  'attempts': protocol['deployment']['generation_attempts']},
           'system_c': upstream['system_c'], 'e13_frozen': upstream['frozen_e13_g4'],
           'upstream_code_sha256': upstream['code_sha256'], 'e14_code_sha256': deployment_code,
           'deployment_dependency_sha256': {str(p):sha256(real_file(p,p)) for p in DEPLOYMENT_UPSTREAM},
           'entrypoint': str(ROOT/'code/inference.py'), 'systems': systems, 'primary': probe[0],
           'probe_groups': probe}
    atomic_json(TRIAL, cfg)
    print('numeric candidates:', eligible, 'cold-probed E14 groups:', probe, flush=True)
    append_summary('部署验收前开发结果冻结',
                   f'按固定规则通过数值和收益门槛的组为 {", ".join(eligible) if eligible else "无"}。'
                   'NCCT 冷启动只使用预先固定的一阳一阴病例。')
    state('PREDEPLOYMENT_FROZEN', deployment_probe_config_sha256=sha256(TRIAL))


def finish():
    require(not (CONFIGS/'historical_evaluation_freeze.json').exists(), 'historical evaluation already authorized')
    final_probe = read_json(ACCEPTANCE)
    trials = read_json(TRIAL)
    ranked = read_json(NUMERICAL)
    val = read_json(RESULTS/'val_metrics.json')
    require(final_probe['acceptance_config_sha256'] == sha256(TRIAL)
            and trials['selection_sha256'] == sha256(NUMERICAL), 'cold-start proof is for another configuration')
    passes = {g for g, result in final_probe['groups'].items() if result['status'] == 'PASS'}
    winner = next((g for g in ranked['ranked_eligible'] if g in passes), None)
    decision = 'GO_REPLACEMENT' if winner else 'NO_GO_REPLACEMENT'
    when = now()
    resolution = dict(trials, phase='FROZEN', primary=winner or 'E13 G4', frozen_at=when,
                      recommendation=winner or 'E13 G4', selection=decision,
                      acceptance_sha256=sha256(ACCEPTANCE))
    # Research probe models remain published as weights; the frozen configuration
    # loads only its approved deployment members.
    if winner:
        resolution['systems'] = {winner: trials['systems'][winner]}
        fallback = resolution['systems'][winner]['fallback']
        if fallback == 'G1_if_independently_accepted_else_System_C':
            if 'G1' in passes:
                resolution['systems']['G1'] = trials['systems']['G1']
                resolution['systems'][winner]['fallback'] = 'G1'
            else:
                resolution['systems'][winner]['fallback'] = 'System C'
    else:
        resolution['systems'] = {}
    atomic_json(FINAL, resolution)
    atomic_json(DECISION, {'status': 'FROZEN', 'at': when, 'decision': decision,
                           'selected_e14': winner, 'recommended_submission': winner or 'E13 G4 (existing frozen decision)',
                           'preserved_system_c': str(SYSTEM_C), 'preserved_e13_g4': str(E13_G4),
                           'candidate_development': ranked,
                           'passed_cold_start': sorted(passes), 'inference_acceptance': sha256(ACCEPTANCE),
                           'final_config_sha256': sha256(FINAL)})
    files = [PROTOCOL,FOLDS,FIXTURES,CONFIGS/'candidate_freeze.json',FINAL,DECISION,ACCEPTANCE,
             RESULTS/'val_metrics.json',RESULTS/'oof_metrics.json',RESULTS/'calibration.json',DEV_PAIRS,NUMERICAL,TRIAL]
    sealed = {'status': 'FROZEN', 'frozen_at': when, 'purpose': 'historical descriptive evaluation only',
              'sealed_files': {str(p):sha256(p) for p in files}, 'members': val['members'],
              'probability': 'Raw arithmetic mean of both fixed-step seeds plus frozen OOF Platt diagnostic where fitted',
              'threshold': .5, 'decision': decision}
    atomic_json(CONFIGS/'historical_evaluation_freeze.json', sealed)
    append_summary('完整冷启动与提交决策冻结',
                   f'`{decision}`。部署验收通过的 E14 组为 {", ".join(sorted(passes)) if passes else "无"}。'
                   f'本次冻结推荐为 {resolution["recommendation"]}。E13 G4 与 System C 的历史权重和配置持续可用。'
                   'old_Test200 自此仅用于历史描述性评价。')
    state('DEPLOYMENT_FROZEN', decision=decision, final_system_sha256=sha256(FINAL))
    print(decision, resolution['recommendation'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare','finish'))
    args = parser.parse_args()
    (create if args.mode == 'prepare' else finish)()
