"""Pre-registered OOF and robustness gates for one E18 research candidate."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from e18_settings import E15, RESULTS, RUNS, SEEDS, atomic_json, now, read_json, require, run_dir, sha256

PROTOCOL = Path(__file__).resolve().parents[1] / 'configs/selection_protocol.json'
GROUPS = ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9')
METRICS = ('auroc', 'ba', 'sen', 'spe', 'brier', 'logloss')


def oof_source():
    result = read_json(RESULTS / 'oof_metrics.json')
    require(result.get('status') == 'COMPLETE'
            and result.get('scope') == 'classifier-level OOF conditional on the fixed V5 generator',
            'selection requires complete classifier-level OOF')
    baseline = result['history']['E15 G1']
    require(baseline['status'] == 'AVAILABLE', 'E15 G1 OOF reference is unavailable')
    return result, baseline['metrics']


def basic_gates(candidate, baseline, protocol):
    limit = protocol['noninferiority']
    delta = {name: float(candidate[name]) - float(baseline[name]) for name in METRICS}
    noninferior = (
        delta['auroc'] >= -limit['auroc_drop_max']
        and delta['ba'] >= -limit['ba_drop_max']
        and delta['sen'] >= -limit['sen_drop_max']
        and delta['spe'] >= -limit['spe_drop_max']
        and delta['brier'] <= limit['brier_increase_max']
        and delta['logloss'] <= limit['logloss_increase_max']
    )
    benefit = (
        delta['auroc'] >= .005
        or (delta['ba'] >= .02 and delta['auroc'] >= 0)
        or (delta['auroc'] >= 0 and delta['ba'] >= 0 and delta['sen'] >= 0 and delta['spe'] >= 0
            and delta['brier'] <= -.005 and delta['logloss'] <= -.02)
    )
    score = (.60 * candidate['auroc'] + .15 * candidate['acc'] + .15 * candidate['f1']
             + .10 * min(candidate['sen'], candidate['spe']))
    return {'delta_vs_E15_G1': delta, 'noninferiority_pass': noninferior,
            'substantive_benefit_pass': benefit, 'rank_score': float(score)}


def prepare():
    protocol = read_json(PROTOCOL)
    require(protocol['status'] == 'FROZEN_BEFORE_TRAINING', 'selection protocol is not frozen')
    metrics, baseline = oof_source()
    shortlist, groups_to_stress = {}, []
    for group in GROUPS:
        group_result = read_json(RESULTS / 'groups' / f'{group}.json')
        oof = metrics['groups'].get(group)
        complete = (group_result.get('status') == 'COMPLETE'
                    and group_result.get('task_count') == 12
                    and group_result.get('expected_tasks') == 12
                    and group_result.get('actual_updates') == 6000
                    and oof is not None and oof.get('metrics', {}).get('n') == 158)
        if not complete:
            shortlist[group] = {'status': 'PARTIAL', 'basic_gates': None}
            continue
        gates = basic_gates(oof['metrics'], baseline, protocol)
        ready_for_stress = gates['noninferiority_pass']
        shortlist[group] = {
            'status': 'COMPLETE', 'basic_gates': gates,
            'eligible_for_robustness': ready_for_stress,
            'eligible_for_candidate_if_robust': ready_for_stress and gates['substantive_benefit_pass'],
        }
        if ready_for_stress:
            groups_to_stress.append(group)
    output = {
        'status': 'ROBUSTNESS_REQUIRED' if groups_to_stress else 'NO_BASIC_ELIGIBLE_GROUP',
        'at_bjt': now(), 'protocol_sha256': sha256(PROTOCOL),
        'selection_protocol_sha256': sha256(Path(__file__).resolve().parents[1] / 'configs/selection_protocol.json'),
        'reference': 'E15 G1', 'reference_metrics': baseline,
        'selection_uses_val40': False, 'groups_to_stress': groups_to_stress,
        'groups': shortlist,
    }
    atomic_json(RESULTS / 'selection_shortlist.json', output)
    print(json.dumps({'status': output['status'], 'groups_to_stress': groups_to_stress}, ensure_ascii=False))
    return output


def parameter_count(group):
    state_path = run_dir(group, 503) / 'best.pt'
    payload = torch.load(state_path, map_location='cpu', weights_only=True, mmap=True)
    count = sum(tensor.numel() for tensor in payload['model'].values() if isinstance(tensor, torch.Tensor))
    del payload
    return int(count)


def stress_gate(group, reference, protocol):
    candidate_path = RESULTS / 'robustness' / f'{group}.json'
    baseline_path = RESULTS / 'robustness' / 'E15_G1.json'
    if not candidate_path.is_file() or not baseline_path.is_file():
        return {'status': 'FAIL_CLOSED', 'reason': 'required candidate or E15 G1 stress result is missing'}
    try:
        candidate = read_json(candidate_path)
        baseline = read_json(baseline_path)
    except (OSError, ValueError, TypeError) as error:
        return {'status': 'FAIL_CLOSED', 'reason': f'robustness result could not be read: {error}'}
    if candidate.get('status') != 'COMPLETE' or baseline.get('status') != 'COMPLETE':
        return {'status': 'FAIL_CLOSED', 'reason': 'candidate or E15 G1 stress evaluation is incomplete'}
    candidate_stress = candidate.get('stressors', {})
    baseline_stress = baseline.get('stressors', {})
    stresses = ('thickness', 'blur', 'noise_gain')
    if not all(f'oof158/{stress}' in candidate_stress and f'oof158/{stress}' in baseline_stress
               for stress in stresses):
        return {'status': 'FAIL_CLOSED', 'reason': 'required OOF stress condition is missing'}
    ba_deltas, sen_deltas = {}, {}
    for stress in stresses:
        cand = candidate_stress[f'oof158/{stress}']
        base = baseline_stress[f'oof158/{stress}']
        if cand.get('n') != 158 or base.get('n') != 158:
            return {'status': 'FAIL_CLOSED', 'reason': f'incorrect OOF stress case count for {stress}'}
        if not all(name in cand and name in base for name in ('ba', 'sen')):
            return {'status': 'FAIL_CLOSED', 'reason': f'BA or SEN is missing for stress {stress}'}
        try:
            values = [float(item[name]) for item in (cand, base) for name in ('ba', 'sen')]
        except (TypeError, ValueError):
            return {'status': 'FAIL_CLOSED', 'reason': f'invalid BA or SEN for stress {stress}'}
        if not all(math.isfinite(value) for value in values):
            return {'status': 'FAIL_CLOSED', 'reason': f'nonfinite BA or SEN for stress {stress}'}
        ba_deltas[stress] = cand['ba'] - base['ba']
        sen_deltas[stress] = cand['sen'] - base['sen']
    limits = protocol['robustness']
    ba_pass = min(ba_deltas.values()) >= -limits['worst_stress_ba_drop_max']
    sen_pass = min(sen_deltas.values()) >= -limits['worst_stress_sen_drop_max']
    clean_difference = candidate.get('clean_replay_max_abs_logit_difference')
    baseline_clean_difference = baseline.get('clean_replay_max_abs_logit_difference')
    try:
        clean_values = [float(clean_difference), float(baseline_clean_difference)]
    except (TypeError, ValueError):
        return {'status': 'FAIL_CLOSED', 'reason': 'clean replay identity check is missing or invalid'}
    if (not all(math.isfinite(value) for value in clean_values)
            or any(value > 2e-5 for value in clean_values)):
        return {'status': 'FAIL_CLOSED', 'reason': 'clean replay identity check is missing or failed'}
    return {
        'status': 'PASS' if ba_pass and sen_pass else 'FAIL',
        'stress_ba_delta_vs_E15_G1': ba_deltas,
        'stress_sen_delta_vs_E15_G1': sen_deltas,
        'worst_ba_delta': min(ba_deltas.values()), 'worst_sen_delta': min(sen_deltas.values()),
        'ba_pass': ba_pass, 'sen_pass': sen_pass,
        'clean_replay_max_abs_logit_difference': candidate['clean_replay_max_abs_logit_difference'],
        'reference_clean_replay_max_abs_logit_difference': baseline['clean_replay_max_abs_logit_difference'],
        'candidate_results_sha256': sha256(RESULTS / 'robustness' / f'{group}.json'),
        'reference_results_sha256': sha256(RESULTS / 'robustness' / 'E15_G1.json'),
    }


def finalize():
    shortlist = read_json(RESULTS / 'selection_shortlist.json')
    require(shortlist['status'] in ('ROBUSTNESS_REQUIRED', 'NO_BASIC_ELIGIBLE_GROUP'),
            'selection shortlist must be prepared before robustness finalization')
    protocol = read_json(PROTOCOL)
    metrics = read_json(RESULTS / 'oof_metrics.json')
    reference = metrics['history']['E15 G1']['metrics']
    group_records = []
    for group in GROUPS:
        item = shortlist['groups'][group]
        if item['status'] != 'COMPLETE':
            continue
        oof_metrics = metrics['groups'][group]['metrics']
        gates = item['basic_gates']
        robustness = None
        if item['eligible_for_robustness']:
            robustness = stress_gate(group, reference, protocol)
        candidate_eligible = bool(item['eligible_for_candidate_if_robust']
                                  and robustness is not None and robustness['status'] == 'PASS')
        group_records.append({
            'group': group, 'oof_metrics': oof_metrics, 'basic_gates': gates,
            'robustness': robustness, 'candidate_eligible': candidate_eligible,
            'parameter_count': parameter_count(group),
        })

    eligible = [item for item in group_records if item['candidate_eligible']]
    fixed_order = {group: index for index, group in enumerate(GROUPS)}
    eligible.sort(key=lambda item: (
        -item['basic_gates']['rank_score'], -item['robustness']['worst_ba_delta'],
        -item['oof_metrics']['auroc'], item['oof_metrics']['brier'],
        item['oof_metrics']['logloss'], item['parameter_count'], fixed_order[item['group']],
    ))
    if eligible:
        selected = eligible[0]
        group = selected['group']
        fold_weights = {}
        for fold in range(1, 6):
            fold_weights[str(fold)] = {}
            for seed in SEEDS:
                output = run_dir(group, seed, fold)
                fold_weights[str(fold)][str(seed)] = {
                    'weight_sha256': sha256(output / 'best.pt'),
                    'config_sha256': sha256(output / 'config.json'),
                }
        full_weights = {}
        for seed in SEEDS:
            output = run_dir(group, seed)
            full_weights[str(seed)] = {
                'weight_sha256': sha256(output / 'best.pt'),
                'config_sha256': sha256(output / 'config.json'),
            }
        candidate = {
            'status': 'FROZEN_BEFORE_VAL40_CONFIRMATION', 'at_bjt': now(),
            'group': group, 'architecture': 'ARME++',
            'selection_protocol_sha256': sha256(PROTOCOL),
            'selection_shortlist_sha256': sha256(RESULTS / 'selection_shortlist.json'),
            'oof_metrics_sha256': sha256(RESULTS / 'oof_metrics.json'),
            'robustness_metrics_sha256': sha256(RESULTS / 'robustness' / f'{group}.json'),
            'rank_score': selected['basic_gates']['rank_score'],
            'oof_metrics': selected['oof_metrics'], 'basic_gates': selected['basic_gates'],
            'robustness': selected['robustness'], 'parameter_count': selected['parameter_count'],
            'fold_weights': fold_weights, 'full_weights': full_weights,
            'candidate_count_after_gates': len(eligible),
            'eligible_order': [item['group'] for item in eligible],
            'val40_used_for_selection': False,
        }
        atomic_json(RESULTS / 'research_candidate_pre_val.json', candidate)
        atomic_json(Path(__file__).resolve().parents[1] / 'configs/research_candidate.json', candidate)
        status = 'CANDIDATE_FROZEN'
    else:
        candidate = {
            'status': 'NO_GO_NEW_RESEARCH_CANDIDATE', 'at_bjt': now(),
            'reason': 'No complete E18 group passed all frozen OOF, substantive benefit and robustness gates.',
            'selection_protocol_sha256': sha256(PROTOCOL),
            'selection_shortlist_sha256': sha256(RESULTS / 'selection_shortlist.json'),
            'oof_metrics_sha256': sha256(RESULTS / 'oof_metrics.json'),
            'groups': group_records, 'val40_used_for_selection': False,
        }
        atomic_json(RESULTS / 'research_candidate_pre_val.json', candidate)
        atomic_json(Path(__file__).resolve().parents[1] / 'configs/research_candidate.json', candidate)
        status = 'NO_GO_NEW_RESEARCH_CANDIDATE'

    final = {
        'status': status, 'at_bjt': now(), 'group_results': group_records,
        'candidate': candidate, 'val40_used_for_selection': False,
        'selection_protocol_sha256': sha256(PROTOCOL),
    }
    atomic_json(RESULTS / 'final_selection.json', final)
    print(json.dumps({'status': status, 'candidate': candidate.get('group'),
                      'eligible_order': candidate.get('eligible_order', [])}, ensure_ascii=False))
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'finalize'))
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else finalize()


if __name__ == '__main__':
    main()
