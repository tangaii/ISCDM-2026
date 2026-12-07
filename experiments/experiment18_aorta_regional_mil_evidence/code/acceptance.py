"""Independent candidate checkpoint replay and fixed System C complementarity."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from analysis import metric_rows, read_rows, write_csv
from e18_data import samples
from e18_prediction import ensemble_rows, load_model, predict, torch_runtime
from e18_settings import E15, RESULTS, RUNS, SEEDS, atomic_json, now, read_json, require, run_dir, sha256

ROOT = Path(__file__).resolve().parents[1]
E16 = E15.parents[0] / 'experiment16_global_anchored_complementary_ensemble'


def load_prediction(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def compare_clean(member_rows, expected_rows):
    require([row['case_id'] for row in member_rows] == [row['case_id'] for row in expected_rows],
            'independent replay case order differs from the formal member prediction')
    differences = []
    for actual, expected in zip(member_rows, expected_rows, strict=True):
        require(int(actual['label']) == int(expected['label'])
                and actual['patient_group'] == expected['patient_group'],
                f'independent replay identity differs for {actual["case_id"]}')
        differences.append(abs(float(actual['logit']) - float(expected['logit'])))
    maximum = max(differences, default=0.0)
    require(maximum <= 2e-5, f'independent replay differs by {maximum}')
    return maximum


def complementary_rows(scope, arme_rows, expected):
    e16_path = E16 / 'runs/ensembles' / ('oof_predictions.csv' if scope == 'oof158' else 'val_predictions.csv')
    system_rows = load_prediction(e16_path)
    system = {row['case_id']: row for row in system_rows}
    require(len(system) == len(system_rows) == len(expected), f'{scope} System C case count differs')
    arme = {row['case_id']: row for row in arme_rows}
    require(set(arme) == set(system) == {sample['case_id'] for sample in expected},
            f'{scope} System C and ARME case identities differ')
    fused = []
    for sample in expected:
        case = sample['case_id']
        left, right = system[case], arme[case]
        label = int(sample['row']['label'])
        require(int(left['label']) == int(right['label']) == label,
                f'{scope} System C or ARME label differs for {case}')
        probability = float((np.float64(left['system_c_probability'])
                             + np.float64(right['probability'])) / np.float64(2.0))
        fused.append({'case_id': case, 'label': label, 'patient_group': sample['row']['patient_group'],
                      'fold': int(left['fold']) if scope == 'oof158' else '',
                      'system_c_probability': float(left['system_c_probability']),
                      'arme_probability': float(right['probability']),
                      'probability': probability, 'predicted_label_0_5': int(probability >= .5)})
    return fused


def update_configs(status, candidate, acceptance):
    config_path = Path(__file__).resolve().parents[1] / 'configs/research_candidate.json'
    config = read_json(config_path)
    config['val40_confirmation'] = acceptance.get('val40_confirmation')
    config['research_status'] = status
    config['deployment_decision'] = 'NO_GO_REPLACEMENT'
    config['internal_pipeline_status'] = acceptance.get('internal_pipeline_status', 'PARTIAL')
    config['submission_status'] = 'NOT_AUTHORIZED'
    atomic_json(config_path, config)

    final_path = Path(__file__).resolve().parents[1] / 'configs/final_system.json'
    final = read_json(final_path)
    final.update({
        'research_status': status, 'deployment_decision': 'NO_GO_REPLACEMENT',
        'internal_pipeline_status': acceptance.get('internal_pipeline_status', 'PARTIAL'),
        'submission_status': 'NOT_AUTHORIZED',
        'frozen_deployment': 'V5 + System C',
        'e17_final_system_sha256': '3b3040604155a7c4775b049f64373853e5676bb254ddf328116cad79d63ae6ff',
        'research_candidate_group': candidate.get('group'),
        'research_candidate_pre_val_sha256': sha256(RESULTS / 'research_candidate_pre_val.json'),
        'acceptance_sha256': sha256(RESULTS / 'inference_acceptance.json'),
    })
    atomic_json(final_path, final)


def main():
    candidate_path = RESULTS / 'research_candidate_pre_val.json'
    candidate = read_json(candidate_path)
    train, validation = samples('train'), samples('val')
    if candidate['status'] == 'NO_GO_NEW_RESEARCH_CANDIDATE':
        result = {
            'status': 'NO_GO_NEW_RESEARCH_CANDIDATE', 'at_bjt': now(),
            'reason': candidate['reason'], 'candidate_pre_val_sha256': sha256(candidate_path),
            'old_Test200_new_access': False, 'new_Test80_access': False,
        }
        atomic_json(RESULTS / 'inference_acceptance.json', result)
        update_configs('NO_GO_NEW_RESEARCH_CANDIDATE', candidate, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0

    require(candidate['status'] == 'FROZEN_BEFORE_VAL40_CONFIRMATION',
            'candidate must be frozen from OOF and robustness before Val40 confirmation')
    group = candidate['group']
    require(set(candidate['full_weights']) == {str(seed) for seed in SEEDS},
            'candidate must contain both fixed full-fit seed members')
    torch_runtime()
    device = __import__('torch').device('cuda:0')
    member_predictions, member_receipts = [], {}
    for seed in SEEDS:
        output = run_dir(group, seed)
        trained = read_json(output / 'training.json')
        require(trained['status'] == 'COMPLETE' and trained['step'] == 600,
                f'candidate full training is incomplete for seed {seed}')
        weight = output / 'best.pt'
        config = output / 'config.json'
        identity = candidate['full_weights'][str(seed)]
        require(sha256(weight) == identity['weight_sha256']
                and sha256(config) == identity['config_sha256'],
                f'candidate full weight or configuration changed for seed {seed}')
        model, loaded = load_model(group, seed, device, expected_sha=identity['weight_sha256'])
        rows = predict(model, validation, device, release=True)
        saved = load_prediction(output / 'val_predictions.csv')
        difference = compare_clean(rows, saved)
        member_predictions.append(rows)
        member_receipts[str(seed)] = {
            'weight_sha256': sha256(weight), 'config_sha256': sha256(config),
            'formal_prediction_sha256': sha256(output / 'val_predictions.csv'),
            'independent_replay_n': len(rows), 'max_abs_logit_difference': difference,
            'strict_load_source': loaded['source'], 'status': 'PASS',
        }
        del model
        __import__('torch').cuda.empty_cache()
    fused_rows = ensemble_rows(validation, member_predictions)
    group_val_path = RUNS / 'full' / group / 'val_ensemble_predictions.csv'
    formal_ensemble = load_prediction(group_val_path)
    require([row['case_id'] for row in fused_rows] == [row['case_id'] for row in formal_ensemble],
            'independent candidate ensemble order differs from the formal Val40 ensemble')
    max_probability_difference = max(abs(float(a['probability']) - float(b['probability']))
                                     for a, b in zip(fused_rows, formal_ensemble, strict=True))
    require(max_probability_difference <= 2e-7,
            f'independent seed-probability ensemble differs by {max_probability_difference}')

    val_metrics = read_json(RESULTS / 'val_metrics.json')['groups'][group]['metrics']
    thresholds = read_json(Path(__file__).resolve().parents[1] / 'configs/selection_protocol.json')['val_confirm']
    confirmation = {
        'metrics': val_metrics, 'thresholds': thresholds,
        'pass': val_metrics['auroc'] >= thresholds['auroc_min']
        and val_metrics['acc'] >= thresholds['acc_min']
        and val_metrics['sen'] >= thresholds['sen_min']
        and val_metrics['spe'] >= thresholds['spe_min'],
        'seed_probability_mean_replay_max_abs_difference': max_probability_difference,
    }
    status = 'GO_NEW_RESEARCH_CANDIDATE' if confirmation['pass'] else 'NO_GO_NEW_RESEARCH_CANDIDATE'
    result = {
        'status': 'PASS' if all(item['status'] == 'PASS' for item in member_receipts.values()) else 'FAIL',
        'research_status': status, 'deployment_decision': 'NO_GO_REPLACEMENT',
        'internal_pipeline_status': 'INTERNAL_PIPELINE_READY', 'submission_status': 'NOT_AUTHORIZED',
        'candidate_group': group, 'candidate_pre_val_sha256': sha256(candidate_path),
        'member_replays': member_receipts, 'validation_n': len(validation),
        'val40_confirmation': confirmation,
        'old_Test200_new_access': False, 'new_Test80_access': False,
    }
    atomic_json(RESULTS / 'inference_acceptance.json', result)
    if confirmation['pass']:
        oof_rows = load_prediction(RUNS / 'oof' / group / 'oof_predictions.csv')
        val_fused = complementary_rows('val40', fused_rows, validation)
        oof_fused = complementary_rows('oof158', oof_rows, train)
        write_csv(RESULTS / 'complementarity_oof.csv', oof_fused)
        write_csv(RESULTS / 'complementarity_val40.csv', val_fused)
        complementarity = {
            'status': 'COMPLETE', 'formula': '(System C probability + ARME probability) / 2',
            'blend_weight_system_c': .5, 'blend_weight_arme': .5,
            'selected_candidate_group': group, 'participates_in_architecture_selection': False,
            'oof158': metric_rows(oof_fused), 'val40': metric_rows(val_fused),
            'robustness_status': 'NOT_EVALUATED_FOR_FIXED_ENSEMBLE',
            'reason': 'System C and E18 stress outputs were not recomputed under the shared case-id stress seeds.',
            'predictions_sha256': {'oof158': sha256(RESULTS / 'complementarity_oof.csv'),
                                   'val40': sha256(RESULTS / 'complementarity_val40.csv')},
        }
        atomic_json(RESULTS / 'complementarity.json', complementarity)
        result['complementarity'] = complementarity
        atomic_json(RESULTS / 'inference_acceptance.json', result)
    update_configs(status, candidate, result)
    print(json.dumps({'status': result['status'], 'research_status': status,
                      'candidate_group': group, 'val40_confirmation': confirmation}, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
