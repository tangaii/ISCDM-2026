"""Summarize real E17 Val40 and authorized crop-coverage results."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
QUEUE = E17 / 'configs/acceptance_manifest.json'
PREDICTIONS = E17 / 'runs/G2_val40/predictions.csv'
REFERENCE = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble/runs/ensembles/val_predictions.csv'
COVERAGE = ROOT / 'experiments/experiment12_matched_domain_branch_audit_ncct_complement/results/coverage_cases.csv'


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def calibration_error(labels, probabilities, bins=10):
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    edges = np.linspace(0., 1., bins + 1)
    result = 0.
    for index in range(bins):
        selected = ((probabilities >= edges[index]) & (probabilities <= edges[index + 1])
                    if index == bins - 1 else
                    (probabilities >= edges[index]) & (probabilities < edges[index + 1]))
        if selected.any():
            result += selected.mean() * abs(labels[selected].mean() - probabilities[selected].mean())
    return float(result)


def metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= .5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        'n': int(len(labels)), 'positive': int(labels.sum()), 'negative': int(len(labels) - labels.sum()),
        'auroc': float(roc_auc_score(labels, probabilities)),
        'acc': float(accuracy_score(labels, predictions)),
        'ba': float(balanced_accuracy_score(labels, predictions)),
        'sensitivity': float(tp / (tp + fn)) if tp + fn else None,
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
        'f1': float(f1_score(labels, predictions, zero_division=0)),
        'brier': float(brier_score_loss(labels, probabilities)),
        'logloss': float(log_loss(labels, probabilities, labels=[0, 1])),
        'ece_10_equal_width': calibration_error(labels, probabilities),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


def load_queue():
    data = json.loads(QUEUE.read_text(encoding='utf-8'))
    return {row['case_id']: row for row in data['cases']}


def analyze_val40():
    records = read_csv(PREDICTIONS)
    historical = read_csv(REFERENCE)
    authorized = load_queue()
    old = {row['case_id']: row for row in historical}
    expected = sorted(authorized)
    if len(records) != 40 or [row['case_id'] for row in records] != expected:
        raise ValueError('E17 complete Val40 output is missing, duplicated or reordered')
    if set(old) != set(expected):
        raise ValueError('frozen System C reference does not match the authorized Val40 queue')
    labels = [authorized[row['case_id']]['label'] for row in records]
    probabilities = [float(row['probability']) for row in records]
    historical_probabilities = [float(old[row['case_id']]['system_c_probability']) for row in records]
    differences = np.abs(np.asarray(probabilities) - np.asarray(historical_probabilities))
    result = {
        'status': 'PASS' if differences.max(initial=0.) <= 1e-4 else 'FAIL',
        'cohort': 'Val40', 'cases': len(records),
        'actual_forward_count': {'system_c_member_case_forwards': 120, 'case_level_ensembles': 40},
        'e17': metrics(labels, probabilities),
        'historical_system_c': metrics(labels, historical_probabilities),
        'comparison': {
            'per_case_probability_max_abs_difference': float(differences.max(initial=0.)),
            'per_case_probability_mean_abs_difference': float(differences.mean()),
            'p95_abs_difference': float(np.quantile(differences, .95)),
            'classification_changes': int(np.count_nonzero((np.asarray(probabilities) >= .5)
                                                           != (np.asarray(historical_probabilities) >= .5))),
            'cases_over_preregistered_tolerance_1e-4': [
                case_id for case_id, delta in zip(expected, differences) if delta > 1e-4],
            'per_case': [
                {'case_id': case_id, 'e17_probability': float(new),
                 'historical_probability': float(old[row['case_id']]['system_c_probability']),
                 'absolute_difference': float(delta), 'e17_prediction': int(float(new) >= .5),
                 'historical_prediction': int(float(old[row['case_id']]['system_c_probability']) >= .5)}
                for row, case_id, new, delta in zip(records, expected, probabilities, differences)],
        },
        'source_reference': str(REFERENCE),
        'threshold': .5,
    }
    output = E17 / 'results/val40_recheck.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


def val_coverage_rows():
    # The frozen coverage report is ordered by split. Read exactly the Val40 rows and stop.
    selected = []
    with COVERAGE.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row['split'] != 'val':
                if selected:
                    break
                raise ValueError('the frozen coverage report no longer begins with the Val40 block')
            selected.append(row)
            if len(selected) == 40:
                break
    if len(selected) != 40 or len({row['case_id'] for row in selected}) != 40:
        raise ValueError('the Val40-only coverage block is incomplete')
    return selected


def summarize_coverage():
    from audit import sha256
    authorized = load_queue()
    rows = val_coverage_rows()
    expected = set(authorized)
    if {row['case_id'] for row in rows} != expected:
        raise ValueError('coverage rows differ from the authorized Val40 IDs')
    coverage = []
    audit_rows = []
    for row in rows:
        case_id = row['case_id']
        case = authorized[case_id]
        if row['source_sha256'] != case['ncct']['sha256']:
            raise ValueError(f'historical prior source SHA differs for {case_id}')
        prior = Path(row['prior_cache_path'])
        approved_prior_root = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization/runs/G1_generation/prior_cache'
        if prior.parent != approved_prior_root or not prior.is_file() or sha256(prior) != row['prior_cache_sha256']:
            raise ValueError(f'historical Val40 prior cache is missing or changed for {case_id}')
        with np.load(prior, allow_pickle=False) as data:
            if not {'mask', 'plain', 'affine'}.issubset(data.files):
                raise ValueError(f'prior cache schema mismatch for {case_id}')
            mask = data['mask']
            mask_voxels = int(mask.sum())
            if mask_voxels != int(row['prior_voxels']):
                raise ValueError(f'prior voxel count changed for {case_id}')
        ratio = int(row['prior_intersection_voxels']) / mask_voxels if mask_voxels else 0.
        if abs(ratio - float(row['prior_intersection_fraction'])) > 2e-7:
            raise ValueError(f'coverage numerator or denominator mismatch for {case_id}')
        coverage.append(float(ratio))
        audit_rows.append({
            'case_id': case_id,
            'source_sha256': row['source_sha256'],
            'prior_cache_path': str(prior), 'prior_cache_sha256': row['prior_cache_sha256'],
            'prior_mask_sha256': row['prior_mask_sha256'],
            'prior_voxels': mask_voxels,
            'prior_intersection_voxels': int(row['prior_intersection_voxels']),
            'coverage': float(ratio),
            'outside_fraction': float(1. - ratio),
            'spacing_z_mm': float(case['spacing_z_mm']),
            'selection_metadata': {
                'native_ras_shape_xyz': json.loads(row['native_ras_shape_xyz']),
                'effective_input_crop_native_bounds_xyz': json.loads(row['effective_input_crop_native_bounds_xyz']),
                'touches_classifier_boundary': row['touches_classifier_boundary'] == 'True',
            },
        })
    values = np.asarray(coverage, dtype=np.float64)
    summary = {
        'status': 'PASS', 'cohort': 'Val40', 'effective_prior_count': len(values),
        'coverage_definition': '2 mm NCCT aorta-prior voxel centers inside the valid classifier support',
        'coverage': {
            'mean': float(values.mean()), 'min': float(values.min()), 'p10': float(np.quantile(values, .10)),
            'p25': float(np.quantile(values, .25)), 'median': float(np.median(values)),
            'p75': float(np.quantile(values, .75)), 'p90': float(np.quantile(values, .90)),
            'max': float(values.max()),
        },
        'outside_fraction_max': float((1. - values).max()),
        'empty_prior_cases': [row['case_id'] for row in audit_rows if row['prior_voxels'] == 0],
        'touching_classifier_boundary_cases': [row['case_id'] for row in audit_rows
                                               if row['selection_metadata']['touches_classifier_boundary']],
        'cases': audit_rows,
        'prior_source': str(COVERAGE),
        'rows_read': 40,
        'old_Test200_rows_read': 0,
        'new_Test80_accessed': False,
    }
    output = E17 / 'results/coverage.json'
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return summary


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ('val40', 'coverage'):
        raise SystemExit('usage: analysis.py val40|coverage')
    result = analyze_val40() if sys.argv[1] == 'val40' else summarize_coverage()
    print(json.dumps({key: value for key, value in result.items() if key not in ('cases', 'comparison')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
