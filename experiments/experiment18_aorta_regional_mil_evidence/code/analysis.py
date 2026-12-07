"""Validate and assemble formal E18 predictions and paired development metrics."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from e18_data import cohort, samples
from e18_settings import E14, E15, RESULTS, RUNS, SEEDS, atomic_json, digest, now, read_json, require, run_dir, sha256

METRICS = ('auroc', 'acc', 'ba', 'sen', 'spe', 'f1', 'brier', 'logloss', 'ece')
PAIRS = (
    ('G1', 'G0'), ('G2', 'G1'), ('G3', 'G2'), ('G4', 'G3'),
    ('G6', 'G2'), ('G4', 'G6'), ('G6', 'E15 G3'), ('G3', 'G7'),
    ('G5', 'G3'), ('G8', 'G3'), ('G8', 'G5'), ('G9', 'G8'), ('G9', 'G4'),
    *((group, 'E15 G1') for group in ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9')),
    *((group, 'E16 G2') for group in ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9')),
)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def metric_rows(rows):
    y = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    p = np.asarray([float(row['probability']) for row in rows], dtype=np.float64)
    score = p
    require(len(y) > 0 and np.isfinite(p).all() and np.isfinite(score).all(), 'invalid prediction values')
    require(np.isin(y, (0, 1)).all() and set(y) == {0, 1}, 'both classes are required for metrics')
    pred = p >= .5
    positive, negative = y == 1, y == 0
    tp = int(np.sum(pred & positive)); fn = int(np.sum(~pred & positive))
    tn = int(np.sum(~pred & negative)); fp = int(np.sum(pred & negative))
    clipped = np.clip(p, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    bin_index = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for index in range(10):
        selected = bin_index == index
        if np.any(selected):
            ece += float(selected.mean()) * abs(float(p[selected].mean()) - float(y[selected].mean()))
    return {
        'n': int(len(y)), 'positive': int(positive.sum()), 'negative': int(negative.sum()),
        'auroc': float(roc_auc_score(y, score)), 'acc': float((tp + tn) / len(y)),
        'ba': float((tp / positive.sum() + tn / negative.sum()) / 2),
        'sen': float(tp / positive.sum()), 'spe': float(tn / negative.sum()),
        'f1': float(2 * tp / max(2 * tp + fp + fn, 1)),
        'brier': float(np.mean((p - y) ** 2)),
        'logloss': float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
        'ece': ece, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'threshold': .5,
    }


def validated_member(group, seed, fold, fit, held):
    output = run_dir(group, seed, fold)
    config_path = output / 'config.json'
    prediction_path = output / ('val_predictions.csv' if fold is None else 'held_predictions.csv')
    training = read_json(output / 'training.json')
    proof = read_json(output / 'checkpoint_verification.json')
    config = read_json(config_path)
    weight = output / 'best.pt'
    steps = 600 if fold is None else 480
    fit_ids = [sample['case_id'] for sample in fit]
    held_ids = [sample['case_id'] for sample in held]
    require(training['status'] == 'COMPLETE' and proof['status'] == 'PASS',
            f'incomplete formal task {group}/{seed}/{fold}')
    require(training['step'] == proof['step'] == steps and training['sample_presentations'] == steps * 4,
            f'fixed update budget mismatch for {group}/{seed}/{fold}')
    require(training['weight_sha256'] == proof['weight_sha256'] == sha256(weight),
            f'checkpoint identity mismatch for {group}/{seed}/{fold}')
    require(proof['config_sha256'] == sha256(config_path)
            and proof['predictions_sha256'] == sha256(prediction_path),
            f'configuration or prediction checksum mismatch for {group}/{seed}/{fold}')
    require(config['group'] == group and config['seed'] == seed and config['fold'] == fold
            and config['updates'] == steps and config['epochs'] == 15
            and config['fit_case_ids_sha256'] == digest(fit_ids)
            and config['held_ids_sha256'] == digest(held_ids)
            and config['fit_patient_groups_sha256'] == digest(sorted(s['row']['patient_group'] for s in fit)),
            f'patient or fold training identity mismatch for {group}/{seed}/{fold}')
    manifest_hash = training['source_manifest_sha256']
    manifest_record = read_json(RESULTS / 'source_manifest.json')
    allowed_manifest_hashes = {
        sha256(RESULTS / 'source_manifest.json'),
        'f974ce2c91b2bff0eddf97f06298217744ee2e9b42a213c4ece1623d68c9ed64',
    }
    amended_preserved = set(manifest_record.get('amendment', {}).get('preserved_complete_tasks', []))
    task_id = f'{group}-fold{fold}-{seed}'
    if task_id in amended_preserved:
        allowed_manifest_hashes.add(manifest_record['amendment']['previous_sha256'])
    require(manifest_hash in allowed_manifest_hashes,
            f'unrecognized source manifest identity for {group}/{seed}/{fold}')
    rows = read_rows(prediction_path)
    require([row['case_id'] for row in rows] == held_ids, f'prediction order or coverage mismatch for {group}/{seed}/{fold}')
    weight_sha = sha256(weight)
    for row, sample in zip(rows, held, strict=True):
        require(int(row['label']) == int(sample['row']['label'])
                and row['patient_group'] == sample['row']['patient_group'],
                f'patient identity mismatch for {group}/{seed}/{row["case_id"]}')
        row['weight_sha256'] = weight_sha
    return rows, {
        'weight_sha256': weight_sha, 'config_sha256': sha256(config_path),
        'prediction_sha256': sha256(prediction_path), 'fit_ids_sha256': config['fit_case_ids_sha256'],
        'held_ids_sha256': config['held_ids_sha256'], 'updates': steps,
    }


def merge_members(cohort_rows, member_rows, fold=None):
    maps = [{row['case_id']: row for row in rows} for rows in member_rows]
    require(all(len(mapping) == len(cohort_rows) for mapping in maps), 'member prediction count differs')
    output = []
    for sample in cohort_rows:
        case = sample['case_id']
        members = [mapping[case] for mapping in maps]
        require(all(int(row['label']) == int(members[0]['label']) == int(sample['row']['label'])
                    and row['patient_group'] == members[0]['patient_group'] == sample['row']['patient_group']
                    for row in members), f'paired identity mismatch at {case}')
        result = {
            'case_id': case, 'label': int(members[0]['label']),
            'patient_group': members[0]['patient_group'], 'hospital': members[0]['hospital'],
            'equipment': members[0]['equipment'], 'spacing_z_mm': members[0]['spacing_z_mm'],
            'probability': float(np.mean([np.float64(row['probability']) for row in members], dtype=np.float64)),
            'global_probability': float(np.mean([np.float64(row['global_probability']) for row in members], dtype=np.float64)),
            'seed503_logit': members[0]['logit'], 'seed1208_logit': members[1]['logit'],
            'seed503_probability': members[0]['probability'], 'seed1208_probability': members[1]['probability'],
            'seed503_global_probability': members[0]['global_probability'],
            'seed1208_global_probability': members[1]['global_probability'],
            'local_residual_seed503': members[0]['local_logit'],
            'local_residual_seed1208': members[1]['local_logit'],
            'seed503_weight_sha256': members[0]['weight_sha256'],
            'seed1208_weight_sha256': members[1]['weight_sha256'],
        }
        if fold is not None:
            result['fold'] = fold
        result['predicted_label_0_5'] = int(result['probability'] >= .5)
        output.append(result)
    return output


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assemble_group(group, train, validation=None):
    task_ids = []
    fold_metrics = {}
    member_oof = {seed: {} for seed in SEEDS}
    fold_provenance = {}
    for fold in range(1, 6):
        fit, held = cohort(fold)
        member_rows, identities = [], {}
        for seed in SEEDS:
            rows, identity = validated_member(group, seed, fold, fit, held)
            member_rows.append(rows)
            identities[str(seed)] = identity
            for row in rows:
                require(row['case_id'] not in member_oof[seed], f'duplicate OOF member row {group}/{seed}/{row["case_id"]}')
                member_oof[seed][row['case_id']] = row
            task_ids.append(f'{group}-fold{fold}-{seed}')
        merged = merge_members(held, member_rows, fold)
        fold_metrics[str(fold)] = metric_rows(merged)
        fold_provenance[str(fold)] = identities
    case_order = [sample['case_id'] for sample in train]
    require(all(set(rows) == set(case_order) for rows in member_oof.values()), f'{group} OOF is not exactly Train158')
    by_case = {}
    for fold in range(1, 6):
        held = cohort(fold)[1]
        fold_members = []
        for seed in SEEDS:
            fold_identity = fold_provenance[str(fold)][str(seed)]
            member_rows = []
            for sample in held:
                row = dict(member_oof[seed][sample['case_id']])
                row['weight_sha256'] = fold_identity['weight_sha256']
                member_rows.append(row)
            fold_members.append(member_rows)
        by_case.update({row['case_id']: row for row in merge_members(held, fold_members, fold)})
    oof_rows = [by_case[case] for case in case_order]
    pooled = metric_rows(oof_rows)
    weighted_auc_num = sum(fold_metrics[str(fold)]['auroc'] *
                           fold_metrics[str(fold)]['positive'] * fold_metrics[str(fold)]['negative']
                           for fold in range(1, 6))
    weighted_auc_den = sum(fold_metrics[str(fold)]['positive'] * fold_metrics[str(fold)]['negative']
                           for fold in range(1, 6))
    fold_stability = {
        name: {'mean': float(np.mean([fold_metrics[str(f)][name] for f in range(1, 6)])),
               'std': float(np.std([fold_metrics[str(f)][name] for f in range(1, 6)])),
               'worst': float(min(fold_metrics[str(f)][name] for f in range(1, 6)))}
        for name in ('auroc', 'acc', 'ba', 'sen', 'spe')
    }
    fold_stability['within_fold_pair_weighted_auroc'] = float(weighted_auc_num / weighted_auc_den)
    seed_metrics = {str(seed): metric_rows([member_oof[seed][case] for case in case_order]) for seed in SEEDS}

    result = {
        'status': 'COMPLETE', 'task_count': len(task_ids), 'expected_tasks': 10,
        'actual_updates': 10 * 480,
        'oof': {'metrics': pooled, 'folds': fold_metrics, 'fold_stability': fold_stability,
                'seed_metrics': seed_metrics, 'predictions_sha256': None,
                'fold_provenance': fold_provenance},
    }
    oof_path = RUNS / 'oof' / group / 'oof_predictions.csv'
    write_csv(oof_path, oof_rows)
    result['oof']['predictions_sha256'] = sha256(oof_path)
    if validation is not None:
        full_members, full_provenance = [], {}
        for seed in SEEDS:
            rows, identity = validated_member(group, seed, None, train, validation)
            full_members.append(rows)
            full_provenance[str(seed)] = identity
            task_ids.append(f'{group}-full-{seed}')
        val_rows = merge_members(validation, full_members)
        val_path = RUNS / 'full' / group / 'val_ensemble_predictions.csv'
        write_csv(val_path, val_rows)
        result['val40'] = {'metrics': metric_rows(val_rows), 'predictions_sha256': sha256(val_path),
                           'members': full_provenance}
        result['task_count'] = len(task_ids)
        result['expected_tasks'] = 12
        result['actual_updates'] += 1200
    atomic_json(RESULTS / 'groups' / f'{group}.json', result)
    return result


def historical_rows(scope, name, expected):
    e16 = E14.parents[0] / 'experiment16_global_anchored_complementary_ensemble'
    e15_path = E15 / 'runs'
    e14_path = E14 / 'runs'
    if name == 'G0':
        group = 'G1'
        path = (e14_path / group / 'val_predictions.csv' if scope == 'val40'
                else e14_path / 'OOF' / group / 'oof_predictions.csv')
        field = 'probability'
    elif name == 'G1':
        group = 'G1'
        path = (e15_path / group / 'val_ensemble_predictions.csv' if scope == 'val40'
                else e15_path / 'OOF' / group / 'oof_predictions.csv')
        field = 'probability'
    elif name.startswith('E15 '):
        group = name.split()[-1]
        path = (e15_path / group / 'val_ensemble_predictions.csv' if scope == 'val40'
                else e15_path / 'OOF' / group / 'oof_predictions.csv')
        field = 'probability'
    elif name.startswith('E14 '):
        group = name.split()[-1]
        path = (e14_path / group / 'val_predictions.csv' if scope == 'val40'
                else e14_path / 'OOF' / group / 'oof_predictions.csv')
        field = 'probability'
    elif name in ('System C', 'E16 G2'):
        path = e16 / 'runs/ensembles' / ('val_predictions.csv' if scope == 'val40' else 'oof_predictions.csv')
        field = 'system_c_probability' if name == 'System C' else 'G2_probability'
    else:
        return None
    if not path.is_file():
        return None
    rows = read_rows(path)
    by_case = {row['case_id']: row for row in rows}
    if len(by_case) != len(rows) or set(by_case) != {sample['case_id'] for sample in expected}:
        return None
    output = []
    for sample in expected:
        row = by_case[sample['case_id']]
        require(int(row['label']) == int(sample['row']['label']), f'historical label mismatch for {name}')
        output.append({**sample['row'], 'case_id': sample['case_id'], 'label': int(row['label']),
                       'probability': float(row[field]), 'logit': float(row[field])})
    return output


def historical_summary(scope, expected):
    names = ('System C', 'E14 G1', 'E14 G4', 'E15 G1', 'E15 G3', 'E15 G6A', 'E16 G2')
    result = {}
    for name in names:
        rows = historical_rows(scope, name, expected)
        result[name] = {'status': 'AVAILABLE' if rows is not None else 'NOT_AVAILABLE',
                        'metrics': metric_rows(rows) if rows is not None else None}
    return result


def stratified_indices(rows, draws, seed):
    folds = np.asarray([int(row.get('fold', 0)) for row in rows])
    labels = np.asarray([int(row['label']) for row in rows])
    rng = np.random.default_rng(seed)
    strata = [(fold, label) for fold in sorted(set(folds)) for label in (0, 1)]
    samples_by_fold = [np.flatnonzero((folds == fold) & (labels == label)) for fold, label in strata]
    samples_by_fold = [indices for indices in samples_by_fold if len(indices)]
    result = np.empty((draws, len(rows)), dtype=np.int64)
    for draw in range(draws):
        offset = 0
        for indices in samples_by_fold:
            selected = rng.choice(indices, size=len(indices), replace=True)
            result[draw, offset:offset + len(selected)] = selected
            offset += len(selected)
    return result


def bootstrap_metric_differences(y, p, q, score_p, score_q, indices):
    draws, n = indices.shape
    weights = np.zeros((draws, n), dtype=np.float64)
    np.add.at(weights, (np.repeat(np.arange(draws), n), indices.reshape(-1)), 1.0)
    positive, negative = y == 1, y == 0
    positive_count = weights[:, positive].sum(axis=1)
    negative_count = weights[:, negative].sum(axis=1)
    valid = (positive_count > 0) & (negative_count > 0)

    def summarize(probability, score):
        prediction = probability >= .5
        clipped = np.clip(probability, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
        result = {
            'acc': weights @ (prediction == y) / n,
            'brier': weights @ ((probability - y) ** 2) / n,
            'logloss': weights @ (-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))) / n,
            'sen': weights[:, positive] @ prediction[positive].astype(np.float64) / positive_count,
            'spe': weights[:, negative] @ (~prediction[negative]).astype(np.float64) / negative_count,
        }
        result['ba'] = (result['sen'] + result['spe']) / 2
        pairwise = (score[positive, None] > score[None, negative]).astype(np.float64)
        pairwise += .5 * (score[positive, None] == score[None, negative])
        numerator = np.einsum('bi,ij,bj->b', weights[:, positive], pairwise, weights[:, negative])
        result['auroc'] = numerator / (positive_count * negative_count)
        return result

    left, right = summarize(p, score_p), summarize(q, score_q)
    return {name: {'ci95': np.quantile((left[name] - right[name])[valid], [.025, .975]).tolist(),
                   'valid_replicates': int(valid.sum())} for name in left}


def metric_arrays(y, p, score):
    pred = p >= .5
    positive, negative = y == 1, y == 0
    tp = int(np.sum(pred & positive)); tn = int(np.sum(~pred & negative))
    fp = int(np.sum(pred & negative)); fn = int(np.sum(~pred & positive))
    clipped = np.clip(p, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    return {
        'auroc': float(roc_auc_score(y, score)), 'acc': float(np.mean(pred == y)),
        'sen': tp / positive.sum(), 'spe': tn / negative.sum(),
        'ba': float((tp / positive.sum() + tn / negative.sum()) / 2),
        'brier': float(np.mean((p - y) ** 2)),
        'logloss': float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
    }


def paired_comparison(left, right, seed):
    require([row['case_id'] for row in left] == [row['case_id'] for row in right], 'paired case IDs do not align')
    y = np.asarray([int(row['label']) for row in left], dtype=np.int64)
    require(np.array_equal(y, np.asarray([int(row['label']) for row in right])), 'paired labels do not align')
    p = np.asarray([float(row['probability']) for row in left], dtype=np.float64)
    q = np.asarray([float(row['probability']) for row in right], dtype=np.float64)
    score_p, score_q = p, q
    indices = stratified_indices(left, 2000, seed)
    correct_left, correct_right = (p >= .5) == y, (q >= .5) == y
    left_only = int(np.sum(correct_left & ~correct_right)); right_only = int(np.sum(~correct_left & correct_right))
    left_metrics, right_metrics = metric_arrays(y, p, score_p), metric_arrays(y, q, score_q)
    return {
        'delta_candidate_minus_reference': {name: left_metrics[name] - right_metrics[name]
                                            for name in left_metrics},
        'paired_stratified_bootstrap_95ci': bootstrap_metric_differences(y, p, q, score_p, score_q, indices),
        'mcnemar_exact_p': float(binomtest(left_only, left_only + right_only, .5).pvalue)
        if left_only + right_only else 1.0,
        'candidate_only_correct': left_only, 'reference_only_correct': right_only,
        'both_correct': int(np.sum(correct_left & correct_right)),
        'both_incorrect': int(np.sum(~correct_left & ~correct_right)),
        'candidate_probability_mean_abs_change': float(np.mean(np.abs(p - q))),
    }


def global_local_summary(rows):
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    full_probability = np.asarray([float(row['probability']) for row in rows], dtype=np.float64)
    global_probability = np.asarray([float(row['global_probability']) for row in rows], dtype=np.float64)
    full_prediction, global_prediction = full_probability >= .5, global_probability >= .5
    confidence_full = np.where(full_prediction, full_probability, 1 - full_probability)
    confidence_global = np.where(global_prediction, global_probability, 1 - global_probability)
    residuals = np.asarray([
        (float(row['local_residual_seed503']) + float(row['local_residual_seed1208'])) / 2
        for row in rows], dtype=np.float64)
    positive, negative = labels == 1, labels == 0
    return {
        'global_only_metrics': metric_rows([{'label': int(y), 'probability': float(p), 'logit': float(p)}
                                            for y, p in zip(labels, global_probability, strict=True)]),
        'final_metrics': metric_rows(rows),
        'local_residual_diagnostic_only': {
            'mean': float(residuals.mean()), 'mean_absolute': float(np.abs(residuals).mean()),
            'positive_mean': float(residuals[positive].mean()),
            'positive_mean_absolute': float(np.abs(residuals[positive]).mean()),
            'negative_mean': float(residuals[negative].mean()),
            'negative_mean_absolute': float(np.abs(residuals[negative]).mean()),
        },
        'corrections': {
            'corrected_fn': int(np.sum((labels == 1) & ~global_prediction & full_prediction)),
            'introduced_fn': int(np.sum((labels == 1) & global_prediction & ~full_prediction)),
            'corrected_fp': int(np.sum((labels == 0) & global_prediction & ~full_prediction)),
            'introduced_fp': int(np.sum((labels == 0) & ~global_prediction & full_prediction)),
            'global_high_confidence_errors': int(np.sum((global_prediction != labels) & (confidence_global >= .9))),
            'final_high_confidence_errors': int(np.sum((full_prediction != labels) & (confidence_full >= .9))),
        },
    }


def interaction_effect(group_rows):
    labels = np.asarray([int(row['label']) for row in group_rows['G2']], dtype=np.int64)
    matrices = {}
    for group in ('G2', 'G3', 'G4', 'G6'):
        rows = group_rows[group]
        require([row['case_id'] for row in rows] == [row['case_id'] for row in group_rows['G2']],
                '2x2 interaction group rows are not case aligned')
        matrices[group] = {
            'probability': np.asarray([float(row['probability']) for row in rows], dtype=np.float64),
            'score': np.asarray([float(row['probability']) for row in rows], dtype=np.float64),
        }
    effects = {}
    for metric in ('auroc', 'acc', 'ba', 'sen', 'spe', 'brier', 'logloss'):
        measured = {group: metric_arrays(labels, item['probability'], item['score'])
                    for group, item in matrices.items()}
        effects[metric] = ((measured['G4'][metric] - measured['G6'][metric])
                           - (measured['G3'][metric] - measured['G2'][metric]))
    order = stratified_indices(group_rows['G2'], 2000, 18_202_613)
    bootstrap = {metric: [] for metric in effects}
    for indices in order:
        drawn_y = labels[indices]
        measured = {group: metric_arrays(drawn_y, item['probability'][indices], item['score'][indices])
                    for group, item in matrices.items()}
        for metric in bootstrap:
            bootstrap[metric].append((measured['G4'][metric] - measured['G6'][metric])
                                     - (measured['G3'][metric] - measured['G2'][metric]))
    intervals = {metric: np.quantile(values, [.025, .975]).tolist()
                 for metric, values in bootstrap.items()}
    return {'effect': effects, 'fold_stratified_bootstrap_95ci': intervals,
            'draws': 2000, 'definition': '(G4-G6)-(G3-G2)',
            'interpretation_limit': 'fixed OOF predictions only; includes no training or architecture-selection uncertainty'}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--oof-only', action='store_true')
    args = parser.parse_args()
    train = samples('train')
    validation = None if args.oof_only else samples('val')
    groups = {}
    for group in ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9'):
        completed = sum((run_dir(group, seed, fold) / 'training.json').is_file()
                        and read_json(run_dir(group, seed, fold) / 'training.json').get('status') == 'COMPLETE'
                        for fold in (None, 1, 2, 3, 4, 5) for seed in SEEDS)
        try:
            groups[group] = assemble_group(group, train, validation)
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            groups[group] = {'status': 'PARTIAL', 'complete_tasks': int(completed),
                             'expected_tasks': 12, 'reason': str(error)}
    oof_complete = all(groups[group]['status'] == 'COMPLETE' for group in groups)
    val_complete = validation is not None and oof_complete
    atomic_json(RESULTS / 'oof_metrics.json', {
        'status': 'COMPLETE' if oof_complete else 'PARTIAL',
        'scope': 'classifier-level OOF conditional on the fixed V5 generator', 'at_bjt': now(),
        'groups': {group: item.get('oof') for group, item in groups.items()},
        'history': historical_summary('oof158', train), 'new_Test80_access': False,
        'old_Test200_new_access': False,
    })
    if validation is not None:
        atomic_json(RESULTS / 'val_metrics.json', {
            'status': 'COMPLETE' if val_complete else 'PARTIAL', 'selection_use': 'confirmation only after OOF freeze',
            'at_bjt': now(), 'groups': {group: item.get('val40') for group, item in groups.items()},
            'history': historical_summary('val40', validation), 'new_Test80_access': False,
            'old_Test200_new_access': False,
        })

    mechanism = {'status': 'PARTIAL', 'at_bjt': now(), 'scopes': {}}
    for scope, expected in ([('oof158', train)] if validation is None else
                            [('oof158', train), ('val40', validation)]):
        mechanism['scopes'][scope] = {}
        aligned_rows = {}
        for group in ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9'):
            if groups[group]['status'] != 'COMPLETE':
                mechanism['scopes'][scope][group] = {'status': 'NOT_AVAILABLE'}
                continue
            path = (RUNS / 'oof' / group / 'oof_predictions.csv' if scope == 'oof158'
                    else RUNS / 'full' / group / 'val_ensemble_predictions.csv')
            rows = read_rows(path)
            require([row['case_id'] for row in rows] == [sample['case_id'] for sample in expected],
                    f'{scope} mechanism rows mismatch for {group}')
            aligned_rows[group] = rows
            mechanism['scopes'][scope][group] = global_local_summary(rows)
        if all(group in aligned_rows for group in ('G2', 'G3', 'G4', 'G6')):
            mechanism['scopes'][scope]['global_bce_attention_interaction'] = interaction_effect(aligned_rows)
    mechanism['status'] = 'COMPLETE' if all(
        group in mechanism['scopes'].get('oof158', {})
        and mechanism['scopes']['oof158'][group].get('status') != 'NOT_AVAILABLE'
        for group in ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9')) else 'PARTIAL'
    atomic_json(RESULTS / 'mechanism_analysis.json', mechanism)

    comparisons = {}
    for left_name, right_name in PAIRS:
        scopes = [('oof158', train)]
        for scope, expected in scopes:
            left_rows = (read_rows(RUNS / 'oof' / left_name / 'oof_predictions.csv')
                         if left_name in groups and groups[left_name]['status'] == 'COMPLETE' else None)
            if left_name in ('G0', 'G1'):
                left_rows = historical_rows(scope, left_name, expected)
            elif left_name.startswith('E15 '):
                left_rows = historical_rows(scope, left_name, expected)
            elif left_name == 'E16 G2':
                left_rows = historical_rows(scope, left_name, expected)
            right_rows = (read_rows(RUNS / 'oof' / right_name / 'oof_predictions.csv')
                          if scope == 'oof158' and right_name in groups and groups[right_name]['status'] == 'COMPLETE' else
                          read_rows(RUNS / 'full' / right_name / 'val_ensemble_predictions.csv')
                          if scope == 'val40' and right_name in groups and groups[right_name]['status'] == 'COMPLETE' else None)
            if right_name in ('G0', 'G1'):
                right_rows = historical_rows(scope, right_name, expected)
            elif right_name.startswith('E15 '):
                right_rows = historical_rows(scope, right_name, expected)
            elif right_name == 'E16 G2':
                right_rows = historical_rows(scope, right_name, expected)
            key = f'{left_name} vs {right_name}'
            if left_rows is not None and right_rows is not None:
                comparisons[f'{scope}/{key}'] = paired_comparison(left_rows, right_rows, 18_202_612)
            else:
                comparisons[f'{scope}/{key}'] = {'status': 'NOT_AVAILABLE'}
    atomic_json(RESULTS / 'paired_statistics.json', {
        'status': 'COMPLETE' if all('status' not in item for item in comparisons.values()) else 'PARTIAL',
        'bootstrap_draws': 2000, 'bootstrap': 'fold-stratified patient resampling',
        'fixed_prediction_uncertainty_only': True, 'comparisons': comparisons,
    })
    print(f"OOF={sum(item['status'] == 'COMPLETE' for item in groups.values())}/8 "
          f"Val40={sum(item['status'] == 'COMPLETE' for item in groups.values())}/8", flush=True)
    return 0 if oof_complete and (args.oof_only or val_complete) else 75


if __name__ == '__main__':
    raise SystemExit(main())
