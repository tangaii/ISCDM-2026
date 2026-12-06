"""Build fixed GACE predictions and compute clean OOF and Val40 evidence."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
E10 = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E14 = ROOT / 'experiments/experiment14_residual_aorta_deltafusion'
E15 = ROOT / 'experiments/experiment15_global_preserved_aortic_learning'
OUT = E16 / 'runs/ensembles'
RESULTS = E16 / 'results'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_csv(path: Path, records):
    if not records:
        raise ValueError(f'cannot write an empty prediction file {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def rows(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def index_rows(path: Path):
    records = rows(path)
    result = {}
    for row in records:
        case = row['case_id']
        if case in result:
            raise ValueError(f'duplicate case {case} in {path}')
        result[case] = row
    return result


def probability(row, key='probability'):
    value = float(row[key])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'invalid probability {value}')
    return np.float64(value)


def sigmoid_probability(logit):
    return np.float64(expit(np.float64(logit)))


def meta(case, source):
    return {'case_id': case, 'label': int(source['label']),
            'patient_group': source.get('patient_group', case),
            'hospital': source.get('hospital', ''), 'equipment': source.get('equipment', ''),
            'spacing_z_mm': float(source.get('spacing_z_mm', source.get('spacing_z', 'nan'))),
            'fold': int(source['fold']) if source.get('fold') not in (None, '') else None}


def checked_coverage(items, expected_n, name):
    if len(items) != expected_n or len(set(items)) != expected_n:
        raise ValueError(f'{name} contains {len(items)} rows and {len(set(items))} unique IDs')


def make_system_c_oof():
    member_maps = {}
    fold_by_case = {}
    for fold in range(1, 6):
        for seed in (503, 1208, 2026):
            path = E16 / 'runs/G1/OOF' / f'fold{fold}' / f'seed{seed}' / 'held_predictions.csv'
            if not path.is_file():
                raise FileNotFoundError(path)
            current = index_rows(path)
            for case, row in current.items():
                if case in fold_by_case and fold_by_case[case] != fold:
                    raise ValueError(f'case {case} appears in multiple folds')
                fold_by_case[case] = fold
                member_maps.setdefault(seed, {})[case] = row
    cases = sorted(fold_by_case)
    checked_coverage(cases, 158, 'System C reconstructed OOF')
    if any(len(member_maps[seed]) != 158 for seed in member_maps):
        raise ValueError('one System C seed is missing held predictions')
    output = []
    for case in cases:
        source = member_maps[503][case]
        probabilities = [probability(member_maps[seed][case]) for seed in (503, 1208, 2026)]
        p = np.mean(probabilities, dtype=np.float64)
        output.append({**meta(case, source), 'system_c_probability': float(p),
                       'system_c_seed503_probability': float(probabilities[0]),
                       'system_c_seed1208_probability': float(probabilities[1]),
                       'system_c_seed2026_probability': float(probabilities[2]),
                       'system_c_prediction': int(p >= .5)})
    return output


def make_member_mean_val(directory: Path, seeds=(503, 1208)):
    maps = [index_rows(directory / f'seed{seed}' / 'val_predictions.csv') for seed in seeds]
    cases = sorted(maps[0])
    checked_coverage(cases, 40, str(directory))
    if any(set(item) != set(cases) for item in maps[1:]):
        raise ValueError(f'Val40 case mismatch in {directory}')
    output = []
    for case in cases:
        source = maps[0][case]
        p_values = [probability(item[case]) for item in maps]
        p = np.mean(p_values, dtype=np.float64)
        output.append({**meta(case, source), 'probability': float(p),
                       'seed_probabilities': [float(x) for x in p_values],
                       'prediction': int(p >= .5)})
    return output


def make_system_c_val():
    records = make_member_mean_val(E10 / 'runs/G2_V5_DeltaFusion', seeds=(503, 1208, 2026))
    return [{**{key: value for key, value in row.items() if key not in ('probability', 'prediction')},
             'system_c_probability': row['probability'], 'system_c_prediction': row['prediction']}
            for row in records]


def local_oof(path: Path, name: str):
    records = index_rows(path)
    checked_coverage(records, 158, name)
    result = []
    for case in sorted(records):
        row = records[case]
        result.append({**meta(case, row), name: float(probability(row)),
                       'prediction': int(probability(row) >= .5)})
    return result


def local_val(directory: Path, name: str):
    records = make_member_mean_val(directory)
    return [{**{key: value for key, value in record.items() if key not in ('probability', 'prediction')},
             name: record['probability'], 'prediction': record['prediction']} for record in records]


def merge_clean(system_c, r1, r3, r4, split):
    source = {row['case_id']: row for row in system_c}
    for group in (r1, r3, r4):
        if set(source) != {row['case_id'] for row in group}:
            raise ValueError(f'{split} case identities do not align across systems')
        for row in group:
            current = source[row['case_id']]
            for key in ('label', 'patient_group', 'hospital', 'equipment'):
                if str(current[key]) != str(row[key]):
                    raise ValueError(f'{split} metadata mismatch for {row["case_id"]}: {key}')
            current.update({key: row[key] for key in ('r1_probability', 'r3_probability', 'r4_probability')
                            if key in row})
    groups = []
    for current in sorted(source.values(), key=lambda row: row['case_id']):
        p_c = np.float64(current['system_c_probability'] if 'system_c_probability' in current
                         else current['system_c_probability'])
        p_r1, p_r3, p_r4 = (np.float64(current[key]) for key in
                            ('r1_probability', 'r3_probability', 'r4_probability'))
        values = {'G1': p_c, 'G2': (p_c + p_r1) / 2,
                  'G3': (2 * p_c + p_r1) / 3,
                  'G4': (2 * p_c + p_r3) / 3,
                  'G5': (2 * p_c + p_r4) / 3,
                  'G6': p_c + np.clip((p_r1 - p_c) / 3, -0.15, 0.15)}
        current.update({f'{name}_probability': float(value) for name, value in values.items()})
        current.update({f'{name}_prediction': int(value >= .5) for name, value in values.items()})
        current['g6_correction'] = float(values['G6'] - p_c)
        current['g6_correction_clipped'] = int(abs((p_r1 - p_c) / 3) > 0.15)
        groups.append(current)
    return groups


def metric(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or len(y) == 0 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('invalid y/p arrays')
    pred = p >= .5
    tp = int(np.sum(pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0))); fn = int(np.sum(~pred & (y == 1)))
    pos, neg = int(y.sum()), int((y == 0).sum())
    clipped = np.clip(p, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    bins = np.minimum(9, np.floor(p * 10).astype(int))
    ece = sum(float(np.mean(bins == b) * abs(p[bins == b].mean() - y[bins == b].mean()))
              for b in np.unique(bins))
    if pos and neg:
        auroc = float(roc_auc_score(y, p)); auprc = float(average_precision_score(y, p))
    else:
        auroc = auprc = None
    sen = tp / pos if pos else None; spe = tn / neg if neg else None
    return {'n': len(y), 'positive': pos, 'negative': neg, 'auroc': auroc, 'auprc': auprc,
            'acc': (tp + tn) / len(y), 'ba': (sen + spe) / 2 if sen is not None and spe is not None else None,
            'sen': sen, 'spe': spe, 'f1': 2 * tp / max(2 * tp + fp + fn, 1),
            'brier': float(np.mean((p-y)**2)),
            'logloss': float(-np.mean(np.where(y == 1, np.log(clipped), np.log1p(-clipped)))),
            'ece': ece, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'threshold': .5,
            'numeric': {'p_exact_zero': int((p == 0).sum()), 'p_exact_one': int((p == 1).sum()),
                        'probability_ties': int(len(p) - len(np.unique(p)))}}


def internal_score(metrics):
    return float(.60 * metrics['auroc'] + .15 * metrics['acc'] + .15 * metrics['f1']
                 + .10 * min(metrics['sen'], metrics['spe']))


def work_points(y, p):
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    spe = 1 - fpr
    valid_spe = np.where(spe >= .85)[0]
    valid_sen = np.where(tpr >= .89)[0]
    best_sen = valid_spe[np.argmax(tpr[valid_spe])] if len(valid_spe) else None
    best_spe = valid_sen[np.argmax(spe[valid_sen])] if len(valid_sen) else None
    def point(index):
        if index is None:
            return None
        return {'threshold': float(thresholds[index]), 'sen': float(tpr[index]), 'spe': float(spe[index])}
    return {'sen_at_spe_85': point(best_sen), 'spe_at_sen_89': point(best_spe),
            'convention': 'discrete sklearn roc_curve thresholds including boundary; research description only'}


def high_confidence(y, p):
    pred = p >= .5; error = pred != y; high = np.maximum(p, 1-p) >= .9
    return {'errors': int(error.sum()), 'high_confidence_errors': int((error & high).sum()),
            'high_confidence_error_case_fraction': float((error & high).mean()),
            'high_confidence_error_fraction_of_errors': float((error & high).sum() / max(error.sum(), 1)),
            'high_confidence_false_negative': int((error & ~pred & (y == 1) & high).sum()),
            'high_confidence_false_positive': int((error & pred & (y == 0) & high).sum())}


def fold_stability(records, group):
    by_fold = {}
    for fold in range(1, 6):
        subset = [row for row in records if int(row['fold']) == fold]
        y = np.asarray([int(row['label']) for row in subset])
        p = np.asarray([float(row[f'{group}_probability']) for row in subset])
        by_fold[str(fold)] = metric(y, p)
    aurocs = [item['auroc'] for item in by_fold.values()]
    bas = [item['ba'] for item in by_fold.values()]
    sens = [item['sen'] for item in by_fold.values()]
    weights = [item['positive'] * item['negative'] for item in by_fold.values()]
    pair_auc = float(sum(item * weight for item, weight in zip(aurocs, weights)) / sum(weights))
    pooled_y = np.asarray([int(row['label']) for row in records]); pooled_p = np.asarray([float(row[f'{group}_probability']) for row in records])
    return {'folds': by_fold, 'mean_auroc': float(np.mean(aurocs)), 'std_auroc': float(np.std(aurocs, ddof=1)),
            'mean_ba': float(np.mean(bas)), 'std_ba': float(np.std(bas, ddof=1)),
            'mean_sen': float(np.mean(sens)), 'std_sen': float(np.std(sens, ddof=1)),
            'worst_auroc': float(np.min(aurocs)), 'worst_ba': float(np.min(bas)), 'worst_sen': float(np.min(sens)),
            'pooled_auroc': float(roc_auc_score(pooled_y, pooled_p)), 'pair_weighted_within_fold_auroc': pair_auc,
            'fold_wins_vs_g1': None}


def complementarity(records, left, right):
    y = np.asarray([int(row['label']) for row in records]); p = np.asarray([float(row[f'{left}_probability']) for row in records]); q = np.asarray([float(row[f'{right}_probability']) for row in records])
    lc = (p >= .5) == y; rc = (q >= .5) == y
    return {'left': left, 'right': right, 'n': len(y),
            'pearson': float(pearsonr(p, q).statistic) if np.std(p) and np.std(q) else None,
            'spearman': float(spearmanr(p, q).statistic) if np.std(p) and np.std(q) else None,
            'left_only_correct': int((lc & ~rc).sum()), 'right_only_correct': int((~lc & rc).sum()),
            'both_correct': int((lc & rc).sum()), 'both_wrong': int((~lc & ~rc).sum()),
            'disagreement': int((p >= .5).astype(int).sum() if False else ((p >= .5) != (q >= .5)).sum())}


def fusion_changes(records, candidate, baseline='G1'):
    y = np.asarray([int(row['label']) for row in records]); p = np.asarray([float(row[f'{candidate}_probability']) for row in records]); q = np.asarray([float(row[f'{baseline}_probability']) for row in records])
    cc = (p >= .5) == y; bc = (q >= .5) == y
    bp, cp = q >= .5, p >= .5
    positive = y == 1; negative = y == 0
    return {'candidate': candidate, 'baseline': baseline,
            'global_wrong_fusion_correct': int((~bc & cc).sum()),
            'global_correct_fusion_wrong': int((bc & ~cc).sum()),
            'net_corrected': int((~bc & cc).sum() - (bc & ~cc).sum()),
            'both_correct': int((bc & cc).sum()), 'both_wrong': int((~bc & ~cc).sum()),
            'positive': {'corrected_false_negative': int((positive & ~bc & cc).sum()),
                         'new_false_negative': int((positive & bc & ~cc).sum())},
            'negative': {'corrected_false_positive': int((negative & ~bc & cc).sum()),
                         'new_false_positive': int((negative & bc & ~cc).sum())}}


def bootstrap_pair(y, p, q, draws=2000, seed=240615):
    rng = np.random.default_rng(seed)
    n = len(y); values = []
    for _ in range(draws):
        ix = rng.integers(0, n, n)
        if len(np.unique(y[ix])) < 2:
            continue
        left = metric(y[ix], p[ix]); right = metric(y[ix], q[ix])
        values.append([left['auroc'] - right['auroc'], left['acc'] - right['acc'], left['ba'] - right['ba'],
                       left['sen'] - right['sen'], left['spe'] - right['spe'], left['brier'] - right['brier'],
                       left['logloss'] - right['logloss']])
    array = np.asarray(values)
    return {'draws_requested': draws, 'draws_used': len(array), 'seed': seed,
            'metrics': {name: {'point': float(metric(y, p)[name] - metric(y, q)[name]),
                               'ci95_percentile': [float(np.percentile(array[:, i], 2.5)), float(np.percentile(array[:, i], 97.5))]}
                        for i, name in enumerate(('auroc', 'acc', 'ba', 'sen', 'spe', 'brier', 'logloss'))}}


def paired_stats(records, candidate, baseline='G1'):
    y = np.asarray([int(row['label']) for row in records]); p = np.asarray([float(row[f'{candidate}_probability']) for row in records]); q = np.asarray([float(row[f'{baseline}_probability']) for row in records])
    p_correct = (p >= .5) == y; q_correct = (q >= .5) == y
    left_only = int((p_correct & ~q_correct).sum())
    right_only = int((~p_correct & q_correct).sum())
    b = binomtest(left_only, left_only + right_only, alternative='two-sided') if left_only + right_only else None
    return {'candidate': candidate, 'baseline': baseline, 'bootstrap': bootstrap_pair(y, p, q),
            'mcnemar_exact_p': float(b.pvalue) if b is not None else 1.0, 'candidate_only_correct': left_only,
            'baseline_only_correct': right_only,
            'both_correct': int((p_correct & q_correct).sum()), 'both_incorrect': int((~p_correct & ~q_correct).sum())}


def main():
    audit = read_json(RESULTS / 'audit.json')
    if audit['status'] != 'PASS' or audit['new_Test80_access']:
        raise ValueError('E16 audit must pass and new_Test80 must remain isolated')
    system_c_oof = make_system_c_oof()
    r1_oof = local_oof(E15 / 'runs/OOF/G1/oof_predictions.csv', 'r1_probability')
    r3_oof = local_oof(E15 / 'runs/OOF/G3/oof_predictions.csv', 'r3_probability')
    r4_oof = local_oof(E14 / 'runs/OOF/G4/oof_predictions.csv', 'r4_probability')
    oof = merge_clean(system_c_oof, r1_oof, r3_oof, r4_oof, 'OOF')
    system_c_val = make_system_c_val()
    r1_val = local_val(E15 / 'runs', 'r1_probability') if False else local_val(E15 / 'runs/G1', 'r1_probability')
    r3_val = local_val(E15 / 'runs/G3', 'r3_probability')
    r4_val = local_val(E14 / 'runs/G4', 'r4_probability')
    val = merge_clean(system_c_val, r1_val, r3_val, r4_val, 'Val40')
    for name, records in (('oof', oof), ('val', val)):
        write_csv(OUT / f'{name}_predictions.csv', records)

    groups = ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']
    metrics = {}
    stability = {}
    high_conf = {}
    work = {}
    for name, records in (('OOF', oof), ('Val40', val)):
        metrics[name] = {}
        high_conf[name] = {}
        work[name] = {}
        for group in groups:
            y = np.asarray([int(row['label']) for row in records]); p = np.asarray([float(row[f'{group}_probability']) for row in records])
            current = metric(y, p); current['internal_score'] = internal_score(current)
            metrics[name][group] = current
            high_conf[name][group] = high_confidence(y, p)
            work[name][group] = work_points(y, p)
            if name == 'OOF':
                stability[group] = fold_stability(records, group)
        if name == 'OOF':
            for group in groups[1:]:
                stability[group]['fold_wins_vs_g1'] = sum(
                    stability[group]['folds'][str(f)]['auroc'] > stability['G1']['folds'][str(f)]['auroc']
                    for f in range(1, 6))

    complement = {'OOF': [complementarity(oof, 'G1', name) for name in ('G2', 'G3', 'G4', 'G5')],
                  'Val40': [complementarity(val, 'G1', name) for name in ('G2', 'G3', 'G4', 'G5')]}
    fusion = {'OOF': [fusion_changes(oof, name) for name in groups[1:]],
              'Val40': [fusion_changes(val, name) for name in groups[1:]]}
    g6 = {}
    for name, records in (('OOF', oof), ('Val40', val)):
        shifts = np.asarray([abs(float(row['g6_correction'])) for row in records])
        signed = np.asarray([float(row['g6_correction']) for row in records])
        g6[name] = {'mean_abs_probability_shift': float(np.mean(shifts)),
                    'quantiles_p50_p90_p95_max': [float(x) for x in np.percentile(shifts, [50, 90, 95, 100])],
                    'positive_correction_n': int((signed > 0).sum()), 'negative_correction_n': int((signed < 0).sum()),
                    'zero_correction_n': int((signed == 0).sum()),
                    'triggered_limit_n': int(sum(int(row['g6_correction_clipped']) for row in records)),
                    'max_abs_correction': float(np.max(shifts)), 'bound_verified': bool(np.all(shifts <= .15 + 1e-12)),
                    'changes_vs_g1': fusion_changes(records, 'G6'), 'changes_vs_g3': fusion_changes(records, 'G6', 'G3')}

    paired = {'OOF': [paired_stats(oof, group) for group in groups[1:]],
              'Val40': [paired_stats(val, group) for group in groups[1:]]}
    output_metrics = {'status': 'COMPLETE', 'scope': 'fixed E16 clean evaluation', 'at': datetime.now().astimezone().isoformat(timespec='seconds'),
                      'groups': groups, 'OOF': metrics['OOF'], 'Val40': metrics['Val40'],
                      'historical_references': {'E14_G1': read_json(E14/'results/oof_metrics.json')['groups']['G1']['ensemble'],
                                                'E14_G4': read_json(E14/'results/oof_metrics.json')['groups']['G4']['ensemble'],
                                                'E15_G1': read_json(E15/'results/oof_metrics.json')['groups']['G1']['ensemble'],
                                                'E15_G3': read_json(E15/'results/oof_metrics.json')['groups']['G3']['ensemble'],
                                                'E15_G5': read_json(E15/'results/oof_metrics.json')['groups']['G5']['ensemble']},
                      'new_Test80_access': False, 'old_Test200_access': False}
    atomic_json(RESULTS/'oof_metrics.json', {'status':'COMPLETE','scope':'CLASSIFIER_LEVEL_OOF_WITH_FIXED_GENERATOR','groups':metrics['OOF'],'historical_references':output_metrics['historical_references'],'new_Test80_access':False})
    atomic_json(RESULTS/'val_metrics.json', {'status':'COMPLETE','cohort':'Val40','groups':metrics['Val40'],'new_Test80_access':False})
    atomic_json(RESULTS/'fold_stability.json', {'status':'COMPLETE','groups':stability,'new_Test80_access':False})
    atomic_json(RESULTS/'complementarity.json', {'status':'COMPLETE','pairs':complement,'fusion_changes':fusion,'g6':g6,'high_confidence':high_conf,'work_points':work,'new_Test80_access':False})
    atomic_json(RESULTS/'paired_statistics.json', {'status':'COMPLETE','bootstrap_draws':2000,'pairs':paired,'new_Test80_access':False})
    atomic_json(RESULTS/'ensemble_audit.json', {'status':'PASS','OOF_n':len(oof),'Val40_n':len(val),'OOF_case_ids_sha256':sha(OUT/'oof_predictions.csv'),'Val40_case_ids_sha256':sha(OUT/'val_predictions.csv'),'formula_config_sha256':sha(E16/'configs/protocol.json'),'new_Test80_access':False})
    state = read_json(E16/'run_state.json');state.update({'stage':'CLEAN_OOF_VAL_FUSION_COMPLETE','updated_at':output_metrics['at'],'oof_metrics_sha256':sha(RESULTS/'oof_metrics.json'),'val_metrics_sha256':sha(RESULTS/'val_metrics.json')});atomic_json(E16/'run_state.json',state)
    print(json.dumps({'status':'COMPLETE','OOF_n':len(oof),'Val40_n':len(val),'OOF':metrics['OOF'],'Val40':metrics['Val40']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
