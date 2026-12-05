"""Fold frozen case probabilities together, run paired analyses and seal Val40 selection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr

from audit import OLD_EVAL
from data import DEV_AUDIT, OLD_AUDIT
from prediction import measure
from settings import E10, E11, E12, PROTOCOL, ROOT, SYSTEM_C, atomic_csv, atomic_json, now, read_json, sha256

SEEDS = (503, 1208)
GROUPS = tuple(f'G{i}' for i in range(1, 7))
SUITE = ('auroc', 'acc', 'sen', 'spe', 'f1', 'auprc', 'brier', 'logloss', 'ece')


def read_predictions(path, cases):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        rows = {}
        for line in csv.DictReader(stream):
            case = line['case_id']
            label, probability = int(line['label']), float(line['probability'])
            if case in rows or case not in cases or label != cases[case]['row']['label']:
                raise ValueError(f'case or label mismatch in {path}')
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f'invalid patient probability in {path}')
            rows[case] = line
    if set(rows) != set(cases):
        raise ValueError(f'incomplete patient cohort in {path}')
    return [rows[case] for case in sorted(cases)]


def as_rows(cases, p):
    return [{'case_id': case, 'label': row['row']['label'], 'probability': float(value),
             'predicted_label_0_5': int(value >= .5)}
            for (case, row), value in zip(sorted(cases.items()), p)]


def arr(rows, key='probability'):
    return np.array([float(row[key]) for row in rows], dtype=np.float64)


def provider(v):
    normalized = v.split('] ', 1)[-1].upper()
    return next((name for name in ('Philips', 'Siemens', 'GE', 'Toshiba') if normalized.startswith(name.upper())), 'Other')


def thickness(z):
    return '<=1 mm' if z <= 1 else '(1,2] mm' if z <= 2 else '>2 mm'


def baseline(split, cases):
    base = E10 / 'results/G2_V5_ensemble' / f'{split}_predictions.csv'
    official = read_predictions(base, cases)
    sources = {'System C': {'path': str(base), 'sha256': sha256(base), 'config': str(SYSTEM_C)}}
    seeds = []
    for seed in (503, 1208, 2026):
        file = E10 / f'results/G2_V5_seed{seed}/{split}_predictions.csv'
        rows = read_predictions(file, cases)
        p = arr(rows)
        if not np.allclose(p, arr(official, f'seed{seed}_probability'), rtol=0, atol=1e-12):
            raise ValueError('published System C membership differs')
        seeds.append(p)
    ensemble = np.mean(seeds, axis=0)
    if not np.allclose(ensemble, arr(official), rtol=0, atol=1e-12):
        raise ValueError('System C raw probability mean differs')
    group = {'System C': arr(official)}
    publication = E11 / 'results/diagnosis/summary.json'
    declared = read_json(publication)['provenance']
    for seed in SEEDS:
        file = E11 / f'runs/G2-C/seed{seed}/{split}_V5.csv'
        frozen = declared[f'G2-C-{seed}']
        checkpoint = file.with_name('best.pt')
        prediction_sha, weight_sha = sha256(file), sha256(checkpoint)
        if (frozen['checkpoint'] != str(checkpoint) or frozen['sha256'] != weight_sha
                or frozen[f'{split}_predictions_sha256'] != prediction_sha):
            raise ValueError(f'E11 G2-C seed {seed} differs from its frozen V5 publication')
        group[f'E11 G2-C {seed}'] = arr(read_predictions(file, cases))
        sources[f'E11 G2-C {seed}'] = {'path': str(file), 'sha256': prediction_sha,
                                      'checkpoint': str(checkpoint), 'checkpoint_sha256': weight_sha,
                                      'publication': str(publication), 'domain': 'V5'}
    return group, sources


def patient_draws(labels, seed, draws):
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, len(labels)), dtype=np.int32)
    class_mask = labels == 1
    index, rejected = 0, 0
    while index < draws:
        w = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        if w[class_mask].any() and w[~class_mask].any():
            weights[index] = w
            index += 1
        else:
            rejected += 1
    return weights, rejected


def cluster_draws(labels, hospitals, seed, draws):
    clusters, index = np.unique(hospitals, return_inverse=True)
    if len(clusters) == 1:
        return np.ones((draws, len(labels)), dtype=np.int32), 0, clusters.tolist()
    rng = np.random.default_rng(seed)
    out = np.empty((draws, len(labels)), dtype=np.int32)
    seen, rejected = 0, 0
    while seen < draws:
        cluster_counts = np.bincount(rng.integers(0, len(clusters), len(clusters)), minlength=len(clusters))
        member_weights = cluster_counts[index]
        if member_weights[labels == 1].sum() and member_weights[labels == 0].sum():
            out[seen] = member_weights
            seen += 1
        else:
            rejected += 1
    return out, rejected, clusters.tolist()


def weighted_auc(y, p, weights):
    order = np.argsort(p)
    tied = np.r_[0, np.flatnonzero(np.diff(p[order]) != 0) + 1]
    ordered = weights[:, order]
    pos = np.add.reduceat(ordered * y[order], tied, axis=1)
    neg = np.add.reduceat(ordered * (1 - y[order]), tied, axis=1)
    return ((np.cumsum(neg, axis=1) - .5 * neg) * pos).sum(1) / (pos.sum(1) * neg.sum(1))


def bounded_loss(y, p):
    p = p.clip(np.finfo(np.float64).eps, 1. - np.finfo(np.float64).eps)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def intervals(y, candidate, system_c, weights, compute_ci=True):
    if not compute_ci:
        return {'auroc': None, 'brier': None, 'logloss': None}
    auc_diff = weighted_auc(y, candidate, weights) - weighted_auc(y, system_c, weights)
    sample_size = weights.sum(1)
    brier_diff = (weights @ ((candidate - y)**2 - (system_c - y)**2)) / sample_size
    loss_diff = (weights @ (bounded_loss(y, candidate) - bounded_loss(y, system_c))) / sample_size
    return {name: np.quantile(values, [.025, .975]).tolist()
            for name, values in (('auroc', auc_diff), ('brier', brier_diff), ('logloss', loss_diff))}


def correlations(p, q):
    if np.ptp(p) == 0 or np.ptp(q) == 0:
        return {'pearson': None, 'spearman': None}
    return {'pearson': float(pearsonr(p, q).statistic), 'spearman': float(spearmanr(p, q).statistic)}


def pairing(group, cases, protocol):
    ids = np.array(sorted(cases))
    y = np.array([cases[i]['row']['label'] for i in ids])
    hospitals = [cases[i]['row']['hospital'] for i in ids]
    spec = protocol['bootstrap']
    draws = spec['draws']
    ordinary, ordinary_rejected = patient_draws(y, spec['seed'], draws)
    grouped, cluster_rejected, names = cluster_draws(y, hospitals, spec['seed'] + 1, draws)
    q = group['System C']
    q_result = measure(as_rows(cases, q))
    c_q = (q >= .5) == y
    record = {}
    for name, p in group.items():
        if name == 'System C':
            continue
        c_p = (p >= .5) == y
        only = int((c_p & ~c_q).sum())
        baseline_only = int((c_q & ~c_p).sum())
        both_wrong = ~c_p & ~c_q
        measures = measure(as_rows(cases, p))
        record[name] = {
            'n': len(y), 'positive': int(y.sum()), 'negative': int((1 - y).sum()),
            'point_difference_candidate_minus_System_C': {k: measures[k] - q_result[k] for k in SUITE},
            'patient_bootstrap_95pct': intervals(y, p, q, ordinary),
            'hospital_cluster_bootstrap_95pct': intervals(y, p, q, grouped, len(names) > 1),
            'mcnemar_exact_p': float(binomtest(only, only + baseline_only, .5).pvalue) if only + baseline_only else 1.,
            'correctness': {'candidate_only': only, 'System_C_only': baseline_only,
                            'joint_correct': int((c_p & c_q).sum()), 'joint_error': int(both_wrong.sum())},
            'case_ids': {'candidate_only_correct': ids[c_p & ~c_q].tolist(),
                         'System_C_only_correct': ids[c_q & ~c_p].tolist(), 'joint_error': ids[both_wrong].tolist()},
            'probability_correlation': correlations(p, q),
        }
    return {'bootstrap': {'resamples_each': draws, 'patient_rejected_single_class': ordinary_rejected,
                         'hospital_rejected_single_class': cluster_rejected, 'hospital_count': len(names),
                         'hospital_names': names, 'hospital_members': {h: hospitals.count(h) for h in names},
                         'cluster_interval_estimable': len(names) > 1,
                         'limitation': ('Val40 has one hospital; 2000 cluster draws repeat the same patients.'
                                        if len(names) == 1 else 'Hospital count is limited; intervals are descriptive.')},
            'vs_System_C': record}


def subgroups(group, cases):
    subsets = defaultdict(list)
    for i, case in enumerate(sorted(cases)):
        row = cases[case]['row']
        for dimension, name in (('equipment', provider(row['equipment'])), ('hospital', row['hospital']),
                                ('spacing', thickness(row['spacing_z']))):
            subsets[dimension, name].append(i)
    for provider_name in ('Philips', 'Siemens', 'GE', 'Toshiba', 'Other'):
        subsets.setdefault(('equipment', provider_name), [])
    for by_spacing in ('<=1 mm', '(1,2] mm', '>2 mm'):
        subsets.setdefault(('spacing', by_spacing), [])
    rows = list(sorted(cases.items()))
    results = defaultdict(dict)
    for (dimension, name), indices in sorted(subsets.items()):
        members = dict(rows[i] for i in indices)
        y = [r['row']['label'] for r in members.values()]
        result = {model: measure(as_rows(members, p[indices])) for model, p in group.items()} if indices else {}
        results[dimension][name] = {'n': len(members), 'positive': sum(y), 'negative': len(y) - sum(y),
                                    'metrics': result}
    return results


def mechanism_measures(clean, alternatives, cases):
    reference = measure(as_rows(cases, clean))
    out = {}
    for name, p in alternatives.items():
        metrics = measure(as_rows(cases, p))
        shift = np.abs(p - clean)
        out[name] = {'metrics': metrics, 'delta_auroc_vs_full': metrics['auroc'] - reference['auroc'],
                     'delta_logloss_vs_full': metrics['logloss'] - reference['logloss'],
                     'mean_abs_probability_shift': float(shift.mean()), 'p95_abs_probability_shift': float(np.quantile(shift, .95)),
                     'class_flips': int(((p >= .5) != (clean >= .5)).sum())}
    return out


def collect(split, cases):
    group, provenance = baseline(split, cases)
    mechanisms = {}
    official = {}
    for name in GROUPS:
        main_dir = ROOT / 'runs' / name
        members, mcomponents = [], []
        for seed in SEEDS:
            folder = main_dir / f'seed{seed}'
            prefix = 'val' if split == 'val' else 'old_test'
            path = folder / f'{prefix}_predictions.csv'
            train = folder / 'training.json'
            verification = folder / 'checkpoint_verification.json'
            if not path.is_file() or not train.is_file() or read_json(train)['status'] != 'COMPLETE':
                continue
            if not verification.is_file() or read_json(verification)['status'] != 'PASS':
                raise ValueError(f'formal seed lacks strict independent validation: {folder}')
            key = f'{name} seed{seed}'
            probability = arr(read_predictions(path, cases))
            g = read_json(train)
            official[f'{name}/seed{seed}'] = g['weight_sha256']
            members.append(probability)
            group[key] = probability
            provenance[key] = {'predictions': str(path), 'predictions_sha256': sha256(path),
                               'weight_sha256': g['weight_sha256'], 'training_step': 600}
            if split == 'val':
                related = read_predictions(folder / 'val_mechanism_predictions.csv', cases)
                specs = [k for k in related[0] if k.startswith(('mask_', 'stress_'))]
                values = {k: arr(related, k) for k in specs}
                mcomponents.append(values)
                mechanisms[key] = mechanism_measures(probability, values, cases)
        if len(members) == 2:
            average = np.mean(members, axis=0)
            group[name] = average
            atomic_csv(main_dir / f'{prefix}_predictions.csv', as_rows(cases, average))
            provenance[name] = {'combination': 'equal probabilities', 'seeds': list(SEEDS)}
            if split == 'val':
                paired = {k: (mcomponents[0][k] + mcomponents[1][k]) / 2 for k in mcomponents[0]}
                mechanisms[name] = mechanism_measures(average, paired, cases)
    return group, provenance, mechanisms, official


def ranking(metrics, mechanism, spec):
    base = metrics['System C']
    results = {}
    for key in GROUPS[1:]:
        if key not in metrics:
            continue
        m = metrics[key]
        compatible = {'auroc': m['auroc'] - base['auroc'] >= spec['min_delta_auroc'] - 1e-12,
                      'acc': m['acc'] - base['acc'] >= spec['min_delta_acc'] - 1e-12,
                      'sen': m['sen'] - base['sen'] >= spec['min_delta_sen'] - 1e-12,
                      'spe': m['spe'] - base['spe'] >= spec['min_delta_spe'] - 1e-12,
                      'brier': m['brier'] - base['brier'] <= spec['max_delta_brier'] + 1e-12,
                      'logloss': m['logloss'] - base['logloss'] <= spec['max_delta_logloss'] + 1e-12}
        improves = [branch[5:] for branch, v in mechanism[key].items() if branch.startswith('mask_')
                    and (v['delta_auroc_vs_full'] < -1e-12 or v['delta_logloss_vs_full'] > 1e-12)]
        results[key] = {'val40_checks': compatible, 'contributing_local_branches': improves,
                        'val40_eligible': all(compatible.values()) and bool(improves)}
    sort_key = lambda group: (-metrics[group]['auroc'], -metrics[group]['acc'], metrics[group]['logloss'], group)
    preference = sorted(results, key=sort_key)
    eligible = [g for g in preference if results[g]['val40_eligible']]
    all_new = sorted([g for g in GROUPS if g in metrics], key=sort_key)
    return {'val40_group_order': all_new, 'eligible_local_groups': eligible, 'checks': results,
            'preferred_challenger': eligible[0] if eligible else None,
            'acceptance_challenger': eligible[0] if eligible else preference[0] if preference else None,
            'default': 'System C', 'ranking_inputs': 'Val40 and Val40 mechanism ablation exclusively'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    args = parser.parse_args()
    split = args.split
    current = read_json(DEV_AUDIT if split == 'val' else OLD_AUDIT)
    if current['status'] != 'PASS':
        raise ValueError('cohort audit is not complete')
    if split == 'test' and read_json(OLD_EVAL)['protocol_sha256'] != sha256(PROTOCOL):
        raise ValueError('historical analysis requires immutable Val40-only freeze')
    cases = current['splits'][split]['cases']
    protocol = read_json(PROTOCOL)
    groups, sources, mechanisms, official = collect(split, cases)
    metrics = {name: measure(as_rows(cases, p)) for name, p in groups.items()}
    prefix = 'val' if split == 'val' else 'old_test'
    for name in GROUPS:
        if name in metrics:
            atomic_json(ROOT / f'runs/{name}/{prefix}_metrics.json',
                        {'status': 'COMPLETE', 'metrics': metrics[name], 'combination': 'equal seed probability mean',
                         'seeds': list(SEEDS), 'training_step': 600})
    path = ROOT / f'results/{prefix}_metrics.json'
    atomic_json(path, {'cohort': current['splits'][split]['name'], 'threshold': .5,
                      'calibration': 'none', 'metrics': metrics, 'provenance': sources})
    pair = pairing(groups, cases, protocol)
    atomic_json(ROOT / f'results/{prefix}_paired_statistics.json', pair)
    atomic_json(ROOT / f'results/{prefix}_subgroups.json',
                {'interpretation': 'Descriptive. Hospital, equipment and spacing can be associated.', 'strata': subgroups(groups, cases)})
    if split == 'val':
        atomic_json(ROOT / 'results/val_mechanisms.json', {'split': 'Val40', 'fixed_model_mechanisms': mechanisms})
        selection = ranking(metrics, mechanisms, protocol['val_selection'])
        atomic_json(ROOT / 'results/val_selection.json', selection)
        atomic_json(OLD_EVAL, {'frozen_at': now(), 'protocol_sha256': sha256(PROTOCOL),
                    'val_metrics_sha256': sha256(path), 'val_selection_sha256': sha256(ROOT / 'results/val_selection.json'),
                    'evaluable_seeds': official, 'selection_sha256': sha256(ROOT / 'results/val_selection.json'),
                    'historical_data_role': 'descriptive comparison only; never read by selection',
                    'threshold': .5, 'combination': 'equal probabilities', 'calibration': 'none'})
    else:
        atomic_json(ROOT / 'results/paired_statistics.json', {
            'val': read_json(ROOT / 'results/val_paired_statistics.json'), 'old_test': pair})
    print(split, 'metrics and paired comparisons frozen for', len(groups), 'systems', flush=True)


if __name__ == '__main__':
    main()
