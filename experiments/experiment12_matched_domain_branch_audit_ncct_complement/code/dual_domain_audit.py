"""Verify fixed, patient-aligned predictions and audit matching and mixed domains."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import binomtest, pearsonr, rankdata, spearmanr

from classification_metrics import metrics, score
from common import E10, E11, PROJECT, ROOT, atomic_json, cases, read_json, write_csv
from runtime import EXPECTED, LINEAGES, VERSION, audit_path, audited, checked_weights, identity, json_digest, now
from runtime import sha256

RESULTS = ROOT / 'results'
RUNS = ROOT / 'runs'
E11_RUNS = E11 / 'runs'
E11_PUBLISHED = E11 / 'results/diagnosis/summary.json'
BRANCHES = (('G2-C', 503, 'V5'), ('G2-C', 503, 'G3-A'), ('G2-C', 1208, 'V5'),
            ('G2-C', 1208, 'G3-A'), ('G2-D', 503, 'V5'), ('G2-D', 503, 'G3-A'))
SEEDS = (503, 1208, 2026)
GROUPS = {
    'E12-G1': (0,), 'E12-G2': (1,), 'E12-G3': (0, 1), 'E12-G4': (2,),
    'E12-G5': (3,), 'E12-G6': (2, 3), 'E12-G7': (0, 1, 2, 3), 'E12-G8': (4, 5),
}
METRICS = ('auroc', 'auprc', 'acc', 'sen', 'spe', 'f1', 'brier', 'logloss', 'ece')


def reference(split):
    return [(row['id'], int(row['label'])) for row in cases(split)]


def file_record(path):
    return identity(path, sha256(path))


def load_prediction(path, split, name):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    original_ids = [row['case_id'] for row in rows]
    indexed = {row['case_id']: row for row in rows}
    expected = reference(split)
    if len(indexed) != len(rows) or set(indexed) != {case for case, _ in expected}:
        raise ValueError(f'missing, duplicate, or unexpected IDs in {path}')
    rows = [indexed[case] for case, _ in expected]
    ids = [row['case_id'] for row in rows]
    y = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    if not np.array_equal(y, [label for _, label in expected]):
        raise ValueError(f'canonical case label mismatch in {path}')
    p = np.asarray([float(row['probability']) for row in rows], dtype=np.float64)
    z = np.asarray([float(row['logit']) for row in rows], dtype=np.float64)
    if not np.isfinite(z).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f'invalid score or logit in {path}')
    max_error = float(np.abs(expit(z) - p).max())
    if max_error > 1e-12:
        raise ValueError(f'sigmoid(logit) differs by {max_error:g} in {path}')
    if 'predicted_label_0_5' in rows[0] and not np.array_equal(
            [int(row['predicted_label_0_5']) for row in rows], p >= .5):
        raise ValueError(f'fixed-threshold class mismatch in {path}')
    return {'name': name, 'members': [name], 'ids': ids, 'labels': y, 'probabilities': p, 'logits': z,
            'file': {**file_record(path), 'n': len(ids), 'original_order_matches': original_ids == ids,
                     'sigmoid_max_abs_error': max_error}, 'rows': rows}


def average(name, members):
    p = np.mean([member['probabilities'] for member in members], axis=0)
    epsilon = np.finfo(np.float64).eps
    return {'name': name, 'members': [member['name'] for member in members], 'ids': members[0]['ids'],
            'labels': members[0]['labels'], 'probabilities': p, 'logits': logit(p.clip(epsilon, 1 - epsilon))}


def record(pred):
    y = pred['labels']
    value = metrics(y, pred['probabilities'])
    return {**value, 'positives': int(y.sum()), 'negatives': int(len(y) - y.sum()),
            'score': score(value), 'members': pred['members']}


def difference(left, right):
    p, q = left['probabilities'], right['probabilities']
    y = left['labels']
    ids = np.asarray(left['ids'])
    lc, rc = (p >= .5) == y, (q >= .5) == y
    a, b = int((lc & ~rc).sum()), int((~lc & rc).sum())
    return {
        'n': len(ids), 'mean_probability_difference': float((p - q).mean()),
        'mean_abs_probability_difference': float(np.abs(p - q).mean()),
        'prediction_conflicts': a + b, 'both_correct': int((lc & rc).sum()),
        'both_wrong': int((~lc & ~rc).sum()), 'left_only_correct': a, 'right_only_correct': b,
        'probability_pearson': float(pearsonr(p, q).statistic),
        'probability_spearman': float(spearmanr(p, q).statistic),
        'logit_pearson': float(pearsonr(left['logits'], right['logits']).statistic),
        'logit_spearman': float(spearmanr(left['logits'], right['logits']).statistic),
        'case_ids': {'left_only_correct': ids[lc & ~rc].tolist(), 'right_only_correct': ids[~lc & rc].tolist(),
                     'both_wrong': ids[~lc & ~rc].tolist()},
        'mcnemar_exact_p': float(binomtest(a, a + b, .5).pvalue) if a + b else 1.,
    }


def bootstrap_indices(y, draws=2000):
    rng = np.random.default_rng(20261205)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    stratified = np.concatenate((rng.choice(pos, (draws, len(pos))), rng.choice(neg, (draws, len(neg)))), axis=1)
    iid = rng.integers(len(y), size=(draws, len(y)))
    degenerate = np.ptp(y[iid], axis=1) == 0
    while degenerate.any():
        iid[degenerate] = rng.integers(len(y), size=(int(degenerate.sum()), len(y)))
        degenerate = np.ptp(y[iid], axis=1) == 0
    return stratified, iid


def bootstrap_estimates(prediction, indices):
    stratified, iid = indices
    y = prediction['labels'][iid]
    p = prediction['probabilities'][iid]
    npos, nneg = y.sum(axis=1), y.shape[1] - y.sum(axis=1)
    tp = ((p >= .5) & (y == 1)).sum(axis=1)
    tn = ((p < .5) & (y == 0)).sum(axis=1)
    acc, sen, spe = (tp + tn) / y.shape[1], tp / npos, tn / nneg
    f1 = 2 * tp / (tp + npos + nneg - tn)
    ranks = rankdata(prediction['probabilities'][stratified], axis=1, method='average')
    positives = int(prediction['labels'].sum())
    auc = (ranks[:, :positives].sum(axis=1) - positives * (positives + 1) / 2) / (
        positives * (y.shape[1] - positives))
    iid_ranks = rankdata(p, axis=1, method='average')
    iid_auc = ((iid_ranks * y).sum(axis=1) - npos * (npos + 1) / 2) / (npos * nneg)
    ordering = np.argsort(-p, axis=1, kind='stable')
    sorted_y = np.take_along_axis(y, ordering, axis=1)
    sorted_p = np.take_along_axis(p, ordering, axis=1)
    positions = np.arange(1, y.shape[1] + 1)
    # Tied probabilities use the same precision as the end of their tied group.
    last = np.column_stack((sorted_p[:, :-1] != sorted_p[:, 1:], np.ones(len(p), dtype=bool)))
    ends = np.minimum.accumulate(np.where(last, positions, y.shape[1])[:, ::-1], axis=1)[:, ::-1]
    precision = np.take_along_axis(sorted_y.cumsum(axis=1), ends - 1, axis=1) / ends
    ap = (precision * sorted_y).sum(axis=1) / npos
    epsilon = np.finfo(np.float64).eps
    bounded = p.clip(epsilon, 1 - epsilon)
    logloss = -(y * np.log(bounded) + (1 - y) * np.log1p(-bounded)).mean(axis=1)
    bins = np.minimum(9, (10 * p).astype(int))
    ece = sum(np.abs(np.where(bins == i, p - y, 0).mean(axis=1)) for i in range(10))
    return {'auroc': auc, 'auprc': ap, 'acc': acc, 'sen': sen, 'spe': spe, 'f1': f1,
            'brier': np.square(y - p).mean(axis=1), 'logloss': logloss, 'ece': ece,
            'score': .60 * iid_auc + .15 * acc + .15 * f1 + .10 * np.minimum(sen, spe)}


def paired(left, right, estimates):
    a, b = record(left), record(right)
    intervals = {}
    for key, values in estimates[left['name']].items():
        delta = values - estimates[right['name']][key]
        lower, upper = np.quantile(delta, [.025, .975])
        intervals[key] = {'delta': a[key] - b[key], 'lower_95': float(lower), 'upper_95': float(upper),
                          'draws': len(delta)}
    error = difference(left, right)
    return {'bootstrap_95_ci': intervals,
            'mcnemar': {'candidate_only_correct': error['left_only_correct'],
                        'baseline_only_correct': error['right_only_correct'],
                        'discordant_pairs': error['prediction_conflicts'],
                        'exact_two_sided_p': error['mcnemar_exact_p']},
            'error_complementarity': error}


def run_prediction(split, arm, seed, domain, root):
    run = root / arm / f'seed{seed}'
    path = run / f'{split}_{domain}.csv'
    if not path.is_file() and root == E11_RUNS:
        path = RUNS / 'branch_predictions' / arm / f'seed{seed}' / path.name
    prediction = load_prediction(path, split, f'{arm}-{seed}-{domain}')
    summary_file = run / ('training.json' if split == 'val' else 'test_metrics.json')
    summary = read_json(summary_file)
    if summary['status'] != 'COMPLETE':
        raise ValueError(f'incomplete source result {summary_file}')
    historical = summary['best']['metrics'][domain] if split == 'val' else summary['metrics'][domain]
    actual = record(prediction)
    if not all(np.isclose(actual[key], historical[key], atol=1e-12, rtol=0) for key in METRICS):
        raise ValueError(f'prediction values disagree with the formal metrics {summary_file}')
    prediction['file']['metric_reference'] = file_record(summary_file)
    if root == E11_RUNS:
        publication = read_json(E11_PUBLISHED)['provenance'].get(f'{arm}-{seed}')
        if publication is None:
            raise ValueError(f'no formal model provenance for {arm}/{seed}')
        primary = read_json(run / 'config.json')['allowed_inference_domains'][0]
        historical_digest = publication[f'{split}_predictions_sha256'] if domain == primary else None
        if historical_digest is not None and prediction['file']['sha256'] != historical_digest:
            raise ValueError(f'prediction SHA256 differs from the E11 publication: {path}')
        prediction['file'].update(historical_sha256=historical_digest, publication=file_record(E11_PUBLISHED))
    return prediction


def system_c(split):
    ensemble = load_prediction(E10 / 'results/G2_V5_ensemble' / f'{split}_predictions.csv', split, 'System C')
    members = [load_prediction(E10 / f'results/G2_V5_seed{seed}/{split}_predictions.csv', split, f'E10-{seed}')
               for seed in SEEDS]
    for seed, member in zip(SEEDS, members):
        if (not np.array_equal(member['logits'], [float(r[f'seed{seed}_logit']) for r in ensemble['rows']])
                or not np.allclose(member['probabilities'],
                                   [float(r[f'seed{seed}_probability']) for r in ensemble['rows']],
                                   atol=1e-12, rtol=0)):
            raise ValueError(f'System C seed {seed} differs from source predictions')
    combined = average('System C', members)
    if not np.allclose(combined['probabilities'], ensemble['probabilities'], atol=1e-12, rtol=0):
        raise ValueError('System C predictions differ from the raw three-model probability mean')
    combined['file'] = ensemble['file']
    return combined, members


def split_predictions(split):
    branch = [run_prediction(split, arm, seed, domain, E11_RUNS) for arm, seed, domain in BRANCHES]
    seeds_c, members = system_c(split)
    ncct = [run_prediction(split, 'G2-E', seed, 'NCCT', E11_RUNS if seed == 503 else RUNS)
            for seed in (503, 1208)]
    system_a = run_prediction(split, 'G4-match', 503, 'V5-G3A-fusion', E11_RUNS)
    system_a['file']['comparison_probability'] = 'raw at 0.5 as required by E12'
    source = {p['name']: p['file'] for p in (*branch, *ncct, system_a, seeds_c, *members)}
    groups = {}
    for name, indexes in GROUPS.items():
        groups[name] = average(name, [branch[index] for index in indexes])
    groups.update({
        'E12-N1': {**ncct[0], 'name': 'E12-N1'},
        'E12-N2': {**ncct[1], 'name': 'E12-N2'},
        'E12-N3': average('E12-N3', ncct),
        'E12-N4': average('E12-N4', members + ncct),
        'System C': seeds_c, 'System A': {**system_a, 'name': 'System A'},
        'E12-S1': average('E12-S1', [branch[0], branch[2]]),
        'E12-S2': average('E12-S2', [branch[1], branch[3]]),
        'E12-S3': average('E12-S3', members + ncct),
    })
    return groups, branch, source


def audit_manifests():
    weights = checked_weights(('v2', 'v4', 'v5_refiner', 'g1', 'g3a_refiner', 'flexict'))
    manifests = {}
    contents = {}
    for split in ('train', 'val', 'test'):
        for domain in ('NCCT', 'V5', 'G3-A'):
            path = audit_path(split, domain)
            entries = audited(split, domain)
            source = read_json(path)
            if source['physical_protocol'] != VERSION:
                raise ValueError(f'wrong preprocessing protocol: {path}')
            roles = {'NCCT': ('flexict',), 'V5': ('v2', 'v4', 'v5_refiner'),
                     'G3-A': ('g1', 'g3a_refiner')}[domain]
            if source['weights'] != {role: weights[role] for role in roles}:
                raise ValueError(f'wrong generation weights in {path}')
            if any(item['label'] != label or not item['cache'].get('sha256')
                   for case, label in reference(split) for item in (entries[case],)):
                raise ValueError(f'cache labels or content identities missing in {path}')
            if domain != 'NCCT':
                plain = contents[f'{split}/NCCT']
                for case, item in entries.items():
                    if any(item[key] != plain[case][key] for key in ('source', 'bounds', 'label', 'spacing_z')):
                        raise ValueError(f'physical pair mismatch {split}/{domain}/{case}')
                    generated = item.get('generation') or {}
                    if domain == 'G3-A' and generated['generated_view_sha256'] != item['cache']['sha256']:
                        raise ValueError(f'G3-A view hash differs from the corrected native chain in {split}/{case}')
            contents[f'{split}/{domain}'] = entries
            manifests[f'{split}/{domain}'] = {**file_record(path), 'n': len(entries),
                                               'case_manifest_digest': json_digest(entries),
                                               'generator_weights': source['weights']}
    return {'status': 'COMPLETE', 'preprocessing': VERSION,
            'strategy': 'Current cache size and mtime checked against previously SHA256-audited E11 manifests',
            'cohort': file_record(PROJECT / 'selected_cases.csv'), 'cache_manifests': manifests,
            'generation_lineages': LINEAGES, 'weights': weights}


def checkpoint_metadata(runner_audit, lineage):
    results = {}
    for ckpt in runner_audit['checkpoints']:
        arm, seed = ckpt['arm'], ckpt['seed']
        base = E11_RUNS / arm / f'seed{seed}'
        config = base / 'config.json'
        signature = ckpt['signature']
        published = read_json(base / 'test_metrics.json')['checkpoint']
        training = read_json(base / 'training.json')
        if (signature != read_json(config) or signature['train_lineages'] != LINEAGES
                or signature['allowed_inference_domains'] != ['V5', 'G3-A']
                or signature['training_cohort'] != 'Train158' or training['step'] != 800
                or signature['pretrained_sha256'] != EXPECTED['flexict']
                or published['sha256'] != ckpt['sha256'] or published['path'] != ckpt['path']
                or training['status'] != 'COMPLETE'):
            raise ValueError(f'formal branch checkpoint provenance disagrees for {arm}/{seed}')
        for key, digest in signature['cache_manifest_sha256'].items():
            if lineage['cache_manifests'][key]['case_manifest_digest'] != digest:
                raise ValueError(f'{arm}/{seed} training manifest hash differs: {key}')
        results[f'{arm}-{seed}'] = {**ckpt, 'config': file_record(config),
                                     'training_record': file_record(base / 'training.json'),
                                     'test_record': file_record(base / 'test_metrics.json')}
    if set(results) != {'G2-C-503', 'G2-C-1208', 'G2-D-503'}:
        raise ValueError('branch checkpoint audit lacks a required model')
    return results


def analyze(validation_only):
    splits = ('val',) if validation_only else ('val', 'test')
    measures = {}
    statistic = {'status': 'COMPLETE', 'draws': 2000, 'seed': 20261205, 'splits': {},
                 'interval': 'paired percentile 95%', 'auroc_resampling': 'stratified patient paired',
                 'other_metric_resampling': 'patient paired with all Score components recomputed jointly',
                 'hypothesis_tests': 'unadjusted, exploratory'}
    audit = {'status': 'COMPLETE', 'generated_at': now(), 'splits': {}, 'groups': {},
             'cross_domain_averages': 'research only', 'new_test80_accessed': False}
    candidate_files = {}
    for split in splits:
        groups, branches, sources = split_predictions(split)
        measures[split] = {name: record(value) for name, value in groups.items()}
        if validation_only:
            atomic_json(RESULTS / 'val_candidate_metrics.json', measures[split])
            return
        ids, labels = branches[0]['ids'], branches[0]['labels']
        candidate_files[split] = sources
        audit['splits'][split] = {'n': len(ids), 'positives': int(labels.sum()), 'negatives': int(len(labels) - labels.sum()),
                                  'case_ids_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                                  'labels_sha256': hashlib.sha256(labels.tobytes()).hexdigest(),
                                  'branches': {p['name']: {**record(p), 'prediction': p['file']} for p in branches}}
        for name in GROUPS:
            audit['groups'].setdefault(name, {})[split] = measures[split][name]
        for name, left, right in (('E12-G3', 0, 1), ('E12-G6', 2, 3), ('E12-G8', 4, 5)):
            audit['groups'][name][split]['disagreement'] = difference(branches[left], branches[right])
        audit['groups']['E12-G7'][split]['within_seed_disagreement'] = {
            str(seed): difference(branches[i], branches[i + 1]) for seed, i in ((503, 0), (1208, 2))}
        resamples = bootstrap_indices(labels)
        estimates = {p['name']: bootstrap_estimates(p, resamples) for p in [*branches, *groups.values()]}
        comparisons = {name: {'vs_System_C': paired(value, groups['System C'], estimates)}
                       for name, value in groups.items() if name != 'System C'}
        for group, first, second in (('E12-G3', 0, 1), ('E12-G6', 2, 3), ('E12-G8', 4, 5)):
            comparisons[group]['branch_G3-A_minus_V5'] = paired(branches[second], branches[first], estimates)
            for index in (first, second):
                p = branches[index]
                comparisons[group][f'vs_{p["name"]}'] = paired(groups[group], p, estimates)
        for branch in branches[:4]:
            comparisons['E12-G7'][f'vs_{branch["name"]}'] = paired(groups['E12-G7'], branch, estimates)
        comparisons['E12-N3']['seed1208_minus_seed503'] = paired(groups['E12-N2'], groups['E12-N1'], estimates)
        statistic['splits'][split] = comparisons
    lineage = audit_manifests()
    audit['lineage'] = lineage
    for split in splits:
        for p in audit['splits'][split]['branches'].values():
            p['lineage_verified'] = True
    audit['checkpoints'] = checkpoint_metadata(read_json(RESULTS / 'branch_checkpoint_audit.json'), lineage)
    # Comparison metrics in the freeze must remain the plain fixed-threshold metrics.
    for split in splits:
        measures[split] = {key: {name: value for name, value in item.items()
                                 if name not in {'disagreement', 'within_seed_disagreement'}}
                           for key, item in measures[split].items()}
    atomic_json(RESULTS / 'branch_audit.json', audit)
    atomic_json(RESULTS / 'candidate_metrics.json', {
        'status': 'COMPLETE', 'threshold': .5, 'weight_search': False,
        'score_formula': '0.60 AUROC + 0.15 ACC + 0.15 F1 + 0.10 min(SEN,SPE)',
        'old_test_role': 'historical development only', 'splits': measures, 'sources': candidate_files})
    atomic_json(RESULTS / 'paired_statistics.json', statistic)


def verify_checkpoints(device, restore_missing):
    import torch
    from diagnosis import load_model, load_samples, predict

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    records = []
    for arm, seed in dict.fromkeys((arm, seed) for arm, seed, _ in BRANCHES):
        folder = E11_RUNS / arm / f'seed{seed}'
        best = folder / 'best.pt'
        config = read_json(folder / 'config.json')
        model, signature = load_model(best, device, expected=config)
        reused = []
        restored = []
        for split in ('val', 'test'):
            missing = [domain for domain in ('V5', 'G3-A') if not (folder / f'{split}_{domain}.csv').is_file()]
            reused.extend(f'{split}/{domain}' for domain in ('V5', 'G3-A') if domain not in missing)
            if missing and restore_missing:
                # A two-domain forward is the formal recipe used to produce the historical files.
                predictions = predict(model, load_samples(split, ('V5', 'G3-A')), ('V5', 'G3-A'), device)
                output = RUNS / 'branch_predictions' / arm / f'seed{seed}'
                for domain in missing:
                    path = output / f'{split}_{domain}.csv'
                    write_csv(path, predictions[domain])
                    restored.append(file_record(path))
        records.append({'arm': arm, 'seed': seed, **file_record(best), 'signature': signature,
                        'model_state_loaded': True, 'device': str(device), 'reused_predictions': reused,
                        'restored_predictions': restored,
                        'allocated_bytes_after_load': torch.cuda.memory_allocated(device)})
        del model
        torch.cuda.empty_cache()
    atomic_json(RESULTS / 'branch_checkpoint_audit.json', {'status': 'COMPLETE', 'device': str(device),
                'physical_ppu': os.environ.get('PPU_DEVICE'), 'checkpoints': records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--verify-checkpoints', action='store_true')
    parser.add_argument('--restore-missing', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.verify_checkpoints:
        import torch
        verify_checkpoints(torch.device(args.device), args.restore_missing)
    else:
        analyze(args.validation_only)


if __name__ == '__main__':
    main()
