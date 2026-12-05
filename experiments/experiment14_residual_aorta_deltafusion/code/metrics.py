"""Stable equal-probability ensembles and patient-level diagnostic metrics."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from settings import require, rows


def log_mean_probability(logits):
    values = np.asarray(logits, dtype=np.float64)
    require(values.ndim >= 1 and values.shape[0] > 0 and np.isfinite(values).all(), 'nonfinite model logits')
    log_n = np.log(values.shape[0])
    log_p = np.logaddexp.reduce(-np.logaddexp(0, -values), axis=0) - log_n
    log_q = np.logaddexp.reduce(-np.logaddexp(0, values), axis=0) - log_n
    return log_p - log_q


def measure(y, probabilities, log_odds=None):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    require(len(y) > 0 and y.shape == p.shape and np.isin(y, [0, 1]).all()
            and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)), 'invalid patient predictions')
    if log_odds is None:
        ranking = p
    else:
        ranking = np.asarray(log_odds, dtype=np.float64)
        require(ranking.shape == y.shape and np.isfinite(ranking).all(), 'invalid FP64 ranking')
    prediction = p >= .5
    positives = int(y.sum())
    negatives = len(y) - positives
    tp = int(np.sum(prediction & (y == 1)))
    tn = int(np.sum(~prediction & (y == 0)))
    fp, fn = negatives - tn, positives - tp
    sen, spe = (tp / positives if positives else None), (tn / negatives if negatives else None)
    clipped = np.clip(p, np.finfo('float64').eps, 1 - np.finfo('float64').eps)
    bins = np.minimum(9, np.floor(p * 10).astype(int))
    ece = sum(float((bins == i).mean() * abs(p[bins == i].mean() - y[bins == i].mean()))
              for i in np.unique(bins))
    mixed = positives > 0 and negatives > 0
    result = {'n': len(y), 'positive': positives, 'negative': negatives,
              'auroc': float(roc_auc_score(y, ranking)) if mixed else None,
              'auroc_probability_fp64': float(roc_auc_score(y, p)) if mixed else None,
              'auprc': float(average_precision_score(y, ranking)) if positives else None,
              'acc': (tp + tn) / len(y), 'sen': sen, 'spe': spe,
              'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'ba': (sen + spe) / 2 if mixed else None,
              'brier': float(np.square(p-y).mean()), 'logloss': float(-np.where(y, np.log(clipped), np.log1p(-clipped)).mean()),
              'ece': ece, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'threshold': .5,
              'numeric': {'p_exact_zero': int((p == 0).sum()), 'p_exact_one': int((p == 1).sum()),
                          'logloss_clipped': int((clipped != p).sum()),
                          'probability_ties': len(p) - len(np.unique(p)),
                          'ranking_ties': len(p) - len(np.unique(ranking))}}
    if log_odds is not None:
        result['logloss_logspace'] = float(np.logaddexp(0, np.where(y, -ranking, ranking)).mean())
    return result


def arrays(records, prefix=''):
    y = np.asarray([int(r['label']) for r in records], dtype=np.int64)
    p = np.asarray([float(r[f'{prefix}probability']) for r in records], dtype=np.float64)
    key = f'{prefix}logit'
    values = [row.get(key) for row in records]
    logit = np.asarray(values, dtype=np.float64) if all(v is not None and v != '' for v in values) else None
    return y, p, logit


def measure_rows(records, prefix=''):
    return measure(*arrays(records, prefix))


def make_rows(cohort, logits, **annotations):
    result = []
    for index, (sample, value) in enumerate(zip(cohort, logits, strict=True)):
        row = sample['row']
        p = float(expit(np.float64(value)))
        require(np.isfinite([value, p]).all(), f'nonfinite case logit {sample["case_id"]}')
        result.append({'case_id': sample['case_id'], 'label': row['label'], 'patient_group': row['patient_group'],
                       'hospital': row['hospital'], 'equipment': row['equipment'], 'spacing_z_mm': row['spacing_z'],
                       'logit': float(value), 'probability': p, 'predicted_label_0_5': int(p >= .5),
                       **{name: float(values[index]) for name, values in annotations.items()}})
    return result


def checked_rows(path, cohort):
    cases = {s['case_id']: s for s in cohort}
    result = {}
    for row in rows(path):
        case = row.get('case_id', row.get('id'))
        require(case in cases and case not in result and int(row['label']) == cases[case]['row']['label']
                and np.isfinite(float(row['probability'])) and 0 <= float(row['probability']) <= 1,
                f'invalid, duplicated, or unauthorized patient row in {path}')
        result[case] = row
    require(set(result) == set(cases), f'incomplete patient cohort in {path}')
    return [result[s['case_id']] for s in cohort]


def combine(cohort, members, seeds, prefix=''):
    logits = [[float(r[f'{prefix}logit']) for r in member] for member in members]
    probability = np.stack([expit(np.asarray(x, dtype=np.float64)) for x in logits])
    stable = log_mean_probability(logits)
    extra = {f'seed{seed}_logit': logit for seed, logit in zip(seeds, logits)}
    extra.update({f'seed{seed}_probability': values for seed, values in zip(seeds, probability)})
    result = make_rows(cohort, stable, **extra)
    for row, p in zip(result, probability.mean(axis=0)):
        row.update(probability=float(p), predicted_label_0_5=int(p >= .5))
    return result
