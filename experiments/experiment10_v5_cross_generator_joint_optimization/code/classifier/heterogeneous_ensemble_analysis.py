"""Patient-matched G3 cross-generation ensembles and Val40-only calibration."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from classification_metrics import metrics, score


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    mapped = {row['case_id']: row for row in rows}
    if not rows or len(mapped) != len(rows):
        raise ValueError(f'invalid or duplicate patient rows: {path}')
    return mapped


def fit_platt(logits, labels):
    def objective(theta):
        slope, intercept = theta
        if slope <= 0:
            return 1e9
        z = np.clip(slope * logits + intercept, -40, 40)
        return float((np.logaddexp(0, z) - labels * z).mean() + .01 * ((slope - 1) ** 2 + intercept ** 2))
    fit = minimize(objective, [1., 0.], method='Nelder-Mead', options={'maxiter': 2000, 'xatol': 1e-8})
    if not fit.success or fit.x[0] <= 0:
        raise RuntimeError('positive-slope Platt calibration failed')
    return {'slope': float(fit.x[0]), 'intercept': float(fit.x[1])}


def threshold(y, p):
    candidates = np.unique(np.r_[0., .5, 1., p])
    table = [(float(t), metrics(y, p, float(t))) for t in candidates]
    return max(table, key=lambda item: (score(item[1]), -abs(item[0] - .5)))


def paired(a, b, y, seed=10010, n_boot=2000):
    a_correct, b_correct = (a >= .5) == y, (b >= .5) == y
    a_only = int((a_correct & ~b_correct).sum())
    b_only = int((~a_correct & b_correct).sum())
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    auc_d, acc_d = [], []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        auc_d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
        acc_d.append(float(a_correct[idx].mean() - b_correct[idx].mean()))
    def interval(values):
        return [float(x) for x in np.quantile(values, [.025, .975])]
    return {'a_unique_correct': a_only, 'b_unique_correct': b_only,
            'common_wrong': int((~a_correct & ~b_correct).sum()),
            'mcnemar_exact_two_sided_p': float(binomtest(a_only, a_only + b_only, .5).pvalue) if a_only + b_only else 1.,
            'auroc_difference_a_minus_b': interval(auc_d), 'acc_difference_a_minus_b': interval(acc_d),
            'bootstrap': n_boot, 'bootstrap_seed': seed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--g3a-val', type=Path, required=True)
    p.add_argument('--g3a-test', type=Path, required=True)
    p.add_argument('--v5-val', type=Path, required=True)
    p.add_argument('--v5-test', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    data = {}
    for split, a_path, b_path in [('val', args.g3a_val, args.v5_val), ('test', args.g3a_test, args.v5_test)]:
        a, b = read(a_path), read(b_path)
        if set(a) != set(b):
            raise ValueError(f'{split} patient IDs differ across generator lineages')
        ids = sorted(a)
        labels = np.asarray([int(a[i]['label']) for i in ids])
        if any(int(a[i]['label']) != int(b[i]['label']) for i in ids):
            raise ValueError(f'{split} patient labels differ')
        pa = np.asarray([float(a[i]['probability']) for i in ids], dtype=np.float64)
        pb = np.asarray([float(b[i]['probability']) for i in ids], dtype=np.float64)
        la = np.asarray([float(a[i]['logit']) for i in ids], dtype=np.float64)
        lb = np.asarray([float(b[i]['logit']) for i in ids], dtype=np.float64)
        data[split] = {'ids': ids, 'y': labels, 'pa': pa, 'pb': pb, 'la': la, 'lb': lb}
    v = data['val']; t = data['test']
    ca, cb = fit_platt(v['la'], v['y']), fit_platt(v['lb'], v['y'])
    methods = {
        'G3-C_raw_equal_probability': lambda d: (d['pa'] + d['pb']) / 2,
        'G3-D_separate_positive_slope_platt_then_equal_probability': lambda d: (
            expit(ca['slope'] * d['la'] + ca['intercept']) + expit(cb['slope'] * d['lb'] + cb['intercept'])) / 2,
        'G3-E_equal_raw_logit_then_sigmoid': lambda d: expit((d['la'] + d['lb']) / 2),
    }
    out = {'status': 'COMPLETE', 'id_join': 'case_id exact match', 'selection_data': 'Val40 only',
           'g3a_platt': ca, 'v5_platt': cb, 'generation_lineage_correlation': {}, 'methods': {}}
    out['generation_lineage_correlation'] = {
        split: float(np.corrcoef(d['pa'], d['pb'])[0, 1]) for split, d in data.items()}
    for name, transform in methods.items():
        entry = {'splits': {}, 'paired_vs_G3-A': {}}
        frozen = None
        for split, d in data.items():
            probs = np.asarray(transform(d), dtype=np.float64)
            fixed = metrics(d['y'], probs)
            if split == 'val':
                frozen_pair = threshold(d['y'], probs)
                frozen = frozen_pair[0]
                val_metrics = frozen_pair[1]
                entry['val40_threshold'] = frozen
                entry['splits'][split] = {'fixed_0_5': fixed, 'frozen_threshold': val_metrics,
                                          'raw_score_auroc': float(roc_auc_score(d['y'], probs))}
            else:
                entry['splits'][split] = {'fixed_0_5': fixed, 'val40_frozen_threshold': metrics(d['y'], probs, frozen),
                                          'raw_score_auroc': float(roc_auc_score(d['y'], probs))}
            csv_path = args.output_dir / f'{name}_{split}_predictions.csv'
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=['case_id','label','probability','logit','g3a_probability','v5_probability','g3a_logit','v5_logit'])
                writer.writeheader()
                for i, case_id in enumerate(d['ids']):
                    writer.writerow({'case_id':case_id,'label':int(d['y'][i]),'probability':float(probs[i]),
                                     'logit':float(logit(np.clip(probs[i],1e-15,1-1e-15))),
                                     'g3a_probability':float(d['pa'][i]),'v5_probability':float(d['pb'][i]),
                                     'g3a_logit':float(d['la'][i]),'v5_logit':float(d['lb'][i])})
        entry['paired_vs_G3-A'] = paired(t['pa'], np.asarray(transform(t)), t['y'])
        entry['paired_vs_V5'] = paired(t['pb'], np.asarray(transform(t)), t['y'], seed=10011)
        out['methods'][name] = entry
    out['lineage_unique_and_shared_errors_test200'] = {
        'g3a_only_correct': int((((t['pa'] >= .5) == t['y']) & ((t['pb'] >= .5) != t['y'])).sum()),
        'v5_only_correct': int((((t['pb'] >= .5) == t['y']) & ((t['pa'] >= .5) != t['y'])).sum()),
        'both_wrong': int((((t['pa'] >= .5) != t['y']) & ((t['pb'] >= .5) != t['y'])).sum()),
        'probability_correlation': float(np.corrcoef(t['pa'], t['pb'])[0,1])}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'heterogeneous_ensembles.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
