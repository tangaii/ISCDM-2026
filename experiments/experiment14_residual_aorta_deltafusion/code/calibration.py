"""Fit one prespecified positive Platt transform on each complete OOF candidate."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from data import samples
from metrics import arrays, checked_rows, measure_rows
from settings import (CONFIGS, PROTOCOL, RESULTS, RUNS, append_summary, atomic_csv,
                      atomic_json, now, read_json, require, sha256, state)


def estimated_platt(oof, spec):
    y, _, logits = arrays(oof)
    require(len(y) == 158 and len({r['case_id'] for r in oof}) == 158 and logits is not None,
            'fitting requires complete unique pooled out-of-fold predictions')
    z = np.clip(logits, -spec['input_logit_clip'], spec['input_logit_clip'])
    l2 = spec['l2']
    center = np.array([1., 0.])
    bounds = [spec['slope_bounds'], spec['intercept_bounds']]

    def loss(theta):
        a, b = theta
        t = a*z+b
        err = np.asarray(expit(t)-y)
        cost = np.logaddexp(0, np.where(y, -t, t)).mean()
        d = theta-center
        return float(cost+.5*l2*d@d), np.array([np.mean(err*z), np.mean(err)])+l2*d

    opt = minimize(loss, center, method='L-BFGS-B', jac=True, bounds=bounds,
                   options={key:spec[key] for key in ('gtol','ftol','maxiter')})
    a, b = map(float, opt.x)
    boundary = any(min(abs(x-lo), abs(x-hi)) <= 1e-7 for x,(lo,hi) in zip((a,b),bounds))
    status = 'FIT' if (opt.success and np.isfinite(opt.x).all() and a > 0
                       and np.linalg.norm(opt.jac, ord=np.inf) < 1e-5 and not boundary) else 'NO_GO_CALIBRATION'
    return {'status': status, 'kind': spec['kind'], 'slope': a, 'intercept': b, 'threshold': .5,
            'input_logit_clip': spec['input_logit_clip'],
            'raw_decision_probability': float(expit(-b/a)) if a > 0 else None,
            'object': float(opt.fun), 'iterations': int(opt.nit),
            'scipy_termination': str(opt.message), 'on_boundary': boundary,
            'max_abs_gradient': float(np.linalg.norm(opt.jac, ord=np.inf)),
            'n': len(y), 'fit_clip_n': int((z != logits).sum())}


def transform(logit, params):
    x = np.asarray(logit, dtype=np.float64)
    return params['slope'] * np.clip(x, -params['input_logit_clip'], params['input_logit_clip']) + params['intercept']


def apply(records, params):
    _, _, logits = arrays(records)
    result = []
    require(logits is not None, 'calibration requires stable ensemble log-odds')
    for orig, value in zip(records, transform(logits, params), strict=True):
        p = float(expit(value))
        result.append({**orig, 'raw_logit': float(orig['logit']), 'raw_probability': float(orig['probability']),
                       'logit': float(value), 'probability': p, 'predicted_label_0_5': int(p >= .5)})
    return result


def confirm(raw, cal, spec):
    eps = spec['epsilon']
    limits = spec['meaningful']
    drop = spec['confirm']['max_sen_spe_drop']
    checks = {'acc': cal['acc']+eps >= raw['acc'], 'ba': cal['ba']+eps >= raw['ba'],
              'sen': cal['sen']+eps >= raw['sen']-drop, 'spe': cal['spe']+eps >= raw['spe']-drop,
              'brier': cal['brier'] <= raw['brier']+eps, 'logloss': cal['logloss'] <= raw['logloss']+eps}
    improvements = {k: raw[k]-cal[k] for k in ('brier','logloss','ece') if raw[k]-cal[k]+eps >= limits[k]}
    improvements.update({k: cal[k]-raw[k] for k in ('acc','ba','sen','spe','f1')
                         if cal[k]-raw[k]+eps >= limits['threshold_metric']})
    return {'enabled': all(checks.values()) and bool(improvements), 'checks': checks, 'improvements': improvements}


def run():
    spec = read_json(PROTOCOL)['calibration']
    oof_path = RESULTS/'oof_metrics.json'
    oof = read_json(oof_path)
    frozen = read_json(CONFIGS/'candidate_freeze.json')
    require(oof['candidate_freeze_sha256'] == sha256(CONFIGS/'candidate_freeze.json'), 'OOF plan changed')
    val, train = samples('val'), samples('train')
    groups = {}
    for group in frozen['candidates']:
        record = oof['groups'][group]
        if record['status'] != 'COMPLETE':
            groups[group] = {'status': 'NOT_RUN', 'reason': 'OOF incomplete', 'enabled': False}
            continue
        data = RUNS/'OOF'/group/'oof_predictions.csv'
        require(sha256(data) == record['predictions_sha256'], 'OOF predictions changed before calibration')
        oof_rows = checked_rows(data, train)
        val_rows = checked_rows(RUNS/group/'val_predictions.csv', val)
        params = estimated_platt(oof_rows, spec)
        entry = {'status': params['status'], 'parameters': params,
                 'oof_rows_sha256': sha256(data), 'val': {'raw': measure_rows(val_rows)},
                 'oof_fit_diagnostic': {'raw': measure_rows(oof_rows)}, 'enabled': False}
        if params['status'] == 'FIT':
            oof_cal = apply(oof_rows, params)
            dev_cal = apply(val_rows, params)
            entry['oof_fit_diagnostic']['calibrated'] = measure_rows(oof_cal)
            raw, new = entry['val']['raw'], measure_rows(dev_cal)
            entry['val']['calibrated'] = new
            entry['val']['auc_diagnostics'] = {
                'probability_score_auroc_change': new['auroc_probability_fp64']-raw['auroc_probability_fp64'],
                'rank_auroc_change': new['auroc']-raw['auroc'],
                'val_inputs_clipped': int((np.abs(arrays(val_rows)[2]) > spec['input_logit_clip']).sum())}
            require(abs(new['auroc']-raw['auroc']) <= 1e-14
                    or entry['val']['auc_diagnostics']['val_inputs_clipped'] > 0,
                    'unexpected ranking changes from a positive affine map')
            decision = confirm(raw, new, spec)
            entry.update(**decision)
            entry['status'] = 'ENABLED' if decision['enabled'] else 'NO_GO_CALIBRATION'
            atomic_csv(RUNS/group/'val_calibrated_predictions.csv', dev_cal)
        groups[group] = entry
        print(group, entry['status'], params, flush=True)
    path = RESULTS/'calibration.json'
    atomic_json(path, {'fitted_at': now(), 'status': 'COMPLETE' if oof['status']=='COMPLETE' else 'PARTIAL',
                       'group_results': groups, 'oof_metrics_sha256': sha256(oof_path), 'specification': spec,
                       'confirmation': 'Held Val40, no Val labels in fit. Reused in project development.',
                       'training_diagnostics': 'The same OOF predictions were used for fitting the scale.'})
    append_summary('OOF Platt 拟合与 Val40 确认',
                   '校准在各组 158 人的 OOF 等权概率上拟合，阈值固定 0.5。Val40 未参与拟合。\n\n'
                   + '| 组别 | 状态 | a | b | Val Brier 原始/校准 | Val LogLoss 原始/校准 |\n|---|---|---:|---:|---:|---:|\n'
                   + '\n'.join(f'| {g} | {v["status"]} | {v.get("parameters",{}).get("slope",float("nan")):.5f} | '
                               f'{v.get("parameters",{}).get("intercept",float("nan")):.5f} | '
                               + ' | '.join('/'.join(f'{v["val"][i][k]:.5f}' for i in ('raw','calibrated') if i in v['val'])
                                           for k in ('brier','logloss'))+' |' for g,v in groups.items() if 'val' in v))
    state('CALIBRATION_COMPLETE', calibration_sha256=sha256(path))


if __name__ == '__main__':
    run()
