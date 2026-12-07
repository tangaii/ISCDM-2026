"""Fixed E16 image stress and E18 evidence sensitivity on authorized cases."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from analysis import metric_rows, read_rows, validated_member
from e18_data import case_input, cohort, raw_pair, samples
from e18_prediction import amp, load_model, torch_runtime
from e18_settings import (E15, GRID, PATCH, RESULTS, RUNS, SEEDS, atomic_json, now,
                          read_json, require, run_dir, sha256)

STRESSORS = ('clean', 'thickness', 'blur', 'noise_gain')
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / 'configs/robustness_protocol.json'
OUTPUT = RUNS / 'robustness'
MECHANISM = RUNS / 'mechanism'


def stable_seed(case_id):
    return 942801 + int(hashlib.sha256(case_id.encode('utf-8')).hexdigest()[:8], 16)


def sigmoid(value):
    return float(expit(np.float64(value)))


def local_prediction(model, pair, weights, *, force_zero=False, disable_inner=False, disable_outer=False):
    pooled, details = model.local_evidence(
        pair, weights, force_zero_scores=force_zero,
        disable_inner=disable_inner, disable_outer=disable_outer, return_details=True)
    local = model.local_output(pooled).squeeze(-1).float()
    local = torch.where(details['region_valid'].any(dim=1), local, torch.zeros_like(local))
    global_logit = model.global_logit(pair, dropout=False)
    return (global_logit + local).float(), global_logit, local, details


def correlation(left, right):
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.size < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def attention_summary(attention, valid, prior):
    a = attention.detach().float().cpu().numpy().reshape(-1)
    v = valid.detach().bool().cpu().numpy().reshape(-1)
    m = prior.detach().float().cpu().numpy().reshape(-1)
    a = a[v]
    m = m[v]
    if not len(a):
        return {'valid_n': 0, 'max': 0.0, 'top3': 0.0, 'top5': 0.0,
                'effective_n': 0.0, 'normalized_effective_n': 0.0, 'entropy': 0.0,
                'prior_correlation': None}
    a = a / max(float(a.sum()), np.finfo(np.float64).tiny)
    m = m / max(float(m.sum()), np.finfo(np.float64).tiny)
    entropy = -np.sum(np.where(a > 0, a * np.log(np.maximum(a, np.finfo(np.float64).tiny)), 0.0))
    effective = 1.0 / max(float(np.square(a).sum()), np.finfo(np.float64).tiny)
    order = np.sort(a)[::-1]
    return {
        'valid_n': int(len(a)), 'max': float(a.max()),
        'top3': float(order[:3].sum()), 'top5': float(order[:5].sum()),
        'effective_n': float(effective), 'normalized_effective_n': float(effective / len(a)),
        'entropy': float(entropy), 'prior_correlation': correlation(a, m),
    }


def hierarchical_inner_summary(details, weights):
    attention = details['inner_attention'].detach().float().cpu().numpy()
    valid = details['patch_valid'].detach().cpu().numpy().astype(bool)
    mass = weights.reshape(len(weights), attention.shape[1], -1).detach().float().cpu().numpy()
    summaries = []
    for batch_index in range(len(attention)):
        for region_index in range(attention.shape[1]):
            selected = valid[batch_index, region_index]
            if not selected.any():
                continue
            summaries.append(attention_summary(
                torch.from_numpy(attention[batch_index, region_index]),
                torch.from_numpy(selected),
                torch.from_numpy(mass[batch_index, region_index] * selected),
            ))
    if not summaries:
        return {'valid_region_count': 0}
    keys = ('valid_n', 'max', 'top3', 'top5', 'effective_n', 'normalized_effective_n', 'entropy')
    result = {key: float(np.mean([item[key] for item in summaries])) for key in keys}
    correlations = [item['prior_correlation'] for item in summaries if item['prior_correlation'] is not None]
    result['prior_correlation'] = float(np.mean(correlations)) if correlations else None
    result['valid_region_count'] = len(summaries)
    return result


def weighted_contributions(model, details, local_logit):
    if 'region_hidden' in details:
        hidden = details['region_hidden'].float()
        attention = details.get('outer_attention', details.get('region_attention'))
        require(attention is not None, 'regional contribution analysis requires its aggregation weights')
        attention = attention.float()
        mass = details['region_mass'].float()
    else:
        hidden = details['instance_hidden'].float()
        attention = details['instance_attention'].float()
        mass = details['instance_mass'].float()
    direction = model.local_output.weight.detach().float().reshape(-1)
    contribution = (hidden * direction).sum(dim=-1) * attention
    bias = model.local_output.bias.detach().float().reshape(())
    decomposed = contribution.sum(dim=-1) + bias
    pooled = details['pooled_hidden'].float()
    with torch.autocast(pooled.device.type, enabled=False):
        fp32_output = torch.nn.functional.linear(
            pooled, model.local_output.weight.detach().float(), model.local_output.bias.detach().float()
        ).reshape(-1)
    algebraic_residual = decomposed - fp32_output
    forward_residual = decomposed - local_logit.float().reshape(-1)
    precision_residual = fp32_output - local_logit.float().reshape(-1)
    scale = (contribution.abs().sum(dim=-1) + bias.abs()).clamp_min(1e-6)
    relative_residual = algebraic_residual.abs() / scale
    return (contribution.detach(), attention.detach(), mass.detach(), algebraic_residual.detach(),
            forward_residual.detach(), relative_residual.detach(), precision_residual.detach())


def masked_region_weights(weights, region_indices):
    changed = weights.clone()
    for region in region_indices:
        changed[:, int(region)] = 0
    return changed


def shifted_roi_weights(weights, bounds):
    start_voxel, stop_voxel = bounds[0]
    start_token = max(0, int(start_voxel) // PATCH)
    stop_token = min(GRID[0], (int(stop_voxel) + PATCH - 1) // PATCH)
    require(start_token < stop_token, 'D-axis crop has no valid patch support')
    support = torch.zeros_like(weights, dtype=torch.bool)
    support[:, start_token:stop_token] = True
    require(float(weights.masked_select(~support).abs().sum().cpu()) <= 1e-7,
            'aortic weights extend outside the valid D-axis crop support')
    shifted = weights.clone()
    shifted.zero_()
    shifted[:, start_token:stop_token] = torch.roll(
        weights[:, start_token:stop_token], shifts=1, dims=1)
    require(abs(float(shifted.sum().cpu()) - float(weights.sum().cpu())) <= 1e-5,
            'D-axis spatial shift did not preserve total ROI mass')
    return shifted, [start_token, stop_token]


def intervention_summary(model, pair, weights, details, z_clean, local, bounds):
    region_attention = details.get('outer_attention', details.get('region_attention'))
    region_hidden = details.get('region_hidden')
    instance_attention = details.get('instance_attention')
    valid_region = details['region_valid'][0].detach().cpu().numpy().astype(bool)
    mass = details['region_mass'][0].detach().float().cpu().numpy()
    result = {
        'anatomy_only_probability': None, 'global_only_probability': sigmoid(float(model.global_logit(pair, dropout=False).item())),
        'inner_disabled_probability': None, 'outer_disabled_probability': None,
        'spatial_d_shift_probability': None,
        'removed_top_contribution_probability': None, 'removed_top_attention_probability': None,
        'removed_random_region_probability': None, 'removed_top3_probability': None,
        'removed_random3_probability': None, 'local_decomposition_error': None,
        'removed_top_contribution_patch_probability': None, 'removed_top_attention_patch_probability': None,
        'removed_random_patch_probability': None, 'removed_top5_patch_probability': None,
        'removed_random5_patch_probability': None,
        'top_contribution_region': None, 'top_attention_region': None,
    }
    if model.group in ('G8', 'G9'):
        inner_off = local_prediction(model, pair, weights, disable_inner=True)[0]
        outer_off = local_prediction(model, pair, weights, disable_outer=True)[0]
        result['inner_disabled_probability'] = sigmoid(float(inner_off.item()))
        result['outer_disabled_probability'] = sigmoid(float(outer_off.item()))
    anatomy = local_prediction(model, pair, weights, force_zero=True)[0]
    result['anatomy_only_probability'] = sigmoid(float(anatomy.item()))
    shifted, support = shifted_roi_weights(weights, bounds)
    result['spatial_d_shift_depth_token_support'] = support
    spatial = local_prediction(model, pair, shifted)[0]
    result['spatial_d_shift_probability'] = sigmoid(float(spatial.item()))

    if region_attention is None and instance_attention is not None:
        contributions, attention, _, error, forward_error, relative_error, precision_error = weighted_contributions(
            model, details, local)
        result['local_decomposition_fp32_max_abs_error'] = float(error.abs().max().cpu())
        result['local_decomposition_fp32_max_relative_error'] = float(relative_error.max().cpu())
        result['local_decomposition_vs_actual_forward_max_abs_error'] = float(forward_error.abs().max().cpu())
        result['local_forward_precision_difference_max_abs_error'] = float(precision_error.abs().max().cpu())
        require(bool(torch.isfinite(error).all().item() and torch.isfinite(forward_error).all().item()
                     and torch.isfinite(precision_error).all().item()),
                'nonfinite additive local evidence decomposition')
        valid = torch.nonzero(details['instance_valid'][0], as_tuple=False).flatten().detach().cpu().numpy()
        if len(valid):
            contribution_values = contributions[0].detach().cpu().numpy()
            attention_values = attention[0].detach().cpu().numpy()
            top_contribution = int(valid[np.argmax(contribution_values[valid])])
            top_attention = int(valid[np.argmax(attention_values[valid])])
            result['top_contribution_patch'] = top_contribution
            result['top_attention_patch'] = top_attention
            rng = np.random.default_rng(int(details.get('case_seed', 0)) + 771)
            random_one = int(rng.choice(valid))
            removals = [('removed_top_contribution_patch_probability', [top_contribution]),
                        ('removed_top_attention_patch_probability', [top_attention]),
                        ('removed_random_patch_probability', [random_one])]
            if len(valid) >= 6:
                top_five = valid[np.argsort(contribution_values[valid])[-5:]]
                random_five = rng.choice(valid, size=5, replace=False)
                removals.extend((('removed_top5_patch_probability', top_five.tolist()),
                                 ('removed_random5_patch_probability', random_five.tolist())))
            for key, removed in removals:
                if len(valid) <= len(removed):
                    continue
                reduced = weights.clone().reshape(len(weights), -1)
                reduced[:, removed] = 0
                reduced = reduced.reshape_as(weights)
                prediction = local_prediction(model, pair, reduced)[0]
                result[key] = sigmoid(float(prediction.item()))
        return result
    if region_attention is None:
        return result
    contributions, attention, _, error, forward_error, relative_error, precision_error = weighted_contributions(
        model, details, local)
    result['local_decomposition_fp32_max_abs_error'] = float(error.abs().max().cpu())
    result['local_decomposition_fp32_max_relative_error'] = float(relative_error.max().cpu())
    result['local_decomposition_vs_actual_forward_max_abs_error'] = float(forward_error.abs().max().cpu())
    result['local_forward_precision_difference_max_abs_error'] = float(precision_error.abs().max().cpu())
    require(bool(torch.isfinite(error).all().item() and torch.isfinite(forward_error).all().item()
                 and torch.isfinite(precision_error).all().item()),
            'nonfinite additive local evidence decomposition')
    contribution_values = contributions[0].detach().cpu().numpy()
    attention_values = attention[0].detach().cpu().numpy()
    valid = np.flatnonzero(valid_region)
    if region_hidden is not None:
        valid = valid[:len(valid_region)]
    if not len(valid):
        return result
    contribution_values = contribution_values[:len(valid_region)]
    attention_values = attention_values[:len(valid_region)]
    top_contribution = int(valid[np.argmax(contribution_values[valid])])
    top_attention = int(valid[np.argmax(attention_values[valid])])
    result['top_contribution_region'] = top_contribution
    result['top_attention_region'] = top_attention

    case_seed = int(details.get('case_seed', 0))
    rng = np.random.default_rng(case_seed + 771)
    random_one = int(rng.choice(valid))
    candidates = [
        ('removed_top_contribution_probability', [top_contribution]),
        ('removed_top_attention_probability', [top_attention]),
        ('removed_random_region_probability', [random_one]),
    ]
    if len(valid) >= 4:
        top_three = valid[np.argsort(contribution_values[valid])[-3:]]
        random_three = rng.choice(valid, size=3, replace=False)
        candidates.extend((('removed_top3_probability', top_three.tolist()),
                           ('removed_random3_probability', random_three.tolist())))
    for key, removed in candidates:
        if len(valid) <= len(removed):
            continue
        reduced = masked_region_weights(weights, removed)
        prediction = local_prediction(model, pair, reduced)[0]
        result[key] = sigmoid(float(prediction.item()))
    return result


def expected_prediction(group, seed, fold):
    if group == 'E15_G1':
        output = E15 / 'runs' / ('G1' if fold is None else f'OOF/fold{fold}/G1') / f'seed{seed}'
    else:
        output = run_dir(group, seed, fold)
    name = 'val_predictions.csv' if fold is None else 'held_predictions.csv'
    return {row['case_id']: row for row in read_rows(output / name)}


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{__import__("os").getpid()}.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        __import__('os').fsync(stream.fileno())
    temporary.replace(path)


def one_member(group, seed, fold, fit, held, device):
    is_reference = group == 'E15_G1'
    model_group = 'G1' if is_reference else group
    model, identity = load_model(model_group, seed, device, fold)
    weight_sha = identity.get('weight_sha256') or sha256(identity['path'])
    expected = expected_prediction(group, seed, fold)
    stress_rows, mechanism_rows = [], []
    for sample in held:
        case_id = sample['case_id']
        require(case_id in expected, f'missing clean prediction for {group}/{seed}/{case_id}')
        reference = expected[case_id]
        raw = raw_pair(sample, release=True)
        case_details = None
        for stress in STRESSORS:
            images, weights = case_input(sample, device, seed=None if stress == 'clean' else stable_seed(case_id), flips=(), stress=None if stress == 'clean' else stress,
                                         raw=raw)
            images = images.unsqueeze(0)
            weights = weights.unsqueeze(0)
            with torch.inference_mode(), amp(device):
                if is_reference:
                    encoded = model.encode_pair(images[:, 0], images[:, 1], images[:, 2])
                    evidence = model.pool_evidence(encoded, weights)
                    final, global_logit, local_logit, _ = model.logits(evidence, dropout=False)
                    details = None
                else:
                    pair = model.encode_pair(images[:, 0], images[:, 1], images[:, 2])
                    final, global_logit, local_logit, details = model.logits(
                        pair, weights, dropout=False, return_details=True)
                values = [float(final.item()), float(global_logit.item()), float(local_logit.item())]
                require(np.isfinite(values).all(), f'nonfinite {stress} prediction for {group}/{seed}/{case_id}')
                if stress == 'clean':
                    difference = abs(values[0] - float(reference['logit']))
                    require(difference <= 2e-5, f'clean replay differs for {group}/{seed}/{case_id}: {difference}')
                    if not is_reference:
                        details['case_seed'] = stable_seed(case_id)
                        diagnostics = intervention_summary(
                            model, pair, weights, details, final, local_logit, sample['bounds'])
                        attention_record = {'case_id': case_id, 'label': int(sample['row']['label']),
                                            'fold': fold or 0, 'seed': seed, 'clean_logit': values[0],
                                            'global_logit': values[1], 'local_residual': values[2],
                                            'clean_probability': sigmoid(values[0]), **diagnostics}
                        if 'region_attention' in details:
                            attention_record['region_attention'] = json.dumps(attention_summary(
                                details['region_attention'][0], details['region_valid'][0], details['region_mass'][0]))
                        if 'outer_attention' in details:
                            attention_record['outer_attention'] = json.dumps(attention_summary(
                                details['outer_attention'][0], details['region_valid'][0], details['region_mass'][0]))
                        if 'instance_attention' in details:
                            attention_record['patch_attention'] = json.dumps(attention_summary(
                                details['instance_attention'][0], details['instance_valid'][0], details['instance_mass'][0]))
                        if 'inner_attention' in details:
                            attention_record['inner_attention'] = json.dumps(
                                hierarchical_inner_summary(details, weights))
                        mechanism_rows.append(attention_record)
            stress_rows.append({
                'group': group, 'seed': seed, 'fold': fold or 0, 'case_id': case_id,
                'label': int(sample['row']['label']), 'patient_group': sample['row']['patient_group'],
                'stress': stress, 'case_seed': stable_seed(case_id),
                'probability': sigmoid(values[0]), 'global_probability': sigmoid(values[1]),
                'logit': values[0], 'global_logit': values[1], 'local_residual': values[2],
                'clean_logit_difference': difference if stress == 'clean' else None,
                'checkpoint_sha256': weight_sha,
            })
            del images, weights
        del raw
    scope = 'val40' if fold is None else f'oof_fold{fold}'
    name = f'seed{seed}.csv'
    stress_path = OUTPUT / group / scope / name
    atomic_csv(stress_path, stress_rows)
    if mechanism_rows:
        atomic_csv(MECHANISM / group / scope / name, mechanism_rows)
    del model
    torch.cuda.empty_cache()
    return {'stress_path': str(stress_path), 'stress_sha256': sha256(stress_path),
            'mechanism_path': str(MECHANISM / group / scope / name) if mechanism_rows else None,
            'weight_sha256': weight_sha, 'cases': len(held)}


def summarize_group(group, train, validation, provenance):
    stress_summary = {}
    clean_checks = []
    mechanism_summary = {'available': group != 'E15_G1', 'records': 0, 'interventions': {}}
    all_cases = {'oof158': train, 'val40': validation}
    fold_specs = read_json(E15 / 'configs/folds.json')['folds']
    case_to_fold = {case: int(item['fold']) for item in fold_specs for case in item['held_ids']}
    for scope, case_list in all_cases.items():
        member_maps = []
        for fold in (range(1, 6) if scope == 'oof158' else (None,)):
            for seed in SEEDS:
                path = OUTPUT / group / ('val40' if fold is None else f'oof_fold{fold}') / f'seed{seed}.csv'
                member_maps.append(read_rows(path))
        by_key = {}
        for rows in member_maps:
            for row in rows:
                key = (int(row['fold']), row['case_id'], row['stress'])
                by_key.setdefault(key, []).append(row)
        for stress in STRESSORS:
            merged = []
            for sample in case_list:
                fold = case_to_fold[sample['case_id']] if scope == 'oof158' else 0
                entries = by_key.get((fold, sample['case_id'], stress), [])
                require(len(entries) == 2, f'{group} missing paired stress members for {sample["case_id"]}/{stress}')
                probability = float(np.mean([np.float64(item['probability']) for item in entries], dtype=np.float64))
                merged.append({'case_id': sample['case_id'], 'label': int(sample['row']['label']),
                               'fold': fold, 'probability': probability, 'logit': probability})
            stress_summary[f'{scope}/{stress}'] = metric_rows(merged)
        for sample in case_list:
            fold = case_to_fold[sample['case_id']] if scope == 'oof158' else None
            row_fold = fold or 0
            for seed in SEEDS:
                if group == 'E15_G1':
                    base = E15 / 'runs' / ('G1' if fold is None else f'OOF/fold{fold}/G1') / f'seed{seed}'
                else:
                    base = run_dir(group, seed, fold)
                prediction_name = 'val_predictions.csv' if fold is None else 'held_predictions.csv'
                expected_rows = read_rows(base / prediction_name)
                match = next(row for row in expected_rows if row['case_id'] == sample['case_id'])
                condition = by_key[(row_fold, sample['case_id'], 'clean')]
                member = next(row for row in condition if int(row['seed']) == seed)
                clean_checks.append(abs(float(member['logit']) - float(match['logit'])))
    require(clean_checks and max(clean_checks) <= 2e-5, f'{group} clean OOF consistency failed')

    if group != 'E15_G1':
        records = []
        for path in (MECHANISM / group).glob('**/*.csv'):
            records.extend(read_rows(path))
        mechanism_summary['records'] = len(records)
        for key in ('anatomy_only_probability', 'inner_disabled_probability', 'outer_disabled_probability',
                    'spatial_d_shift_probability', 'removed_top_contribution_probability',
                    'removed_top_attention_probability', 'removed_random_region_probability',
                    'removed_top3_probability', 'removed_random3_probability',
                    'removed_top_contribution_patch_probability',
                    'removed_top_attention_patch_probability',
                    'removed_random_patch_probability', 'removed_top5_patch_probability',
                    'removed_random5_patch_probability'):
            values = [float(row[key]) for row in records if row.get(key) not in ('', 'None', None)]
            if values:
                mechanism_summary['interventions'][key] = {
                    'n': len(values), 'mean_probability': float(np.mean(values)),
                    'mean_absolute_change_from_clean': float(np.mean([
                        abs(value - float(row['clean_probability'])) for value, row in
                        zip(values, [r for r in records if r.get(key) not in ('', 'None', None)], strict=True)])),
                }
        for key in ('region_attention', 'outer_attention', 'patch_attention', 'inner_attention'):
            values = [json.loads(row[key]) for row in records if row.get(key) not in ('', 'None', None)]
            if values:
                mechanism_summary[key] = {
                    metric: float(np.mean([item[metric] for item in values if item.get(metric) is not None]))
                    if any(item.get(metric) is not None for item in values) else None
                    for metric in ('valid_n', 'max', 'top3', 'top5', 'effective_n',
                                   'normalized_effective_n', 'entropy', 'prior_correlation', 'valid_region_count')
                }
        for source_key, output_key in (
            ('local_decomposition_fp32_max_abs_error', 'local_decomposition_fp32_max_abs_error'),
            ('local_decomposition_fp32_max_relative_error', 'local_decomposition_fp32_max_relative_error'),
            ('local_decomposition_vs_actual_forward_max_abs_error',
             'local_decomposition_vs_actual_forward_max_abs_error'),
            ('local_forward_precision_difference_max_abs_error',
             'local_forward_precision_difference_max_abs_error'),
        ):
            values = [float(row[source_key]) for row in records
                      if row.get(source_key) not in ('', 'None', None)]
            mechanism_summary[output_key] = max(values) if values else None
    result = {'status': 'COMPLETE', 'group': group, 'at_bjt': now(),
              'robustness_protocol_sha256': sha256(PROTOCOL_PATH), 'stressors': stress_summary,
              'clean_replay_max_abs_logit_difference': max(clean_checks),
              'members': provenance, 'mechanism': mechanism_summary}
    atomic_json(RESULTS / 'robustness' / f'{group}.json', result)
    return result


def run_group(group):
    protocol = read_json(PROTOCOL_PATH)
    require(protocol['status'] == 'FROZEN_BEFORE_ROBUSTNESS', 'robustness protocol is not frozen')
    require(sha256(E15 / 'code/data.py') == protocol['source_sha256']['E15 data.py'], 'E15 perturbation adapter changed')
    e16 = E15.parents[0] / 'experiment16_global_anchored_complementary_ensemble/code/robustness.py'
    require(sha256(e16) == protocol['source_sha256']['E16 robustness.py'], 'E16 fixed stress implementation changed')
    torch_runtime()
    device = torch.device('cuda:0')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 PPU inference required')
    train, validation = samples('train'), samples('val')
    provenance = {'oof': {}, 'val': {}}
    for fold in range(1, 6):
        fit, held = cohort(fold)
        for seed in SEEDS:
            rows = validated_member(group, seed, fold, fit, held) if group != 'E15_G1' else None
            provenance['oof'][f'fold{fold}/seed{seed}'] = one_member(group, seed, fold, fit, held, device)
    for seed in SEEDS:
        provenance['val'][f'seed{seed}'] = one_member(group, seed, None, train, validation, device)
    return summarize_group(group, train, validation, provenance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=('E15_G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9'))
    args = parser.parse_args()
    result = run_group(args.group)
    print(json.dumps({'status': result['status'], 'group': args.group,
                      'clean_replay_max_abs_logit_difference': result['clean_replay_max_abs_logit_difference'],
                      'stress_conditions': len(result['stressors'])}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
