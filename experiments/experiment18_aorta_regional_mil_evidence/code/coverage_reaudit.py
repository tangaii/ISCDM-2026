"""Recompute Val40 classifier support coverage from authorized NCCT and ROI files."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

from e18_settings import E10, E15, RESULTS, RUNS, atomic_json, now, require, sha256

PROJECT = Path(__file__).resolve().parents[3]
E17 = PROJECT / 'experiments/experiment17_frozen_inference_reliability'
QUEUE = E17 / 'configs/acceptance_manifest.json'
PRIOR_CACHE_ROOT = E10 / 'runs/G1_generation/prior_cache'
DHW = (224, 160, 160)
SPACING = 1.5


def native_crop(shape, spacing):
    sizes = [min(size, max(1, round(target * SPACING / step)))
             for size, target, step in zip(shape, DHW[::-1], spacing, strict=True)]
    return tuple(slice((size - crop) // 2, (size - crop) // 2 + crop)
                 for size, crop in zip(shape, sizes, strict=True))


def valid_support(source, bounds_dhw):
    image = nib.load(str(source), mmap=True)
    orientation = nib.orientations.io_orientation(image.affine)
    canonical = nib.orientations.axcodes2ornt(('R', 'A', 'S'))
    transform = nib.orientations.ornt_transform(orientation, canonical)
    axes = np.argsort(transform[:, 0])
    shape = np.asarray(image.shape)[axes]
    spacing = np.asarray(image.header.get_zooms()[:3])[axes]
    native_affine = image.affine @ nib.orientations.inv_ornt_aff(transform, image.shape)
    crop = native_crop(shape, spacing)
    start = np.asarray([part.start for part in crop])
    stop = np.asarray([part.stop for part in crop])
    cropped = stop - start
    resample_scale = spacing.astype(np.float64) / SPACING
    target = np.asarray(DHW[::-1])
    resampled = np.maximum(1, np.rint(cropped * resample_scale)).astype(int) if (
        np.abs(resample_scale - 1) >= 1e-3).any() else cropped
    valid_shape = np.minimum(target, resampled)
    trim = (resampled - valid_shape) // 2
    pad = (target - valid_shape) // 2
    expected_bounds = np.column_stack((pad, pad + valid_shape))[::-1]
    require(np.array_equal(expected_bounds, np.asarray(bounds_dhw)),
            f'Val40 classifier padding bounds differ for {source.name}')
    stride = np.divide(cropped - 1, resampled - 1, out=np.ones(3), where=resampled > 1)
    first = start + trim * stride
    last = first + (valid_shape - 1) * stride
    voxels = np.diag([*stride, 1.])
    voxels[:3, 3] = first
    return {
        'native_shape_ras': shape,
        'native_affine_ras': native_affine,
        'lo': np.maximum(start - .5, first - .5 * stride),
        'hi': np.minimum(stop - .5, last + .5 * stride),
        'valid_affine_ras': native_affine @ voxels,
    }


def correlation(x, y):
    if len(x) < 3 or len(set(y)) < 2:
        return None
    value = float(spearmanr(x, y).statistic)
    return value if np.isfinite(value) else None


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def attention_values(group, case_ids):
    if group == 'G5':
        keys = ('patch_attention',)
    elif group in ('G8', 'G9'):
        keys = ('outer_attention', 'inner_attention')
    else:
        keys = ('region_attention',)
    result = {case_id: {key: [] for key in keys} for case_id in case_ids}
    for seed in (503, 1208):
        path = RUNS / 'mechanism' / group / 'val40' / f'seed{seed}.csv'
        for row in read_rows(path):
            case_id = row['case_id']
            require(case_id in result, f'unexpected attention case in {path}')
            for key in keys:
                summary = json.loads(row[key])
                result[case_id][key].append(summary['normalized_effective_n'])
    return {case_id: {key: float(np.mean(values)) if values else None for key, values in by_key.items()}
            for case_id, by_key in result.items()}


def main():
    queue = json.loads(QUEUE.read_text(encoding='utf-8'))
    authorized = {row['case_id']: row for row in queue['cases']}
    require(len(authorized) == len(queue['cases']) == 40, 'Val40 authorization is not exactly 40 unique cases')
    require(all(row.get('queue') == 'Val40' and row.get('scope') == 'DEVELOPMENT_ACCEPTANCE'
                for row in authorized.values()), 'coverage audit received an unauthorized case')

    prior_report = json.loads((E17 / 'results/coverage.json').read_text(encoding='utf-8'))
    prior_cases = {row['case_id']: row for row in prior_report['cases']}
    require(prior_report.get('cohort') == 'Val40' and prior_report.get('old_Test200_rows_read') == 0
            and prior_report.get('new_Test80_accessed') is False,
            'E17 coverage reference is outside the authorized Val40-only scope')
    require(set(prior_cases) == set(authorized), 'Val40 coverage identities differ from the queue')

    coverage_rows = []
    for case_id in sorted(authorized):
        item = authorized[case_id]
        prior_item = prior_cases[case_id]
        source = Path(item['ncct']['path']).resolve(strict=True)
        require(source.parent == (PROJECT / '训练验证/val/plain').resolve()
                and sha256(source) == item['ncct']['sha256'] == prior_item['source_sha256'],
                f'authorized NCCT identity changed for {case_id}')

        cache_metadata = Path(item['scta']['cache_metadata_path']).resolve(strict=True)
        require(sha256(cache_metadata) == item['scta']['cache_metadata_sha256'],
                f'V5 geometry metadata identity changed for {case_id}')
        metadata = json.loads(cache_metadata.read_text(encoding='utf-8'))
        require(metadata['cache_sha256'] == item['scta']['cache_sha256'],
                f'V5 cache geometry binding changed for {case_id}')
        grid = valid_support(source, metadata['bounds_dhw'])
        recorded_shape = np.asarray(prior_item['selection_metadata']['native_ras_shape_xyz'])
        recorded_bounds = np.asarray(prior_item['selection_metadata']['effective_input_crop_native_bounds_xyz'])
        recomputed_bounds = np.column_stack((grid['lo'], grid['hi']))
        require(np.array_equal(grid['native_shape_ras'], recorded_shape)
                and np.allclose(recomputed_bounds, recorded_bounds, atol=1e-6, rtol=0),
                f'Val40 physical classifier support differs from the prior coverage receipt for {case_id}')

        prior_cache = Path(prior_item['prior_cache_path']).resolve(strict=True)
        require(prior_cache.parent == PRIOR_CACHE_ROOT.resolve()
                and sha256(prior_cache) == prior_item['prior_cache_sha256'],
                f'aortic prior cache identity changed for {case_id}')
        with np.load(prior_cache, allow_pickle=False) as data:
            mask, prior_affine = data['mask'], data['affine']
        mask_sha = hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
        require(mask.dtype == np.bool_ and int(mask.sum()) == prior_item['prior_voxels']
                and mask_sha == prior_item['prior_mask_sha256'],
                f'aortic hard-mask identity changed for {case_id}')

        mapping = np.linalg.solve(grid['native_affine_ras'], prior_affine)
        points = nib.affines.apply_affine(mapping, np.argwhere(mask))
        inside_axis = (points >= grid['lo']) & (points <= grid['hi'])
        inside = inside_axis.all(axis=1)
        count = int(inside.sum())
        require(count == int(prior_item['prior_intersection_voxels']),
                f'physical prior intersection count differs for {case_id}')
        half_extent = np.abs(mapping[:3, :3]).sum(axis=1) / 2
        contacts_left = inside_axis & (points <= grid['lo'] + half_extent + 1e-5)
        contacts_right = inside_axis & (points >= grid['hi'] - half_extent - 1e-5)
        touches_boundary = bool((inside & (contacts_left | contacts_right).any(axis=1)).any())
        require(touches_boundary == bool(prior_item['selection_metadata']['touches_classifier_boundary']),
                f'physical boundary-contact identity differs for {case_id}')
        coverage_rows.append({
            'case_id': case_id, 'label': int(item['label']), 'coverage': float(inside.mean()),
            'prior_voxels': int(mask.sum()), 'intersection_voxels': count,
            'reused_intersection_voxels': int(prior_item['prior_intersection_voxels']),
            'spacing_z_mm': float(item['spacing_z_mm']), 'native_ras_shape_xyz': grid['native_shape_ras'].tolist(),
            'support_bounds_ras': recomputed_bounds.tolist(),
            'touches_classifier_boundary': touches_boundary,
            'ncct_sha256': item['ncct']['sha256'], 'v5_cache_metadata_sha256': item['scta']['cache_metadata_sha256'],
            'v5_cache_sha256': item['scta']['cache_sha256'],
            'aorta_prior_cache_sha256': prior_item['prior_cache_sha256'],
        })

    coverage_by_id = {row['case_id']: row for row in coverage_rows}
    group_analysis = {}
    for group in ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9'):
        predictions = read_rows(RUNS / 'full' / group / 'val_ensemble_predictions.csv')
        require(len(predictions) == 40 and {row['case_id'] for row in predictions} == set(authorized),
                f'Val40 prediction identity mismatch for {group}')
        prediction_by_id = {row['case_id']: row for row in predictions}
        errors_by_id = {}
        for case_id, item in authorized.items():
            prediction = prediction_by_id[case_id]
            require(int(prediction['label']) == int(item['label']), f'Val40 label mismatch for {group}/{case_id}')
            errors_by_id[case_id] = int(int(prediction['predicted_label_0_5']) != int(item['label']))
        ordered_ids = sorted(authorized)
        errors = [errors_by_id[case_id] for case_id in ordered_ids]
        coverages = [coverage_by_id[case_id]['coverage'] for case_id in ordered_ids]
        attention = attention_values(group, set(authorized))
        correlations = {}
        attention_case_rows = {}
        for key in attention[next(iter(attention))]:
            scores = [attention[case_id][key] for case_id in sorted(authorized)]
            correlations[key] = correlation(coverages, scores)
            attention_case_rows[key] = scores
        group_analysis[group] = {
            'n': 40, 'errors': int(sum(errors)),
            'coverage_vs_error_spearman': correlation(coverages, errors),
            'coverage_vs_normalized_effective_n_spearman': correlations,
            'case_ids': ordered_ids,
            'error_by_case': {case_id: errors[index] for index, case_id in enumerate(sorted(authorized))},
            'normalized_effective_n_by_case': {
                key: {case_id: attention[case_id][key] for case_id in ordered_ids}
                for key in attention_case_rows
            },
        }

    coverages = np.asarray([row['coverage'] for row in coverage_rows], dtype=np.float64)
    output = {
        'status': 'COMPLETE', 'at_bjt': now(), 'cohort': 'authorized Val40 only',
        'method': 'recomputed NCCT aortic-prior voxel centers against classifier physical support from source NIfTI geometry and verified V5 bounds_dhw',
        'coverage_summary': {
            'n': 40, 'mean': float(coverages.mean()), 'min': float(coverages.min()),
            'p10': float(np.quantile(coverages, .10)), 'median': float(np.median(coverages)),
            'p90': float(np.quantile(coverages, .90)), 'max': float(coverages.max()),
            'below_0_90': int(np.sum(coverages < .90)),
            'touching_classifier_boundary': int(sum(row['touches_classifier_boundary'] for row in coverage_rows)),
        },
        'reused_intersection_count_match': all(
            row['intersection_voxels'] == row['reused_intersection_voxels'] for row in coverage_rows),
        'groups': group_analysis, 'cases': coverage_rows,
        'authorization': {'queue_sha256': queue['queue_sha256'], 'cases': 40,
                          'old_Test200_accessed': False, 'new_Test80_accessed': False},
        'limitation': 'Val40 coverage and attention correlations are descriptive only and use a small single development cohort.',
    }
    atomic_json(RESULTS / 'coverage_reaudit.json', output)
    print(json.dumps({'status': output['status'], 'summary': output['coverage_summary'],
                      'reused_intersection_count_match': output['reused_intersection_count_match']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
