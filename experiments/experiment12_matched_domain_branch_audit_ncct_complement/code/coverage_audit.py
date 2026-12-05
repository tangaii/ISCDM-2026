"""Audit classifier crop coverage and subgroup performance on the fixed cohorts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import fisher_exact

from classification_metrics import metrics
from common import PROJECT, ROOT, atomic_json, cases, ncct_path, read_json, write_csv
from dual_domain_audit import file_record, system_c
from runtime import G0, audit_path, audited, checked_weights, identity, sha256
from views import DHW, SPACING, native_crop


RESULTS = ROOT / 'results'
PRIOR_ROOT = G0 / 'verified_priors'
PROVIDERS = ('Philips', 'Siemens', 'GE', 'Toshiba', 'Other')
THICKNESS_BINS = ('<=1 mm', '(1,2] mm', '>2 mm')
FLAGS = ('touches_classifier_boundary', 'touches_internal_crop_boundary',
         'native_z_boundary_contact', 'crop_z_span_below_90pct')


def equipment(value):
    name = value.split('] ', 1)[-1].upper()
    return next((provider for provider in PROVIDERS[:-1] if name.startswith(provider.upper())), 'Other')


def thickness(value):
    if value <= 1:
        return THICKNESS_BINS[0]
    if value <= 2:
        return THICKNESS_BINS[1]
    return THICKNESS_BINS[2]


def authorized_source(item, split, case):
    source = ncct_path(split, case).resolve(strict=True)
    if identity(source, item['source']['sha256']) != item['source']:
        raise ValueError(f'NCCT does not match the audited source: {split}/{case}')
    return source


def view_geometry(source, bounds):
    # Reproduce the geometry of views.physical_view from the NIfTI header only.
    image = nib.load(source, mmap=True)
    orientation = nib.orientations.io_orientation(image.affine)
    canonical = nib.orientations.axcodes2ornt(('R', 'A', 'S'))
    transform = nib.orientations.ornt_transform(orientation, canonical)
    axes = np.argsort(transform[:, 0])
    shape = np.asarray(image.shape)[axes]
    spacing = np.asarray(image.header.get_zooms()[:3])[axes]
    native_affine = image.affine @ nib.orientations.inv_ornt_aff(transform, image.shape)
    crop = native_crop(shape, spacing)
    start = np.array([part.start for part in crop])
    stop = np.array([part.stop for part in crop])
    cropped = stop - start
    factors = np.asarray(spacing, dtype=np.float64) / SPACING
    target_shape = np.array(DHW[::-1])
    resampled = np.maximum(1, np.rint(cropped * factors)).astype(int) if (
        np.abs(factors - 1) >= 1e-3).any() else cropped
    valid_shape = np.minimum(target_shape, resampled)
    trim = (resampled - valid_shape) // 2
    pad = (target_shape - valid_shape) // 2
    expected = np.column_stack((pad, pad + valid_shape))[::-1]
    if not np.array_equal(expected, bounds):
        raise ValueError(f'physical bounds differ from E11 audit: {source}')
    stride = np.divide(cropped - 1, resampled - 1, out=np.ones(3), where=resampled > 1)
    if np.any(stride <= 0):
        raise ValueError(f'degenerate classifier axis: {source}')
    first = start + trim * stride
    last = first + (valid_shape - 1) * stride
    valid_voxels = np.diag([*stride, 1.])
    valid_voxels[:3, 3] = first
    return {'native_shape': shape, 'native_affine': native_affine, 'native_spacing': spacing,
            'lo': np.maximum(start - .5, first - .5 * stride),
            'hi': np.minimum(stop - .5, last + .5 * stride),
            'valid_shape': valid_shape, 'valid_affine': native_affine @ valid_voxels}


def prior_coverage(split, row, item, prediction, prior_weights):
    case = row['id']
    source = authorized_source(item, split, case)
    grid = view_geometry(source, item['bounds'])
    manifest = PRIOR_ROOT / f'{case}.json'
    prior = read_json(manifest)
    cache = Path(prior['cache']['path'])
    if (prior['source'] != item['source'] or prior['segmentation']['weights'] != prior_weights
            or identity(cache, sha256(cache)) != prior['cache']):
        raise ValueError(f'NCCT aorta prior provenance mismatch: {split}/{case}')
    with np.load(cache, allow_pickle=False) as data:
        mask, affine = data['mask'], data['affine']
    if (mask.dtype != np.bool_ or list(mask.shape) != prior['shape']
            or not np.array_equal(affine, prior['affine'])
            or hashlib.sha256(np.ascontiguousarray(mask)).hexdigest() != prior['hard_mask_sha256']
            or int(mask.sum()) != prior['mask_voxels'] or not mask.any()):
        raise ValueError(f'NCCT hard-mask mismatch: {split}/{case}')
    mapping = np.linalg.solve(grid['native_affine'], affine)
    points = nib.affines.apply_affine(mapping, np.argwhere(mask))
    half_prior_extent = np.abs(mapping[:3, :3]).sum(axis=1) / 2
    lo, hi = grid['lo'], grid['hi']
    inside_axis = (points >= lo) & (points <= hi)
    inside = inside_axis.all(axis=1)
    contacts_left = inside_axis & (points <= lo + half_prior_extent + 1e-5)
    contacts_right = inside_axis & (points >= hi - half_prior_extent - 1e-5)
    touch = bool((inside & (contacts_left | contacts_right).any(axis=1)).any())
    internal_touch = bool((inside & ((contacts_left & (lo > -.4999)) |
                                     (contacts_right & (hi < grid['native_shape'] - .5001))).any(axis=1)).any())
    z = points[:, 2]
    half_z = half_prior_extent[2]
    z_min, z_max = z.min() - half_z, z.max() + half_z
    crop_z_span = max(0., min(z_max, hi[2]) - max(z_min, lo[2]))
    z_ratio = float(crop_z_span / (z_max - z_min))
    inferior = bool(z_min <= -.5 + 1e-5)
    superior = bool(z_max >= grid['native_shape'][2] - .5 - 1e-5)
    label = int(row['label'])
    if prediction[1] != label:
        raise ValueError(f'prediction label mismatch: {split}/{case}')
    p = float(prediction[0])
    spacing_z = float(row['spacing_z_nifti'])
    return {'split': split, 'case_id': case, 'label': label, 'equipment': equipment(row['equipment']),
            'equipment_raw': row['equipment'], 'hospital': row['hospital'], 'spacing_z_mm': spacing_z,
            'slice_bin': thickness(spacing_z), 'thick_at_least_3mm': spacing_z >= 3,
            'metadata_scan_coverage_mm': float(row['scan_coverage_mm']),
            'metadata_reference_aorta_z_span_mm': float(row['aorta_z_span_mm']),
            'native_ras_shape_xyz': json.dumps(grid['native_shape'].tolist()),
            'effective_input_crop_native_bounds_xyz': json.dumps(np.column_stack((lo, hi)).tolist()),
            'prior_voxels': int(mask.sum()), 'prior_intersection_voxels': int(inside.sum()),
            'prior_intersection_fraction': float(inside.mean()),
            'z_prior_mask_center_fraction': float(inside_axis[:, 2].mean()), 'z_aorta_span_fraction': z_ratio,
            'touches_classifier_boundary': touch, 'touches_internal_crop_boundary': internal_touch,
            'inferior_native_boundary_contact': inferior, 'superior_native_boundary_contact': superior,
            'native_z_boundary_contact': inferior or superior, 'crop_z_span_below_90pct': z_ratio < .90,
            'probability': p, 'prediction': int(p >= .5), 'error': int((p >= .5) != label),
            'source_sha256': item['source']['sha256'], 'prior_mask_sha256': prior['hard_mask_sha256'],
            'prior_cache_path': str(cache), 'prior_cache_sha256': prior['cache']['sha256'],
            'prior_manifest_sha256': sha256(manifest)}


def group_metrics(rows):
    y = [row['label'] for row in rows]
    if not y:
        return {**dict.fromkeys(('auroc', 'acc', 'sen', 'spe', 'f1')), 'n': 0, 'positives': 0, 'negatives': 0}
    result = metrics(y, [row['probability'] for row in rows])
    return {**{key: result[key] for key in ('n', 'tn', 'fp', 'fn', 'tp', 'auroc', 'acc', 'sen', 'spe', 'f1')},
            'positives': sum(y), 'negatives': len(y) - sum(y)}


def strata(rows, key, values):
    return {str(value): group_metrics([row for row in rows if row[key] == value]) for value in values}


def association(rows, flag):
    flagged = [row['error'] for row in rows if row[flag]]
    other = [row['error'] for row in rows if not row[flag]]
    table = [[sum(values), len(values) - sum(values)] for values in (flagged, other)]
    test = fisher_exact(table) if flagged and other else None
    return {'n': len(rows), 'table_errors_correct_flagged_then_other': table,
            'error_rate_flagged': float(np.mean(flagged)) if flagged else None,
            'error_rate_other': float(np.mean(other)) if other else None,
            'fisher_exact_p': float(test.pvalue) if test is not None else None,
            'odds_ratio': float(test.statistic) if test is not None and np.isfinite(test.statistic) else None,
            'flagged_case_ids': [row['case_id'] for row in rows if row[flag]],
            'flagged_error_ids': [row['case_id'] for row in rows if row[flag] and row['error']]}


def main():
    prior_weights = checked_weights(('totalseg_crop', 'totalseg_fast'))
    records, splits = [], {}
    for split in ('val', 'test'):
        prediction, _ = system_c(split)
        prediction_by_case = dict(zip(prediction['ids'], zip(prediction['probabilities'], prediction['labels'])))
        manifest = audited(split, 'NCCT')
        rows = [prior_coverage(split, row, manifest[row['id']], prediction_by_case[row['id']], prior_weights)
                for row in cases(split)]
        records.extend(rows)
        splits[split] = {'metrics': group_metrics(rows), 'equipment': strata(rows, 'equipment', PROVIDERS),
                         'hospital': strata(rows, 'hospital', sorted({row['hospital'] for row in rows})),
                         'slice_thickness': strata(rows, 'slice_bin', THICKNESS_BINS),
                         'at_least_3_mm': group_metrics([row for row in rows if row['thick_at_least_3mm']]),
                         'predictions': prediction['file'], 'ncct_manifest': file_record(audit_path(split, 'NCCT')),
                         'coverage_quantiles_0_10_50_90_100': {
                             key: np.quantile([row[key] for row in rows], [0, .1, .5, .9, 1]).tolist()
                             for key in ('prior_intersection_fraction', 'z_aorta_span_fraction',
                                         'z_prior_mask_center_fraction')},
                         'flags': {flag: sum(row[flag] for row in rows) for flag in FLAGS},
                         'error_association': {flag: association(rows, flag) for flag in FLAGS}}
    case_csv = RESULTS / 'coverage_cases.csv'
    write_csv(case_csv, records)
    atomic_json(RESULTS / 'coverage_audit.json', {'status': 'COMPLETE', 'system': 'System C',
                'threshold': .5, 'cohort': file_record(PROJECT / 'selected_cases.csv'),
                'weights': prior_weights, 'case_file': file_record(case_csv), 'splits': splits,
                'definitions': {'intersection': '2 mm NCCT prior voxel centers inside valid classifier support',
                                'z_span': 'overlap of prior voxel extent and crop along canonical Z',
                                'boundary': 'prior voxel center within its projected half-voxel extent of a face',
                                'suspected_scan_range_insufficiency': 'prior touches inferior or superior native NCCT Z edge',
                                'thickness': 'NIfTI Z spacing used as a proxy for slice thickness',
                                'fisher': 'two-sided, unadjusted exploratory comparisons'},
                'new_test80_accessed': False})
    print(f'Coverage audit complete, {len(records)} cases.')


if __name__ == '__main__':
    main()
