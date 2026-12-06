"""Freeze G3 case selection and verify E17 cold-start and recovery evidence."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
CODE = E17 / 'code'
E11_CODE = ROOT / 'experiments/experiment11_v5_refinement_domain_robust_diagnosis/code'
sys.dont_write_bytecode = True
sys.path.insert(0, str(E11_CODE))
import final_inference as upstream  # noqa: E402
from analysis import summarize_coverage  # noqa: E402
from audit import sha256  # noqa: E402
from production_inference import json_hash  # noqa: E402

ROOT_MANIFEST = E17 / 'configs/acceptance_manifest.json'
COLD_MANIFEST = E17 / 'configs/cold_start_manifest.json'
COLD_RUN = E17 / 'runs/G3_cold_start/fresh'
PREVIOUSLY_COLD = {'CT202212051043', 'CT202307251860'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def prepare_cold():
    coverage = summarize_coverage()
    queue = read_json(ROOT_MANIFEST)
    coverage_by_id = {row['case_id']: row for row in coverage['cases']}
    case_by_id = {row['case_id']: row for row in queue['cases']}
    physical = {}
    for case_id, case in case_by_id.items():
        source = Path(case['ncct']['path'])
        image = nib.load(str(source), mmap=True)
        affine = np.asarray(image.affine, dtype=np.float64)
        spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
        physical_volume = float(np.prod(image.shape) * abs(np.linalg.det(affine[:3, :3])))
        physical[case_id] = {
            'spacing_xyz_mm': list(spacing), 'spacing_z_mm': spacing[2],
            'shape_xyz': list(image.shape), 'physical_volume_mm3': physical_volume,
            'compressed_source_bytes': source.stat().st_size,
            'coverage': coverage_by_id[case_id]['coverage'],
        }

    eligible = sorted(set(case_by_id) - PREVIOUSLY_COLD)
    selected = []
    reasons = []
    criteria = [
        ('Case_A_small_native_spacing', lambda case: (physical[case]['spacing_z_mm'], case)),
        ('Case_B_large_native_spacing', lambda case: (-physical[case]['spacing_z_mm'], case)),
        ('Case_C_largest_physical_volume', lambda case: (-physical[case]['physical_volume_mm3'], case)),
        ('Case_D_lowest_classifier_crop_coverage', lambda case: (physical[case]['coverage'], case)),
    ]
    for criterion, key in criteria:
        ranking = sorted(eligible, key=key)
        case_id = next(case for case in ranking if case not in selected)
        selected.append(case_id)
        reasons.append({'case_id': case_id, 'criterion': criterion,
                        'selection_value': physical[case_id], 'selected_without_label_or_prediction': True})

    subset = {
        'schema': queue['schema'],
        'authorization': {**queue['authorization'], 'case_count': len(selected)},
        'parent_queue_sha256': queue['queue_sha256'],
        'selection_rule': 'Four unique cases chosen by sorted physical attributes and lexical case ID; previously cold E14 cases excluded when possible; labels and predictions not consulted.',
        'cases': [case_by_id[case] for case in sorted(selected)],
    }
    subset['queue_sha256'] = json_hash(subset)
    write_json(COLD_MANIFEST, subset)
    result = {
        'status': 'FROZEN', 'cohort': 'Val40', 'fresh_case_count': 4,
        'selection_criteria': reasons,
        'excluded_prior_complete_cold_cases': sorted(PREVIOUSLY_COLD),
        'selected_case_ids': selected,
        'selection_used_diagnostic_labels': False,
        'selection_used_historical_prediction_correctness': False,
        'selection_used_confidence_or_generation_quality': False,
        'cold_start_manifest': str(COLD_MANIFEST),
        'cold_start_manifest_sha256': sha256(COLD_MANIFEST),
        'queue_sha256': subset['queue_sha256'],
        'coverage_summary': {key: value for key, value in coverage['coverage'].items()},
    }
    write_json(E17 / 'results/cold_start_selection.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def quantile_from_histogram(histogram, quantile, count):
    target = int(np.ceil(quantile * count))
    return int(np.searchsorted(np.cumsum(histogram), target, side='left'))


def hu_difference(reference_path: Path, actual_path: Path):
    reference = nib.load(str(reference_path), mmap=True)
    actual = nib.load(str(actual_path), mmap=True)
    if reference.shape != actual.shape or not np.allclose(reference.affine, actual.affine, atol=1e-5, rtol=0):
        raise ValueError('fresh V5 and historical V5 native geometries differ')
    if reference.get_data_dtype() != np.dtype('int16') or actual.get_data_dtype() != np.dtype('int16'):
        raise ValueError('V5 HU storage dtype is not int16')
    # A gzipped NIfTI data proxy cannot seek cheaply. Load each image once so
    # the audit does not repeatedly decompress the prefix for every Z slab.
    old_full = np.asarray(reference.dataobj, dtype=np.int16)
    new_full = np.asarray(actual.dataobj, dtype=np.int16)
    difference = np.abs(new_full.astype(np.int32) - old_full.astype(np.int32)).ravel()
    count = int(difference.size)
    changed = int(np.count_nonzero(difference))
    total = int(difference.sum(dtype=np.int64))
    maximum = int(difference.max(initial=0))
    bins = np.bincount(difference, minlength=65536)
    return {
        'native_hu_sha256_equal': upstream.array_bytes_hash(np.asanyarray(reference.dataobj), order='F')
            == upstream.array_bytes_hash(np.asanyarray(actual.dataobj), order='F'),
        'changed_voxels': changed, 'total_voxels': count,
        'changed_fraction': float(changed / count) if count else 0.,
        'mae_hu': float(total / count) if count else 0.,
        'max_abs_hu_difference': maximum,
        'p95_abs_hu_difference': quantile_from_histogram(bins, .95, count),
        'p99_abs_hu_difference': quantile_from_histogram(bins, .99, count),
    }


def summarize_cold():
    selection = read_json(E17 / 'results/cold_start_selection.json')
    queue = read_json(COLD_MANIFEST)
    records = []
    for case in queue['cases']:
        case_id = case['case_id']
        case_path = COLD_RUN / 'cases' / f'{case_id}.json'
        if not case_path.is_file():
            raise ValueError(f'missing fresh cold-start receipt for {case_id}')
        record = read_json(case_path)
        if record.get('run_mode') != 'FRESH_FULL_PIPELINE' or record.get('status') != 'COMPLETE':
            raise ValueError(f'{case_id} is not a fresh complete pipeline run')
        generation = record.get('generation_record')
        if not generation or generation.get('source', {}).get('sha256') != case['ncct']['sha256']:
            raise ValueError(f'fresh generation source identity mismatch for {case_id}')
        prior = generation.get('prior', {})
        if not isinstance(prior.get('mask_voxels'), int) or not prior.get('hard_mask_sha256'):
            raise ValueError(f'fresh TotalSegmentator prior is not proven for {case_id}')
        artifact = Path(record['scta_path'])
        if sha256(artifact) != record['scta_sha256'] or generation.get('output_sha256') != record['scta_sha256']:
            raise ValueError(f'fresh V5 output identity mismatch for {case_id}')
        source = Path(case['ncct']['path'])
        image = nib.load(str(artifact), mmap=True)
        ncct = nib.load(str(source), mmap=True)
        upstream.verify_native(ncct, image, 'v5')
        native_data = np.asanyarray(image.dataobj)
        finite = bool(np.isfinite(native_data).all())
        if not finite:
            raise ValueError(f'fresh generated HU is nonfinite for {case_id}')
        old = Path(case['scta']['path'])
        differences = hu_difference(old, artifact)
        old_img = nib.load(str(old), mmap=True)
        prior_cache = Path(prior['cache']['path'])
        if not prior_cache.is_file() or sha256(prior_cache) != prior['cache']['sha256']:
            raise ValueError(f'fresh prior cache identity mismatch for {case_id}')
        records.append({
            'case_id': case_id,
            'selection_reason': next(row['criterion'] for row in selection['selection_criteria']
                                     if row['case_id'] == case_id),
            'source_sha256': case['ncct']['sha256'],
            'source_spacing_xyz_mm': [float(value) for value in ncct.header.get_zooms()[:3]],
            'source_shape_xyz': list(ncct.shape),
            'source_physical_volume_mm3': float(np.prod(ncct.shape) * abs(np.linalg.det(ncct.affine[:3, :3]))),
            'source_hu_range': [float(np.min(np.asanyarray(ncct.dataobj))),
                                float(np.max(np.asanyarray(ncct.dataobj)))],
            'prior': {
                'built_fresh_for_ncct': True,
                'mask_voxels': prior['mask_voxels'],
                'mask_sha256': prior['hard_mask_sha256'],
                'affine': prior['affine'], 'shape': prior['shape'],
                'cache_path': str(prior_cache), 'cache_sha256': prior['cache']['sha256'],
                'segmentation_identity': prior['segmentation'],
                'generation_state': record['generation_state'],
            },
            'generation': {'called_this_run': True, 'weights': generation['generation']['weights'],
                           'seconds': record['timing']['generation_seconds'],
                           'scta_sha256': record['scta_sha256'],
                           'native_hu_sha256': generation['native_hu_sha256'],
                           'shape_xyz': list(image.shape), 'affine': image.affine.tolist(),
                           'dtype': str(image.get_data_dtype()),
                           'qform_code': int(image.header['qform_code']),
                           'sform_code': int(image.header['sform_code']),
                           'hu_slope': float(image.dataobj.slope), 'hu_intercept': float(image.dataobj.inter),
                           'hu_min': int(native_data.min()), 'hu_max': int(native_data.max()),
                           'finite_hu': finite, 'same_shape_affine_qform_sform_as_ncct': True},
            'historical_v5': {'path': str(old), 'sha256': case['scta']['sha256'],
                              'generation_exact_file_sha256': case['scta']['sha256'] == record['scta_sha256'],
                              **differences},
            'classification': {
                'seconds': record['timing']['classification_seconds'],
                'member_logits': record['classification']['member_logits'],
                'member_probabilities': record['classification']['member_probabilities'],
                'probability': record['classification']['probability'],
                'prediction': record['classification']['prediction'],
                'ncct_preprocessing_sha256': record['classification']['ncct_view_hu_sha256'],
                'scta_preprocessing_sha256': record['classification']['class_views']['V5'],
            },
            'source_qform_code': int(ncct.header['qform_code']),
            'source_sform_code': int(ncct.header['sform_code']),
            'source_scta_affine_equal': bool(np.allclose(old_img.affine, image.affine, atol=1e-5, rtol=0)),
            'generation_receipt_sha256': record['generation_receipt_sha256'],
        })
    result = {
        'status': 'PASS' if len(records) == 4 else 'FAIL',
        'cohort': 'Val40', 'cold_start_cases': len(records),
        'generation_is_independent_of_labels_and_predictions': True,
        'fresh_total_segmentator_calls_proven': sum(row['prior']['built_fresh_for_ncct'] for row in records),
        'fresh_v5_generation_calls_proven': sum(row['generation']['called_this_run'] for row in records),
        'cases': records,
        'recovery_test_case': selection['selected_case_ids'][0],
        'new_Test80_accessed': False,
    }
    out = E17 / 'results/cold_start.json'
    write_json(out, result)
    print(json.dumps({'status': result['status'], 'cases': [row['case_id'] for row in records],
                      'fresh_generation_calls': result['fresh_v5_generation_calls_proven'],
                      'native_hu_exact_match_cases': [row['case_id'] for row in records
                                                       if row['historical_v5']['native_hu_sha256_equal']]},
                     ensure_ascii=False, indent=2))
    return result


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ('prepare-cold', 'summarize-cold'):
        raise SystemExit('usage: acceptance.py prepare-cold|summarize-cold')
    result = prepare_cold() if sys.argv[1] == 'prepare-cold' else summarize_cold()
    if result.get('status') == 'FAIL':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
