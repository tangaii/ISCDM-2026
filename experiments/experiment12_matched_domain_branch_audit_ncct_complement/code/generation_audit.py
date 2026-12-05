"""Check historical CTA metrics and measure matched local edges and enhancement."""
from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.ndimage import binary_dilation

from common import E11, ROOT, atomic_json, cases, read_json
from coverage_audit import authorized_source, view_geometry
from dual_domain_audit import file_record
from runtime import audited, drop, identity, sha256
from views import as_slices


RESULTS = ROOT / 'results'
ARCHIVE = E11 / 'results/generation'
DOMAINS = {'V5': ('base', 'V5'), 'G3-A': ('g3a', 'G3-A'), 'G4-D': ('G4-D', 'V5-G3A-fusion')}
METRICS = ('full_mae_hu', 'full_psnr_db', 'full_ssim_local_3d', 'roi_mae_hu', 'roi_psnr_db',
           'roi_ssim_local_3d', 'roi_4mm_mae_hu', 'roi_4mm_psnr_db', 'roi_4mm_ssim_local_3d')
QUANTILES = [.05, .25, .5, .75, .95]


def verify_record(record, checksum=False):
    path = Path(record['path'])
    if identity(path, sha256(path) if checksum else record['sha256']) != record:
        raise ValueError(f'archive identity mismatch: {path}')
    return path


def official_case_metrics(split, rows):
    directory = ARCHIVE / ('val-fusion' if split == 'val' else 'test-all')
    summary_path = directory / 'summary.json'
    summary = read_json(summary_path)
    if summary['status'] != 'COMPLETE' or summary['n'] != len(rows):
        raise ValueError(f'incomplete original generation audit: {directory}')
    expected = {row['id'] for row in rows}
    per_case = {}
    sidecars = {}
    for case in sorted(expected):
        path = directory / 'case' / f'{case}.json'
        item = read_json(path)
        if (item['case_id'] != case or not item['g3a_corrected_view_verified']
                or item['evaluation_sha256'] != summary['evaluation_sha256']):
            raise ValueError(f'original evaluation provenance differs: {path}')
        for reference in item['refs'].values():
            verify_record(reference)
        sidecars[case] = item
        per_case[case] = sha256(path)
    result = {}
    for name, (group, _) in DOMAINS.items():
        path = directory / f'{group}.csv'
        with path.open(newline='', encoding='utf-8-sig') as stream:
            values = list(csv.DictReader(stream))
        if len(values) != len(expected) or {r['case_id'] for r in values} != expected:
            raise ValueError(f'generation cohort differs: {path}')
        for item in values:
            archived = sidecars[item['case_id']]['candidate_metrics'][group]
            if any(float(item[key]) != archived[key] for key in METRICS):
                raise ValueError(f'generation case metrics differ: {name}/{item["case_id"]}')
        means = {key: float(np.mean([float(row[key]) for row in values])) for key in METRICS}
        if any(abs(value - summary['metrics'][group][key]) > 1e-8 for key, value in means.items()):
            raise ValueError(f'generation aggregate mismatch: {path}')
        result[name] = {'n': len(values), 'means': means, 'case_metrics': file_record(path)}
    return {'n': len(rows), 'systems': result, 'source': file_record(summary_path),
            'case_evaluation_sha256': per_case, 'evaluation': summary['evaluation'],
            'generation_weights': summary['generation_weights']}, sidecars


def reference_grids(split, case, archived, grid):
    shape = tuple(grid['valid_shape'])
    target = (shape, grid['valid_affine'])
    if split == 'val':
        cache_dir = E11 / 'runs/G1_shared/val'
        manifest = cache_dir / f'{case}.json'
        record = read_json(manifest)
        if any(record[key] != value for key, value in archived['refs'].items()):
            raise ValueError(f'Val40 cached truth provenance differs: {case}')
        cache = verify_record(record['cache'], checksum=True)
        with np.load(cache, allow_pickle=False) as data:
            affine = data['eval_affine']
            truth = nib.Nifti1Image(data['truth'], affine)
            roi = nib.Nifti1Image(data['roi'].astype(np.uint8), affine)
        identities = {'local_cache': record['cache'], 'manifest': file_record(manifest)}
    else:
        target_path = verify_record(archived['refs']['reference_target'], checksum=True)
        mask_path = verify_record(archived['refs']['reference_mask'], checksum=True)
        ref = nib.load(target_path, mmap=True)
        mask = nib.load(mask_path, mmap=True)
        if ref.shape != mask.shape or not np.allclose(ref.affine, mask.affine, rtol=0, atol=1e-5):
            raise ValueError(f'reference CTA and ROI geometry mismatch: {case}')
        # Only the predeclared, four-case historical panel reads reference CTA voxels.
        truth = nib.Nifti1Image(ref.get_fdata(dtype=np.float32, caching='unchanged'), ref.affine)
        roi = nib.Nifti1Image(np.asarray(mask.dataobj, dtype=np.uint8), mask.affine)
        identities = {key: archived['refs'][key] for key in ('reference_target', 'reference_mask')}
    truth_data = np.asarray(resample_from_to(truth, target, order=1, cval=np.nan).dataobj)
    roi_data = np.asarray(resample_from_to(roi, target, order=0).dataobj, dtype=bool)
    if not roi_data.any():
        raise ValueError(f'no matched ROI after resampling: {case}')
    return truth_data, roi_data, identities


def roi_cache(item, box):
    path = verify_record(item['cache'], checksum=True)
    raw = np.load(path, mmap_mode='r', allow_pickle=False)
    valid = raw[as_slices(item['bounds'])].transpose(2, 1, 0)
    out = np.array(valid[box], dtype=np.float32, copy=True)
    del valid, raw
    drop(path)
    return out


def distributions(values, roi, ncct, truth, edge, spacing):
    samples = values[roi]
    enhancement = (values - ncct)[roi]
    gradient = np.sqrt(sum(component**2 for component in np.gradient(values, *spacing)))
    truth_gradient = np.sqrt(sum(component**2 for component in np.gradient(truth, *spacing)))
    valid = edge & np.isfinite(truth_gradient)
    if not valid.any():
        raise ValueError('no valid finite reference edge samples')
    return {'roi_voxels': int(roi.sum()), 'local_edge_voxels': int(valid.sum()),
            'roi_hu_quantiles': np.quantile(samples, QUANTILES).tolist(),
            'roi_enhancement_vs_ncct_hu_quantiles': np.quantile(enhancement, QUANTILES).tolist(),
            'local_edge_magnitude_hu_per_mm_quantiles': np.quantile(gradient[valid], QUANTILES).tolist(),
            'local_edge_mae_vs_reference_hu_per_mm': float(np.abs(gradient[valid] - truth_gradient[valid]).mean())}


def local_panel(split, rows, archived):
    panel = [row for label in (0, 1) for row in [r for r in rows if int(r['label']) == label][:2]]
    views = {domain: audited(split, domain) for domain in ('NCCT', *(item[1] for item in DOMAINS.values()))}
    items = {}
    for row in panel:
        case = row['id']
        plain = views['NCCT'][case]
        grid = view_geometry(authorized_source(plain, split, case), plain['bounds'])
        truth, roi, refs = reference_grids(split, case, archived[case], grid)
        occupied = np.argwhere(roi)
        box = tuple(slice(max(0, int(lo) - 3), min(int(length), int(hi) + 4))
                    for lo, hi, length in zip(occupied.min(0), occupied.max(0), roi.shape))
        roi, truth = roi[box], truth[box]
        roi = roi & np.isfinite(truth)
        edge = roi ^ binary_dilation(roi)
        edge |= roi ^ ~binary_dilation(~roi)
        spacing = np.linalg.norm(grid['valid_affine'][:3, :3], axis=0)
        ncct = roi_cache(plain, box)
        results = {'reference_CTA': distributions(truth, roi, ncct, truth, edge, spacing)}
        sources = {'NCCT': plain['cache']}
        for name, (_, domain) in DOMAINS.items():
            item = views[domain][case]
            if any(item[key] != plain[key] for key in ('source', 'bounds', 'label')):
                raise ValueError(f'local measurement needs aligned paired data: {split}/{case}/{domain}')
            results[name] = distributions(roi_cache(item, box), roi, ncct, truth, edge, spacing)
            sources[name] = item['cache']
        items[case] = {'label': int(row['label']), 'spacing_mm': spacing.tolist(),
                       'sources': sources, 'reference': refs, 'results': results}
    groups = ('reference_CTA', *DOMAINS)
    mean = {name: {key: np.mean([value['results'][name][key] for value in items.values()], axis=0).tolist()
                   for key in next(iter(items.values()))['results'][name] if not key.endswith('voxels')}
            for name in groups}
    return {'n': len(items), 'n_per_label': 2, 'cases': items, 'case_equal_means': mean}


def main():
    splits = {}
    for split in ('val', 'test'):
        rows = cases(split)
        splits[split], items = official_case_metrics(split, rows)
        splits[split]['local_panel'] = local_panel(split, rows, items)
        print(f'Checked {split} generation metrics for {len(rows)} cases and local edges for 4.')
    atomic_json(RESULTS / 'generation_audit.json', {
        'status': 'COMPLETE_WITH_LIMITATIONS', 'splits': splits, 'local_quantiles': QUANTILES,
        'local_panel_rule': 'First two lexicographically sorted case IDs of each label per split.',
        'local_definition': 'Inner and outer one-voxel ROI boundary in the valid classifier crop. Edge is the Euclidean gradient magnitude in HU/mm. Enhancement is CTA HU minus matched NCCT HU in the ROI.',
        'reference': 'Val40 local truth cache; four old Test200 native reference CTA and ROI pairs.',
        'new_generation': False, 'new_test80_accessed': False, 'official_composite': None,
    })


if __name__ == '__main__':
    main()
