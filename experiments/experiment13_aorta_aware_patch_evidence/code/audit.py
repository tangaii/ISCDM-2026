"""Validate the frozen source/cache closure and prepare only compact patch weights."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import os
from pathlib import Path
import signal
import time

import nibabel as nib
import numpy as np

from geometry import (MASK_PROTOCOL, REGION_PROTOCOL, VIEW_PROTOCOL, canonical_geometry, crop_geometry,
                      image_forms_match, project_prior, region_weights, same_native, unpack_mask)
from resources import disk_free, memory
from settings import (COUNTS, DATA, DHW, E07, E08, E10, E11, E12, FLEXICT, FLEXICT_SHA, FREEZE, GIB,
                      GRID, NAMES, PRIOR_ROOT, PROJECT, PROTOCOL, ROOT, SAFE_MANIFEST, SELECTED, SYSTEM_C,
                      append_summary, atomic_json, cohort, digest, drop_stream, identity,
                      ncct_path, now, read_json, sha256, validate_identity)

G0 = E11 / 'runs/G0'
OLD_EVAL = ROOT / 'configs/historical_evaluation_freeze.json'
SEGMENTATION = 'totalsegmentator-2.11.0-aorta-fast-on-E07-2mm-NCCT-v1'
STOP = False


def require(truth, detail):
    if not truth:
        raise ValueError(detail)


def stop(*_):
    global STOP
    STOP = True


def resource_check():
    if STOP or time.time() >= FREEZE - 90:
        raise InterruptedError('audit safety stop')
    if memory()['current'] >= 115 * GIB or disk_free() < 50 * GIB:
        raise InterruptedError('audit resource safety stop')


def registry(split, domain, rows):
    path = G0 / f'{split}-{domain}.json'
    manifest = read_json(path)
    require(manifest['status'] == 'COMPLETE' and manifest['n'] == len(rows)
            and manifest['split'] == split and manifest['domain'] == domain
            and manifest['physical_protocol'] == VIEW_PROTOCOL
            and set(manifest['cases']) == set(rows), f'invalid E11 registry {split}/{domain}')
    return manifest['cases'], identity(path, sha256(path))


def check_array(domain, split, case, cache, source, bounds):
    exp = E08 if domain == 'NCCT' else E10
    path = exp / f'runs/G0_preparation/classifier_1p5mm/{split}/{domain}/{case}.npy'
    # Certain E11 V5 repairs live under E11 with a precisely bound cache identity.
    if Path(cache['path']) != path.resolve():
        repaired = Path(cache['path'])
        require(domain == 'V5' and repaired.is_relative_to(G0 / 'v5_repairs') and case in repaired.name,
                f'unauthorized cache path {repaired}')
        path = repaired
    side = path.with_suffix('.json')
    if not side.is_file() and domain == 'V5':
        side = path.with_name(path.name + '.json')
    meta = read_json(side)
    require(meta['source_path'] == source['path']
            and meta['source_stamp'] == [source['size'], source['mtime_ns']]
            and meta['bounds_dhw'] == bounds and meta['shape_dhw'] == list(DHW)
            and meta['dtype'] == 'float32' and meta['cache_sha256'] == cache['sha256'],
            f'cache sidecar mismatch for {domain}/{case}')
    validate_identity(path, cache)
    with path.open('rb') as stream:
        array = np.load(stream, allow_pickle=False)
        require(array.shape == DHW and array.dtype == np.float32 and np.isfinite(array).all(),
                f'invalid cached HU array for {domain}/{case}')
        for axis, (lo, hi) in enumerate(bounds):
            faces = np.moveaxis(array, axis, 0)
            require((faces[:lo] == -1000).all() and (faces[hi:] == -1000).all(),
                    f'non-air cache padding for {domain}/{case}')
        drop_stream(stream)
    return meta


def verify_v5(split, case, current_ncct, source, item, weights, prior_weights, meta):
    gen = item['generation']
    if 'native' in gen:
        parent = E10 / 'runs/G1_generation' / ('output_test' if split == 'test' else 'output_dev')
        expected = parent / f'{case}_enhance.nii.gz'
        native, side = Path(gen['native']['path']), Path(gen['sidecar']['path'])
        require(native == expected and side == Path(str(expected) + '.json'),
                f'unexpected archived V5 path for {case}')
        validate_identity(side, gen['sidecar'])
        info = read_json(side)
        require(info['source'] == {k: v for k, v in source.items() if k != 'sha256'}
                and info['weights_sha256'] == {k: v['sha256'] for k, v in weights.items()}
                and info['output_sha256'] == gen['native']['sha256'] and info['status'] == 'COMPLETE'
                and info['recipe'] == 'aorta-v5-residual-3d-2mm-v1' and info['dtype'] == 'int16'
                and info['shape_xyz'] == list(current_ncct.shape)
                and np.allclose(info['affine'], current_ncct.affine, atol=1e-5, rtol=0),
                f'V5 native provenance mismatch for {case}')
        seen = native.is_file()
        if seen:
            validate_identity(native, gen['native'])
            volume = nib.load(native, mmap=True)
            require(same_native(current_ncct, volume) and image_forms_match(current_ncct, volume)
                    and volume.get_data_dtype() == np.int16
                    and (volume.dataobj.slope, volume.dataobj.inter) == (1, 0),
                    f'V5 and NCCT native NIfTI geometry/HU mismatch for {case}')
        return 'native_verified' if seen else 'audited_native_sidecar'
    require(gen['source'] == source and gen['weights'] == {**weights, **prior_weights}
            and gen['prior']['source'] == source
            and gen['shape'] == list(current_ncct.shape)
            and np.allclose(gen['affine'], current_ncct.affine, atol=1e-5, rtol=0)
            and gen['dtype'] == 'int16' and len(gen['native_hu_sha256']) == 64
            and item['comparison']['bitwise_equal'] is True,
            f'invalid direct-generation native identity for {case}')
    return 'verified_E11_native_HU_lineage'


def verified_prior(case, source, required_weights):
    path = PRIOR_ROOT / f'{case}.json'
    record = read_json(path)
    cache = Path(record['cache']['path'])
    bases = (E10 / 'runs/G1_generation/prior_cache', E10 / 'runs/G1_generation/prior_cache_test', PRIOR_ROOT)
    require(cache.parent in bases and cache.name in (f'{case}.npz', f'{case}_plain_0000.npz'),
            f'unexpected prior cache path for {case}')
    require(record['source'] == source and record['segmentation']['version'] == SEGMENTATION
            and record['segmentation']['weights'] == required_weights, f'NCCT-only prior lineage mismatch for {case}')
    validate_identity(cache, record['cache'])
    with np.load(cache, allow_pickle=False) as arrays:
        mask, affine = arrays['mask'], arrays['affine']
        prior_signature = str(arrays['signature'].item()) if 'signature' in arrays else None
    require(mask.dtype == np.bool_ and list(mask.shape) == record['shape'] and mask.any()
            and np.array_equal(affine, record['affine']) and np.isfinite(affine).all()
            and int(mask.sum()) == record['mask_voxels']
            and hashlib.sha256(np.ascontiguousarray(mask)).hexdigest() == record['hard_mask_sha256'],
            f'prior mask/affine corruption for {case}')
    return mask, affine, record, identity(path, sha256(path)), prior_signature


def run_pair(split, case, row, plain, synth, weights, prior_weights, lineage):
    resource_check()
    require(all(plain[key] == synth[key] for key in ('source', 'bounds', 'label', 'spacing_z', 'case_id'))
            and plain['label'] == row['label'] and plain['case_id'] == case, 'cache pair disagrees with cohort')
    source = validate_identity(ncct_path(split, case), plain['source'])
    volume = nib.load(source['path'], mmap=True)
    require(len(volume.shape) == 3 and np.isfinite(volume.affine).all(), 'invalid NCCT NIfTI header')
    shape, native_affine, spacing = canonical_geometry(volume)
    bounds = crop_geometry(shape, spacing)[-1]
    require(bounds == plain['bounds'] and np.isclose(spacing[2], plain['spacing_z'], atol=1e-6, rtol=0)
            and np.isclose(spacing[2], row['spacing_z'], atol=1e-4, rtol=0), 'physical crop/spacing mismatch')
    meta_n = check_array('NCCT', split, case, plain['cache'], source, bounds)
    meta_v = check_array('V5', split, case, synth['cache'], source, bounds)
    require(meta_n['native_shape_xyz'] == list(shape)
            and np.allclose(meta_n['native_affine_ras'], native_affine, atol=1e-5, rtol=0)
            and np.allclose(meta_n['spacing_xyz'], spacing, atol=1e-6, rtol=0)
            and all(meta_v.get(k) == v for k, v in lineage.items()), 'NCCT affine or V5 frozen recipe mismatch')
    v5_mode = verify_v5(split, case, volume, source, synth, weights, prior_weights, meta_v)
    mask_2mm, affine, prior, prior_side, prior_signature = verified_prior(case, source, prior_weights)
    packed = E10 / f'runs/G5_aorta_delta/masks/{split}/{case}.npz'
    match = None
    if packed.is_file():
        mask, mask_bits = unpack_mask(packed)
        side = packed.with_suffix('.json')
        info = read_json(side)
        require(info['protocol'] == MASK_PROTOCOL and info['input_dhw'] == list(DHW)
                and info['source_identity'] == {k: v for k, v in source.items() if k != 'sha256'}
                and info['bounds_dhw'] == bounds and info['native_shape_xyz'] == list(shape)
                and np.allclose(info['native_affine'], native_affine, atol=1e-5, rtol=0)
                and info['covered_voxels'] == int(mask.sum()) and info['packed_mask_sha256'] == mask_bits,
                'packed E10 mask identity/geometry mismatch')
        require(info['prior_sha256'] == prior['cache']['sha256']
                and info['prior_signature'] == prior_signature,
                'E10 packed mask and verified NCCT prior have different origins')
        match = {'packed': identity(packed, sha256(packed)), 'sidecar': identity(side, sha256(side)),
                 'mask_bits_sha256': mask_bits}
    else:
        mask, prior_bounds = project_prior(mask_2mm, affine, shape, native_affine, spacing)
        require(prior_bounds == bounds, 'prior projection bounds mismatch')
    regions, voxel_counts = region_weights(mask, bounds)
    result = {'case_id': case, 'row': {k: v for k, v in row.items() if k != 'source_cta'},
              'ncct': plain['cache'], 'v5': synth['cache'],
              'source': source, 'bounds': bounds, 'native_shape_xyz': list(volume.shape),
              'native_affine': volume.affine.tolist(), 'v5_geometry_source': v5_mode,
              'v5_origin': synth['generation'], 'prior_source_sha256': prior['source']['sha256'],
              'prior': prior['cache'], 'prior_manifest': prior_side, 'prior_mask_sha256': prior['hard_mask_sha256'],
              'packed_mask': match, 'roi_voxels': voxel_counts[0], 'peri_voxels': voxel_counts[1],
              'region_weights_sha256': hashlib.sha256(regions.tobytes()).hexdigest()}
    return result, regions


def gzip_integrity(path, expected_bytes):
    seen = 0
    with path.open('rb') as source, gzip.GzipFile(fileobj=source) as data:
        offset = 0
        while block := data.read(8 * 1024 * 1024):
            seen += len(block)
            current = source.tell()
            if current - offset >= 8 * 1024 * 1024:
                drop_stream(source, offset, current - offset)
                offset = current
        drop_stream(source)
    if seen < expected_bytes or seen >= expected_bytes + 4096:
        raise ValueError(f'unexpected decompressed NIfTI byte count {seen} vs {expected_bytes}')
    return seen


def run_teacher(case, row, plain, v5):
    resource_check()
    path = DATA / 'train/enhance' / f'{case}_enhance.nii.gz'
    require(str(path) == row['source_cta'] and path.resolve(strict=True) == path,
            'CTA is not the authorized original cohort file')
    proof = E07 / f'runs/G2_madunet/cache/train/{case}.json'
    reference = read_json(proof)
    signature = reference['signature']
    record = identity(path, sha256(path))
    require(reference['status'] == 'COMPLETE'
            and (PROJECT / reference['target_path']) == path
            and (PROJECT / reference['source_path']) == Path(plain['source']['path'])
            and signature['split'] == 'train' and signature['case_id'] == case
            and signature['source_sha256'] == plain['source']['sha256']
            and signature['target_sha256'] == record['sha256']
            and row['registration_pass'] and row['qc_pass'],
            'original CTA/NCCT identity or dataset registration QC failed')
    require(record['sha256'] != v5['generation'].get('native', {}).get('sha256')
            and record['sha256'] != plain['source']['sha256'], 'CTA hash duplicates one of the input images')
    a, b = nib.load(plain['source']['path']), nib.load(path)
    require(same_native(a, b) and b.get_data_dtype() == np.int16
            and np.isfinite([b.dataobj.slope, b.dataobj.inter]).all(), 'raw CTA is off the NCCT lattice or invalid HU')
    cshape, caffine, spacing = canonical_geometry(b)
    require(np.allclose(caffine, canonical_geometry(a)[1], atol=1e-5, rtol=0)
            and crop_geometry(cshape, spacing)[-1] == plain['bounds'], 'CTA is not on the classifier crop')
    size = int(np.prod(b.shape)) * b.get_data_dtype().itemsize + int(b.dataobj.offset)
    decoded_bytes = gzip_integrity(path, size)
    # At least the exact original CTA registered grid, archived measured registration QC
    # and gzip stream are independently checked. No reference ROI is read.
    return {'cta': record, 'paired_source': plain['source'], 'original_cta_e07_manifest': identity(proof, sha256(proof)),
            'native_equal_shape': list(b.shape), 'affine': b.affine.tolist(), 'bounds': plain['bounds'],
            'int16_payload_crc_verified': True, 'decompressed_bytes': decoded_bytes,
            'selected_registration_pass': row['registration_pass'], 'selected_qc_pass': row['qc_pass']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev', 'teacher', 'historical'))
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    begin = time.monotonic()
    teacher = args.stage == 'teacher'
    old = args.stage == 'historical'
    if old:
        frozen = read_json(OLD_EVAL)
        if (frozen['protocol_sha256'] != sha256(PROTOCOL)
                or frozen.get('final_config_sha256') != sha256(ROOT / 'configs/final_system.json')
                or frozen.get('deployment_selection_record_sha256') != sha256(ROOT / 'results/final_selection.json')):
            raise RuntimeError('historical data are gated on a sealed Val40-only deployment selection')
    splits = ('train',) if teacher else ('test',) if old else ('train', 'val')
    audit_path = ROOT / 'results' / (f'{args.stage}_audit.json' if args.stage != 'dev' else 'audit.json')
    token_path = ROOT / 'cache' / ('old_test_region_token_masks.npz' if old else 'region_token_masks.npz')
    audit = {'stage': args.stage, 'started': now(), 'status': 'RUNNING', 'splits': {},
             'scope': 'E10 allowlist only; new_Test80 untouched', 'region_protocol': REGION_PROTOCOL,
             'grid_dhw': GRID, 'errors': {}, 'teacher': {'status': 'PENDING'} if not teacher else None}
    atomic_json(audit_path, audit)
    tasks = {}
    compact = {}
    try:
        resource_check()
        declared = read_json(SYSTEM_C)['weights']
        roles = ['flexict', 'v2', 'v4', 'v5_refiner', 'totalseg_crop', 'totalseg_fast']
        references = {r: declared[r] for r in roles}
        if not teacher:
            for ref in references.values():
                require(sha256(ref['path']) == ref['sha256'], f'frozen weight SHA mismatch: {ref["path"]}')
            require(references['flexict'] == {'path': str(FLEXICT), 'sha256': FLEXICT_SHA},
                    'unexpected official FlexiCT checkpoint')
        audit['weights'] = references
        v5_weights = {k: references[k] for k in ('v2', 'v4', 'v5_refiner')}
        prior_weights = {k: references[k] for k in ('totalseg_fast', 'totalseg_crop')}
        lineage = {'protocol': VIEW_PROTOCOL, 'generator_sha256': hashlib.sha256(
            ':'.join(x['sha256'] for x in v5_weights.values()).encode()).hexdigest(),
            'refiner_sha256': references['v5_refiner']['sha256'], 'inference_batch_size': 96, 'restoration': 'full'}
        audit['cohort_references'] = {'selected_cases': str(SELECTED), 'allowlist': identity(SAFE_MANIFEST, sha256(SAFE_MANIFEST))}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for split in splits:
                rows = cohort(split)
                plain, plain_ref = registry(split, 'NCCT', rows)
                synth, synth_ref = registry(split, 'V5', rows)
                split_result = {'name': NAMES[split], 'n_expected': COUNTS[split], 'cases': {},
                                'authorized_rows_sha256': digest(rows), 'registry': [plain_ref, synth_ref],
                                'labels': dict(Counter(str(r['label']) for r in rows.values())),
                                'hospitals': dict(Counter(r['hospital'] for r in rows.values()))}
                audit['splits'][split] = split_result
                for case, row in rows.items():
                    call = (case, row, plain[case], synth[case]) if teacher else (
                        split, case, row, plain[case], synth[case], v5_weights, prior_weights, lineage)
                    tasks[pool.submit(run_teacher if teacher else run_pair, *call)] = (split, case)
            for done, future in enumerate(as_completed(tasks), 1):
                split, case = tasks[future]
                try:
                    result = future.result()
                    if not teacher:
                        result, weights = result
                        compact[split, case] = weights
                    audit['splits'][split]['cases'][case] = result
                except Exception as error:
                    audit['errors'][f'{split}/{case}'] = f'{type(error).__name__}: {error}'
                if done % 25 == 0 or done == len(tasks):
                    print(args.stage, f'{done}/{len(tasks)}', 'errors', len(audit['errors']), flush=True)
        audit['status'] = 'PASS' if not audit['errors'] else 'FAIL'
        if not teacher and audit['status'] == 'PASS':
            order = sorted(compact)
            temp = token_path.with_name(f'.{token_path.name}.{os.getpid()}.tmp.npz')
            np.savez_compressed(temp, split=[s for s, _ in order], case_id=[c for _, c in order],
                                weights=np.stack([compact[k] for k in order]), grid=GRID,
                                region_protocol=REGION_PROTOCOL)
            temp.replace(token_path)
            audit['token_weights'] = identity(token_path, sha256(token_path))
            audit['cache_lineage_sha256'] = digest({s: audit['splits'][s]['cases'] for s in splits})
            if args.stage == 'dev':
                teacher_report = ROOT / 'results/teacher_audit.json'
                audit['teacher'] = {'status': read_json(teacher_report)['status'] if teacher_report.is_file() else 'PENDING',
                                    'record': str(teacher_report)}
                atomic_json(ROOT / 'provenance.json', {'audit': str(audit_path), 'protocol': identity(PROTOCOL, sha256(PROTOCOL)),
                    'official_weights': references, 'E10_negative_result': {'G5-A_AUROC': .99750, 'G5-B_AUROC': .98875,
                    'source': str(E10 / 'report.md')}, 'E09_physical_view': VIEW_PROTOCOL, 'region_weights': audit['token_weights'],
                    'E12_baseline': identity(SYSTEM_C, sha256(SYSTEM_C)), 'scope': audit['scope']})
        if teacher:
            audit['teacher'] = {'status': audit['status'], 'cohort': 'Train158', 'origin': str(DATA / 'train/enhance'),
                                'registration': 'native NCCT shape, spacing, affine and classifier bounds matched; curated registration QC',
                                'full_gzip_crc': True if audit['status'] == 'PASS' else 'checked for passing cases'}
    except Exception as error:
        audit['status'] = 'FAIL'
        audit['errors']['pipeline'] = f'{type(error).__name__}: {error}'
        print(audit['errors']['pipeline'], flush=True)
    audit['finished'] = now()
    audit['seconds'] = time.monotonic() - begin
    atomic_json(audit_path, audit)
    if args.stage == 'dev' and audit['status'] == 'PASS':
        append_summary('实验13 AAER 协议冻结与 Train158、Val40 审计完成',
            '已建立 experiments/experiment13_aorta_aware_patch_evidence。正式协议为双卡、503/1208、每 seed 固定 600 次更新。'
            'Train158 与 Val40 的病例、标签、官方 FlexiCT-3D 权重、已存 NCCT/V5 分类缓存、物理裁剪、NIfTI 空间与 NCCT-only 主动脉谱系完成核验。'
            '已生成 1.5 mm 主动脉和 3–8 mm 周围环的软 Patch Token 权重。真实 CTA 核验单独执行。new_Test80 保持隔离。')
    return 0 if audit['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
