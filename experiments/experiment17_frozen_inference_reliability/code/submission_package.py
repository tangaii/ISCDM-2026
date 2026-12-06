"""Build and independently inspect one internal Val40 simulated submission ZIP."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import nibabel as nib
import numpy as np

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
G2 = E17 / 'runs/G2_val40'
QUEUE_PATH = E17 / 'configs/acceptance_manifest.json'
OUTPUT = E17 / 'runs/G5_submission/simulated_val40_submission.zip'
VERIFY_DIR = E17 / 'runs/G5_submission/.verify'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stream_member_to_file(archive, name, destination):
    digest = hashlib.sha256()
    with archive.open(name, 'r') as source, destination.open('wb') as target:
        while block := source.read(8 << 20):
            target.write(block)
            digest.update(block)
        target.flush()
        os.fsync(target.fileno())
    return digest.hexdigest()


def validate_nifti(path, source_path):
    generated = nib.load(str(path), mmap=True)
    source = nib.load(str(source_path), mmap=True)
    from sys import path as sys_path
    sys_path.insert(0, str(ROOT / 'experiments/experiment11_v5_refinement_domain_robust_diagnosis/code'))
    import final_inference as upstream
    upstream.verify_native(source, generated, 'v5')
    finite = True
    low = None
    high = None
    for start in range(0, generated.shape[2], 32):
        data = np.asanyarray(generated.dataobj[:, :, start:min(start + 32, generated.shape[2])])
        finite = finite and bool(np.isfinite(data).all())
        chunk_min = int(data.min())
        chunk_max = int(data.max())
        low = chunk_min if low is None else min(low, chunk_min)
        high = chunk_max if high is None else max(high, chunk_max)
    if not finite:
        raise ValueError(f'nonfinite HU values inside archive NIfTI {path.name}')
    return {'shape': list(generated.shape), 'affine': generated.affine.tolist(),
            'dtype': str(generated.get_data_dtype()), 'qform_code': int(generated.header['qform_code']),
            'sform_code': int(generated.header['sform_code']), 'slope': float(generated.dataobj.slope),
            'intercept': float(generated.dataobj.inter), 'hu_min': low, 'hu_max': high}


def build_and_verify():
    queue = read_json(QUEUE_PATH)
    manifest = read_json(G2 / 'inference_record.json')
    if manifest.get('status') != 'COMPLETE' or manifest.get('queue_sha256') != queue['queue_sha256']:
        raise ValueError('G5 requires the complete identity-matched E17 Val40 classifier run')
    if manifest.get('predictions_csv_sha256') != sha256(G2 / 'predictions.csv'):
        raise ValueError('G2 predictions CSV changed after the verified merge')
    cases = {row['case_id']: row for row in queue['cases']}
    if manifest.get('case_count') != len(cases) or set(manifest.get('case_ids', [])) != set(cases):
        raise ValueError('G5 source queue is not the complete authorized Val40 cohort')
    records = {}
    for case_id in cases:
        path = G2 / 'cases' / f'{case_id}.json'
        record = read_json(path)
        if (record.get('status') != 'COMPLETE' or record.get('run_mode') != 'VERIFIED_ARTIFACT_REPLAY'
                or record.get('scta_path') != cases[case_id]['scta']['path']
                or record.get('scta_sha256') != cases[case_id]['scta']['sha256']):
            raise ValueError(f'G5 artifact and probability do not share the exact V5 input for {case_id}')
        records[case_id] = record
    csv_path = G2 / 'predictions.csv'
    with csv_path.open(newline='', encoding='utf-8') as stream:
        predictions = list(csv.DictReader(stream))
    if len(predictions) != 40 or [row['case_id'] for row in predictions] != sorted(cases):
        raise ValueError('G5 internal prediction file is not an exact 40-case set')
    output_temp = OUTPUT.with_suffix('.zip.tmp')
    output_temp.parent.mkdir(parents=True, exist_ok=True)
    if output_temp.exists():
        output_temp.unlink()
    with zipfile.ZipFile(output_temp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        archive.write(csv_path, 'predictions.csv', compress_type=zipfile.ZIP_STORED)
        for case_id in sorted(cases):
            archive.write(cases[case_id]['scta']['path'], f'{case_id}_enhance.nii.gz',
                          compress_type=zipfile.ZIP_STORED)
    with output_temp.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(output_temp, OUTPUT)

    checks = {'status': 'PASS', 'case_count': 40, 'nifti_count': 40,
              'prediction_rows': len(predictions), 'duplicate_cases': 0,
              'missing_cases': [], 'extra_cases': [], 'nonfinite_probability_count': 0,
              'probability_out_of_range_count': 0, 'threshold_errors': 0,
              'csv_fields': [], 'zip_testzip_bad_member': None,
              'archive_sha256': sha256(OUTPUT), 'archive_bytes': OUTPUT.stat().st_size,
              'independent_nifti_checks': {},
              'contract': {'status': 'INTERNAL_SUBMISSION_CONTRACT_VERIFIED',
                           'csv_fields': ['case_id', 'predicted_label', 'probability'],
                           'filename_pattern': '{case_id}_enhance.nii.gz',
                           'official_submission_contract': 'NOT_CONFIRMED'}}
    with zipfile.ZipFile(OUTPUT, 'r') as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        expected_names = ['predictions.csv'] + [f'{case_id}_enhance.nii.gz' for case_id in sorted(cases)]
        if names != expected_names or len(names) != len(set(names)):
            raise ValueError('ZIP members are duplicated, missing, extra or not deterministically ordered')
        if any(name.startswith('/') or '..' in Path(name).parts or '\\' in name for name in names):
            raise ValueError('ZIP member has an absolute or unsafe path')
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f'ZIP CRC failed for {bad}')
        archived_csv = archive.read('predictions.csv').decode('utf-8')
        parsed = list(csv.DictReader(archived_csv.splitlines()))
        expected_fields = ['case_id', 'predicted_label', 'probability']
        if not parsed or list(parsed[0]) != expected_fields:
            raise ValueError('archive CSV has an unexpected internal schema')
        if len(parsed) != 40 or [row['case_id'] for row in parsed] != sorted(cases):
            raise ValueError('archive CSV cohort differs from the exact Val40 queue')
        checks['csv_fields'] = expected_fields
        for row in parsed:
            case_id = row['case_id']
            prob = float(row['probability'])
            pred = int(row['predicted_label'])
            target = records[case_id]['classification']
            if not np.isfinite(prob):
                checks['nonfinite_probability_count'] += 1
            if not 0. <= prob <= 1.:
                checks['probability_out_of_range_count'] += 1
            if pred != int(prob >= .5) or pred != target['prediction'] or prob != target['probability']:
                checks['threshold_errors'] += 1
        if checks['nonfinite_probability_count'] or checks['probability_out_of_range_count'] or checks['threshold_errors']:
            raise ValueError('archive CSV probability or threshold check failed')
        for case_id in sorted(cases):
            name = f'{case_id}_enhance.nii.gz'
            temporary = VERIFY_DIR / f'{case_id}_enhance.nii.gz'
            temporary.parent.mkdir(parents=True, exist_ok=True)
            archived_sha = stream_member_to_file(archive, name, temporary)
            expected_sha = cases[case_id]['scta']['sha256']
            if archived_sha != expected_sha:
                raise ValueError(f'ZIP member content SHA256 mismatch for {case_id}')
            checks['independent_nifti_checks'][case_id] = {
                **validate_nifti(temporary, cases[case_id]['ncct']['path']),
                'sha256': archived_sha,
            }
            temporary.unlink()
    checks['status'] = 'PASS'
    result_path = E17 / 'results/submission_acceptance.json'
    result_path.write_text(json.dumps(checks, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                           encoding='utf-8')
    print(json.dumps({key: value for key, value in checks.items()
                      if key not in ('independent_nifti_checks',)}, ensure_ascii=False, indent=2))
    return checks


if __name__ == '__main__':
    build_and_verify()
