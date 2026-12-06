"""Exercise production failure handling on isolated Val40-derived runs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zipfile

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
CODE = E17 / 'code'
PRODUCTION = CODE / 'production_inference.py'
CONFIG = E17 / 'configs/production_system.json'
DEPS = E17 / 'configs/dependencies.json'
ROOT_MANIFEST = E17 / 'configs/acceptance_manifest.json'
COLD_MANIFEST = E17 / 'configs/cold_start_manifest.json'
RECOVERY_MANIFEST = E17 / 'configs/recovery_case_manifest.json'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def child(action: str, manifest: Path, output: Path, state_path: Path) -> int:
    sys.path.insert(0, str(CODE))
    import production_inference as production

    upstream = production.upstream
    calls = 0
    error_text = None

    if action == 'classifier_transient':
        original = upstream.classify

        def classify_once_then_recover(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('injected transient classifier forward failure')
            return original(*args, **kwargs)

        upstream.classify = classify_once_then_recover
        mode = 'classify'
    elif action == 'classifier_permanent':
        def fail_classifier_every_time(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError('injected persistent classifier forward failure')

        upstream.classify = fail_classifier_every_time
        mode = 'classify'
    elif action == 'classifier_weight_load':
        original = upstream.load_model
        upstream_cfg, weights = upstream.verify_config(production.E12_CONFIG)
        last_member = upstream_cfg['classifier']['members'][-1]
        failing_weight = weights[last_member['role']]['path']

        def fail_one_member(path, device):
            nonlocal calls
            calls += 1
            if Path(path) == Path(failing_weight):
                raise FileNotFoundError('injected missing third System C member weight')
            return original(path, device)

        upstream.load_model = fail_one_member
        mode = 'classify'
    elif action == 'totalsegmentator_call':
        original = upstream.V5Pipeline.initialize_segmenter

        def initialize_then_fail_prediction(pipeline):
            original(pipeline)

            def fail_segmentation(*args, **kwargs):
                nonlocal calls
                calls += 1
                raise RuntimeError('injected TotalSegmentator prediction failure')

            pipeline.segment = fail_segmentation

        upstream.V5Pipeline.initialize_segmenter = initialize_then_fail_prediction
        mode = 'full'
    elif action == 'v5_components':
        def fail_v5_components(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError('injected V5 component inference failure')

        upstream.V5Pipeline.components = fail_v5_components
        mode = 'full'
    else:
        raise ValueError(f'unsupported child action: {action}')

    sys.argv = [str(PRODUCTION), '--mode', mode, '--manifest', str(manifest),
                '--config', str(CONFIG), '--output-dir', str(output), '--device', 'cuda:0',
                '--shard-index', '0', '--num-shards', '1']
    exit_code = 0
    try:
        production.main()
    except SystemExit as error:
        exit_code = int(error.code or 0)
    except BaseException as error:
        exit_code = 1
        error_text = f'{type(error).__name__}: {error}'
        print(error_text, file=sys.stderr, flush=True)
    finally:
        write_json(state_path, {'action': action, 'calls': calls,
                                'exit_code': exit_code, 'error': error_text})
    return exit_code


def run_child(action: str, manifest: Path, output: Path, state_path: Path):
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--child', action,
               '--manifest', str(manifest), '--output-dir', str(output), '--state', str(state_path)]
    environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    environment.pop('E17_ENABLE_TEST_INJECTION', None)
    process = subprocess.Popen(command, cwd=ROOT, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = 0
    while process.poll() is None:
        usage = Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
        if usage.is_file():
            peak = max(peak, int(usage.read_text().strip()))
        time.sleep(0.25)
    stdout, stderr = process.communicate()
    usage = Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
    if usage.is_file():
        peak = max(peak, int(usage.read_text().strip()))
    return {'returncode': process.returncode, 'stdout_tail': stdout[-1000:],
            'stderr_tail': stderr[-1000:], 'cgroup_peak_bytes': peak}


def make_subset(source_manifest: Path, output: Path, case_id: str | None = None) -> tuple[Path, dict]:
    source = json.loads(source_manifest.read_text(encoding='utf-8'))
    cases = source['cases']
    case = next((row for row in cases if row['case_id'] == case_id), cases[0])
    subset = copy.deepcopy(source)
    subset['authorization']['case_count'] = 1
    subset['parent_queue_sha256'] = source.get('parent_queue_sha256', source['queue_sha256'])
    subset['cases'] = [case]
    subset.pop('queue_sha256', None)
    subset['queue_sha256'] = json_hash(subset)
    path = output / 'manifests' / f'{case["case_id"]}_{source_manifest.stem}.json'
    write_json(path, subset)
    return path, case


def expected_failed_run(name: str, action: str, manifest: Path, case: dict, run_root: Path):
    output = run_root / name
    state_path = run_root / 'states' / f'{name}.json'
    process = run_child(action, manifest, output, state_path)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    case_receipt = output / 'cases' / f'{case["case_id"]}.json'
    artifact = output / 'scta' / f'{case["case_id"]}_enhance.nii.gz'
    no_publish = not (output / 'predictions.csv').exists()
    expected_error = 'FAILED_GENERATION after 2 attempts' if action in (
        'totalsegmentator_call', 'v5_components') else None
    error_ok = expected_error in (state.get('error') or '') if expected_error else bool(state.get('error'))
    check = {
        'name': name,
        'injected_boundary': action,
        'returncode': process['returncode'],
        'injected_calls': state['calls'],
        'error': state.get('error'),
        'case_receipt_written': case_receipt.is_file(),
        'artifact_written': artifact.is_file(),
        'csv_published': not no_publish,
        'cgroup_peak_bytes': process['cgroup_peak_bytes'],
        'stderr_tail': process['stderr_tail'].replace('\n', ' '),
    }
    check['pass'] = (process['returncode'] != 0 and state['calls'] >= 1 and error_ok
                     and not case_receipt.is_file() and no_publish)
    return check, process


def classifier_retry_probe(manifest: Path, case: dict, run_root: Path):
    output = run_root / 'classifier_retry'
    state_path = run_root / 'states/classifier_retry.json'
    process = run_child('classifier_transient', manifest, output, state_path)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    merge_command = [sys.executable, '-B', str(PRODUCTION), '--mode', 'classify',
                     '--manifest', str(manifest), '--config', str(CONFIG),
                     '--output-dir', str(output), '--device', 'cuda:0',
                     '--shard-index', '0', '--num-shards', '1', '--merge']
    merged = subprocess.run(merge_command, cwd=ROOT, capture_output=True, text=True)
    record_path = output / 'cases' / f'{case["case_id"]}.json'
    record = json.loads(record_path.read_text(encoding='utf-8')) if record_path.is_file() else {}
    result = {
        'name': 'transient_classifier_forward_retry',
        'injected_calls': state['calls'],
        'first_attempt_error': state.get('error'),
        'production_returncode': process['returncode'],
        'merge_returncode': merged.returncode,
        'classification_attempts': record.get('classification_attempts'),
        'classification_attempt_errors': record.get('classification_attempt_errors'),
        'probability': record.get('classification', {}).get('probability'),
        'csv_published': (output / 'predictions.csv').is_file(),
        'cgroup_peak_bytes': max(process['cgroup_peak_bytes'], 0),
        'stderr_tail': process['stderr_tail'].replace('\n', ' '),
    }
    result['pass'] = (process['returncode'] == 0 and merged.returncode == 0
                      and state['calls'] == 2 and result['classification_attempts'] == 2
                      and len(result['classification_attempt_errors'] or []) == 1
                      and result['csv_published'] and 0. <= result['probability'] <= 1.)
    return result, process


def classifier_permanent_failure_probe(manifest: Path, case: dict, run_root: Path):
    output = run_root / 'classifier_permanent_failure'
    state_path = run_root / 'states/classifier_permanent_failure.json'
    process = run_child('classifier_permanent', manifest, output, state_path)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    result = {
        'name': 'persistent_classifier_forward_failure',
        'injected_calls': state['calls'],
        'returncode': process['returncode'],
        'error': state.get('error'),
        'case_receipt_written': (output / 'cases' / f'{case["case_id"]}.json').exists(),
        'csv_published': (output / 'predictions.csv').exists(),
        'cgroup_peak_bytes': process['cgroup_peak_bytes'],
        'stderr_tail': process['stderr_tail'].replace('\n', ' '),
    }
    result['pass'] = (process['returncode'] != 0 and state['calls'] == 2
                      and 'FAILED_CLASSIFICATION after 2 attempts' in (state.get('error') or '')
                      and not result['case_receipt_written'] and not result['csv_published'])
    return result, process


def output_tamper_resume_probe(manifest: Path, case: dict, run_root: Path):
    import shutil
    source_run = E17 / 'runs/G3_cold_start/fresh'
    source_case = json.loads((source_run / 'cases' / f'{case["case_id"]}.json').read_text())
    output = run_root / 'tampered_output_resume'
    artifact = output / 'scta' / f'{case["case_id"]}_enhance.nii.gz'
    generation_receipt = artifact.with_name(artifact.name + '.json')
    prior_path = output / 'scta/priors' / f'{case["case_id"]}.npz'
    artifact.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_case['scta_path'], artifact)
    generation = json.loads(Path(source_case['generation_receipt_path']).read_text())
    original_prior = Path(generation['prior']['cache']['path'])
    prior_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original_prior, prior_path)
    generation['prior']['cache']['path'] = str(prior_path)
    write_json(generation_receipt, generation)

    queue = json.loads(manifest.read_text())
    identity = {
        'queue_sha256': queue['queue_sha256'],
        'config_sha256': sha256(CONFIG),
        'dependencies_sha256': sha256(DEPS),
        'mode': 'full',
        'num_shards': 1,
    }
    record = copy.deepcopy(source_case)
    record.update(identity)
    record.update({
        'scta_path': str(artifact),
        'scta_sha256': sha256(artifact),
        'generation_receipt_path': str(generation_receipt),
        'generation_receipt_sha256': sha256(generation_receipt),
        'generation_record': generation,
        'classification_attempts': 1,
        'classification_attempt_errors': [],
    })
    write_json(output / 'job.json', identity)
    case_path = output / 'cases' / f'{case["case_id"]}.json'
    write_json(case_path, record)
    write_json(output / 'shard_000.json', {
        **identity, 'shard_index': 0, 'device': 'tamper-probe',
        'assigned_case_ids': [case['case_id']], 'completed_case_ids': [case['case_id']],
        'failed_case_ids': [], 'case_receipt_hashes': {case['case_id']: json_hash(record)},
        'model_initialization_count': 1, 'status': 'COMPLETE',
    })
    with artifact.open('r+b') as stream:
        stream.seek(512)
        original_byte = stream.read(1)
        stream.seek(512)
        stream.write(bytes([original_byte[0] ^ 1]))
        stream.flush()
        os.fsync(stream.fileno())
    tampered_sha = sha256(artifact)
    command = [sys.executable, '-B', str(PRODUCTION), '--mode', 'full',
               '--manifest', str(manifest), '--config', str(CONFIG),
               '--output-dir', str(output), '--device', 'cuda:0',
               '--shard-index', '0', '--num-shards', '1', '--resume']
    process = subprocess.run(command, cwd=ROOT,
                             env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                             capture_output=True, text=True)
    result = {
        'name': 'tampered_generated_nifti_rejected_on_resume',
        'returncode': process.returncode,
        'case_receipt_preserved': case_path.is_file(),
        'tampered_artifact_sha256': tampered_sha,
        'artifact_sha_changed_from_receipt': tampered_sha != record['scta_sha256'],
        'csv_published': (output / 'predictions.csv').exists(),
        'stderr_tail': process.stderr[-1000:].replace('\n', ' '),
    }
    result['pass'] = (process.returncode != 0 and result['case_receipt_preserved']
                      and result['artifact_sha_changed_from_receipt']
                      and not result['csv_published']
                      and 'existing case output failed integrity verification' in process.stderr)
    return result


def missing_member_probe(manifest: Path, case: dict, run_root: Path):
    output = run_root / 'missing_member_weight'
    state_path = run_root / 'states/missing_member_weight.json'
    process = run_child('classifier_weight_load', manifest, output, state_path)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    result = {
        'name': 'third_system_c_member_weight_load_failure',
        'attempted_member_loads': state['calls'],
        'returncode': process['returncode'],
        'error': state.get('error'),
        'case_receipt_written': (output / 'cases' / f'{case["case_id"]}.json').exists(),
        'csv_published': (output / 'predictions.csv').exists(),
        'cgroup_peak_bytes': process['cgroup_peak_bytes'],
        'stderr_tail': process['stderr_tail'].replace('\n', ' '),
    }
    result['pass'] = (process['returncode'] != 0 and state['calls'] == 3
                      and not result['case_receipt_written'] and not result['csv_published'])
    return result, process


def corrupt_zip_probe(run_root: Path):
    path = run_root / 'corrupt_zip_probe.zip'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('small-entry.bin', b'crc corruption probe payload')
    with zipfile.ZipFile(path, 'r') as archive:
        original = archive.testzip()
        info = archive.getinfo('small-entry.bin')
    with path.open('r+b') as stream:
        stream.seek(info.header_offset)
        header = stream.read(30)
        name_length, extra_length = struct.unpack('<HH', header[26:30])
        data_offset = info.header_offset + 30 + name_length + extra_length
        stream.seek(data_offset)
        first = stream.read(1)
        stream.seek(data_offset)
        stream.write(bytes([first[0] ^ 1]))
        stream.flush()
        os.fsync(stream.fileno())
    with zipfile.ZipFile(path, 'r') as archive:
        bad_member = archive.testzip()
    return {'name': 'corrupted_zip_member_crc_rejected', 'pre_corruption_testzip': original,
            'post_corruption_testzip': bad_member, 'archive_sha256': sha256(path),
            'archive_bytes': path.stat().st_size,
            'pass': original is None and bad_member == 'small-entry.bin'}


def main():
    run_root = E17 / 'runs' / f'G4_failure_probes_{time.strftime("%Y%m%dT%H%M%S")}'
    run_root.mkdir(parents=True, exist_ok=False)
    full_manifest, full_case = make_subset(COLD_MANIFEST, run_root)
    classify_manifest, classify_case = make_subset(RECOVERY_MANIFEST, run_root)

    checks = []
    measured_processes = []
    for name, action in [
        ('totalsegmentator_failure', 'totalsegmentator_call'),
        ('v5_generation_failure', 'v5_components'),
    ]:
        check, process = expected_failed_run(name, action, full_manifest, full_case, run_root)
        checks.append(check)
        measured_processes.append(process)

    weight_check, process = missing_member_probe(classify_manifest, classify_case, run_root)
    checks.append(weight_check)
    measured_processes.append(process)

    persistent_check, process = classifier_permanent_failure_probe(
        classify_manifest, classify_case, run_root)
    checks.append(persistent_check)
    measured_processes.append(process)

    retry_check, process = classifier_retry_probe(classify_manifest, classify_case, run_root)
    checks.append(retry_check)
    measured_processes.append(process)

    checks.append(output_tamper_resume_probe(full_manifest, full_case, run_root))

    zip_check = corrupt_zip_probe(run_root)
    checks.append(zip_check)

    cgroup_peak = max((item.get('cgroup_peak_bytes', 0) for item in measured_processes), default=0)
    result = {
        'schema': 'e17.fire.failure_injection.v1',
        'status': 'PASS' if all(check['pass'] for check in checks) else 'FAIL',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'scope': 'authorized Val40-derived isolated test runs; production source, formal weights and historical images are read-only',
        'run_root': str(run_root),
        'checks': checks,
        'maximum_cgroup_bytes': cgroup_peak,
        'training_jobs': 0,
        'formal_weights_modified': False,
        'historical_images_modified': False,
        'new_Test80_access': False,
        'old_Test200_new_access': False,
        'competition_queue_access': False,
    }
    out = E17 / 'results/failure_injection.json'
    write_json(out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['status'] == 'PASS' else 1)


def child_entry(args):
    return child(args.child, args.manifest, args.output_dir, args.state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', choices=('classifier_transient', 'classifier_weight_load',
                                            'classifier_permanent', 'totalsegmentator_call',
                                            'v5_components'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--state', type=Path)
    args = parser.parse_args()
    if args.child:
        raise SystemExit(child_entry(args))
    main()
