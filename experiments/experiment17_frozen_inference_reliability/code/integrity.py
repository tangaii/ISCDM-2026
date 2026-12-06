"""Execute E17 control-layer fault and publication-integrity probes.

The probes use one authorized Val40 record and the production merge path. They
only copy small JSON receipts. No upstream image or formal weight is modified.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
CODE = E17 / 'code'
PRODUCTION = CODE / 'production_inference.py'
CONFIG = E17 / 'configs/production_system.json'
DEPS = E17 / 'configs/dependencies.json'
ROOT_MANIFEST = E17 / 'configs/acceptance_manifest.json'
G2 = E17 / 'runs/G2_val40'
OUT = E17 / 'runs/G4_fault_injection'


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def run_cli(manifest: Path, output: Path, extra=()):
    command = [sys.executable, '-B', str(PRODUCTION), '--mode', 'classify',
               '--manifest', str(manifest), '--config', str(CONFIG),
               '--output-dir', str(output), '--merge', *extra]
    return subprocess.run(command, cwd=ROOT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                          capture_output=True, text=True)


def make_subset():
    root = read_json(ROOT_MANIFEST)
    case = root['cases'][0]
    subset = copy.deepcopy(root)
    subset['authorization']['case_count'] = 1
    subset['parent_queue_sha256'] = root['queue_sha256']
    subset['cases'] = [case]
    subset.pop('queue_sha256', None)
    subset['queue_sha256'] = json_hash(subset)
    path = OUT / 'manifests' / 'one_case.json'
    atomic_json(path, subset)
    return path, case


def create_bound_run(name: str, manifest: Path, case, source_record: dict):
    output = OUT / name
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    queue = read_json(manifest)
    identity = {
        'queue_sha256': queue['queue_sha256'],
        'config_sha256': sha256(CONFIG),
        'dependencies_sha256': sha256(DEPS),
        'mode': 'classify',
        'num_shards': 1,
    }
    record = copy.deepcopy(source_record)
    record.update(identity)
    record['num_shards'] = 1
    record['mode'] = 'classify'
    record['case_id'] = case['case_id']
    atomic_json(output / 'job.json', identity)
    atomic_json(output / 'cases' / f"{case['case_id']}.json", record)
    receipt_hash = json_hash(record)
    shard = {
        **identity,
        'shard_index': 0,
        'device': 'probe',
        'assigned_case_ids': [case['case_id']],
        'completed_case_ids': [case['case_id']],
        'failed_case_ids': [],
        'case_receipt_hashes': {case['case_id']: receipt_hash},
        'model_initialization_count': 0,
        'status': 'COMPLETE',
    }
    atomic_json(output / 'shard_000.json', shard)
    return output


def copy_ok(name: str, ok: Path):
    destination = OUT / name
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(ok, destination)
    (destination / 'predictions.csv').unlink(missing_ok=True)
    (destination / 'inference_record.json').unlink(missing_ok=True)
    return destination


def result_for(name, process, expected_rejection=True, expected_publish=False):
    rejected = process.returncode != 0
    published = (OUT / name / 'predictions.csv').exists()
    return {
        'name': name,
        'returncode': process.returncode,
        'rejected': rejected,
        'published_csv': published,
        'pass': rejected == expected_rejection and published == expected_publish,
        'stderr_tail': process.stderr[-500:].replace('\n', ' '),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subset_path, case = make_subset()
    source_record = read_json(G2 / 'cases' / f"{case['case_id']}.json")
    ok = create_bound_run('ok', subset_path, case, source_record)
    accepted = run_cli(subset_path, ok)
    checks = [result_for('ok', accepted, expected_rejection=False, expected_publish=True)]

    # A receipt changed after shard completion is rejected before prediction
    # publication, even when the external V5 artifact remains untouched.
    tampered = copy_ok('tampered_receipt', ok)
    case_path = tampered / 'cases' / f"{case['case_id']}.json"
    changed = read_json(case_path)
    changed['classification']['probability'] += 0.01
    atomic_json(case_path, changed)
    checks.append(result_for('tampered_receipt', run_cli(subset_path, tampered)))

    # Updating the shard hash cannot bypass the member-set and FP64 fusion
    # checks in validate_case_record.
    missing_member = copy_ok('missing_member', ok)
    case_path = missing_member / 'cases' / f"{case['case_id']}.json"
    changed = read_json(case_path)
    changed['classification']['member_logits'].pop('E10-2026')
    atomic_json(case_path, changed)
    shard_path = missing_member / 'shard_000.json'
    shard = read_json(shard_path)
    shard['case_receipt_hashes'][case['case_id']] = json_hash(changed)
    atomic_json(shard_path, shard)
    checks.append(result_for('missing_member', run_cli(subset_path, missing_member)))

    nonfinite = copy_ok('nonfinite_logit', ok)
    case_path = nonfinite / 'cases' / f"{case['case_id']}.json"
    changed = read_json(case_path)
    changed['classification']['member_logits']['E10-2026'] = 'NaN'
    atomic_json(case_path, changed)
    shard_path = nonfinite / 'shard_000.json'
    shard = read_json(shard_path)
    shard['case_receipt_hashes'][case['case_id']] = json_hash(changed)
    atomic_json(shard_path, shard)
    checks.append(result_for('nonfinite_logit', run_cli(subset_path, nonfinite)))

    partial = copy_ok('partial_shard', ok)
    shard_path = partial / 'shard_000.json'
    shard = read_json(shard_path)
    shard['status'] = 'PARTIAL'
    atomic_json(shard_path, shard)
    checks.append(result_for('partial_shard', run_cli(subset_path, partial)))

    missing = copy_ok('missing_shard', ok)
    (missing / 'shard_000.json').unlink()
    checks.append(result_for('missing_shard', run_cli(subset_path, missing)))

    assignment = copy_ok('assignment_mismatch', ok)
    shard_path = assignment / 'shard_000.json'
    shard = read_json(shard_path)
    shard['assigned_case_ids'] = []
    atomic_json(shard_path, shard)
    checks.append(result_for('assignment_mismatch', run_cli(subset_path, assignment)))

    # A deliberately duplicated assignment across two shards must fail before
    # any case output is read or published.
    root_queue = read_json(ROOT_MANIFEST)
    pair = copy.deepcopy(root_queue)
    pair['authorization']['case_count'] = 2
    pair['cases'] = root_queue['cases'][:2]
    pair['parent_queue_sha256'] = root_queue['queue_sha256']
    pair.pop('queue_sha256', None)
    pair['queue_sha256'] = json_hash(pair)
    pair_path = OUT / 'manifests' / 'two_cases.json'
    atomic_json(pair_path, pair)
    overlap = OUT / 'overlapping_shards'
    if overlap.exists():
        shutil.rmtree(overlap)
    overlap.mkdir(parents=True)
    identity = {
        'queue_sha256': pair['queue_sha256'], 'config_sha256': sha256(CONFIG),
        'dependencies_sha256': sha256(DEPS), 'mode': 'classify', 'num_shards': 2,
    }
    atomic_json(overlap / 'job.json', identity)
    expected_first = [pair['cases'][0]['case_id']]
    expected_second = [pair['cases'][1]['case_id']]
    base_shard = {
        **identity, 'device': 'probe', 'completed_case_ids': [], 'failed_case_ids': [],
        'case_receipt_hashes': {}, 'model_initialization_count': 0, 'status': 'COMPLETE',
    }
    atomic_json(overlap / 'shard_000.json', {**base_shard, 'shard_index': 0,
                                              'assigned_case_ids': expected_first})
    atomic_json(overlap / 'shard_001.json', {**base_shard, 'shard_index': 1,
                                              'assigned_case_ids': expected_first})
    checks.append(result_for('overlapping_shards', run_cli(pair_path, overlap,
                                                           extra=('--num-shards', '2'))))

    stale = copy_ok('stale_csv', ok)
    (stale / 'predictions.csv').write_text('case_id,predicted_label,probability\nold,0,0.0\n', encoding='utf-8')
    stale_before = sha256(stale / 'predictions.csv')
    stale_process = run_cli(subset_path, stale)
    stale_check = result_for('stale_csv', stale_process)
    stale_check.update({
        'preexisting_csv_sha256': stale_before,
        'post_csv_sha256': sha256(stale / 'predictions.csv'),
        'published_csv': False,
        'pass': stale_process.returncode != 0 and stale_before == sha256(stale / 'predictions.csv'),
    })
    checks.append(stale_check)

    job_mismatch = copy_ok('job_mismatch', ok)
    job_path = job_mismatch / 'job.json'
    job = read_json(job_path)
    job['config_sha256'] = '0' * 64
    atomic_json(job_path, job)
    checks.append(result_for('job_mismatch', run_cli(subset_path, job_mismatch)))

    # Direct authorization checks run before any model or image load.
    import production_inference as production
    altered_case = copy.deepcopy(case)
    altered_case['ncct']['sha256'] = '0' * 64
    try:
        production.validate_input(altered_case)
        input_identity = False
    except Exception:
        input_identity = True
    checks.append({'name': 'input_sha_mismatch', 'rejected': input_identity, 'published_csv': False,
                   'pass': input_identity})

    unauthorized = copy.deepcopy(read_json(subset_path))
    unauthorized['authorization']['scope'] = 'new_Test80'
    unauthorized_path = OUT / 'manifests' / 'unauthorized.json'
    atomic_json(unauthorized_path, unauthorized)
    unauthorized_run = subprocess.run(
        [sys.executable, '-B', str(PRODUCTION), '--mode', 'classify', '--manifest',
         str(unauthorized_path), '--config', str(CONFIG), '--output-dir', str(OUT / 'unauthorized'), '--merge'],
        cwd=ROOT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True)
    checks.append({'name': 'unauthorized_queue', 'returncode': unauthorized_run.returncode,
                   'rejected': unauthorized_run.returncode != 0, 'published_csv': False,
                   'pass': unauthorized_run.returncode != 0,
                   'stderr_tail': unauthorized_run.stderr[-500:].replace('\n', ' ')})

    try:
        production.validate_publishable_generation({
            'run_mode': 'FRESH_FULL_PIPELINE',
            'generation_state': 'GENERATION_DEGRADED_EMPTY_PRIOR',
        })
        empty_prior_rejected = False
    except ValueError:
        empty_prior_rejected = True
    checks.append({'name': 'empty_prior_blocks_publication', 'rejected': empty_prior_rejected,
                   'published_csv': False, 'pass': empty_prior_rejected})

    verify_output = E17 / 'runs/G3_cold_start/fresh'
    before = {
        name: sha256(verify_output / name)
        for name in ('predictions.csv', 'inference_record.json')
    }
    verify = subprocess.run(
        [sys.executable, '-B', str(PRODUCTION), '--mode', 'fresh', '--manifest',
         str(E17 / 'configs/cold_start_manifest.json'), '--config', str(CONFIG),
         '--output-dir', str(verify_output), '--device', 'cuda:0', '--num-shards', '2',
         '--verify-only'], cwd=ROOT,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True)
    after = {
        name: sha256(verify_output / name)
        for name in ('predictions.csv', 'inference_record.json')
    }
    checks.append({'name': 'verify_only_is_read_only', 'returncode': verify.returncode,
                   'rejected': verify.returncode != 0, 'published_csv': False,
                   'before_sha256': before, 'after_sha256': after,
                   'pass': verify.returncode == 0 and before == after,
                   'stderr_tail': verify.stderr[-500:].replace('\n', ' ')})

    injection = subprocess.run(
        [sys.executable, '-B', str(PRODUCTION), '--mode', 'full', '--manifest',
         str(E17 / 'configs/recovery_case_manifest.json'), '--config', str(CONFIG),
         '--output-dir', str(OUT / 'injection_disabled'), '--device', 'cuda:0',
         '--shard-index', '0', '--num-shards', '1', '--test-stop-after-generation', case['case_id']],
        cwd=ROOT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True)
    checks.append({'name': 'injection_disabled_by_default', 'returncode': injection.returncode,
                   'rejected': injection.returncode != 0, 'published_csv': False,
                   'pass': injection.returncode != 0,
                   'stderr_tail': injection.stderr[-500:].replace('\n', ' ')})

    # A positive merge through the same production path demonstrates that the
    # probes did not accidentally weaken ordinary publication.
    all_pass = all(item['pass'] for item in checks)
    result = {
        'schema': 'e17.fire.integrity.v1',
        'status': 'PASS' if all_pass else 'FAIL',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'scope': 'single authorized Val40 case, JSON/shard publication controls',
        'checks': checks,
        'formal_weights_modified': False,
        'upstream_images_modified': False,
        'new_Test80_access': False,
        'old_Test200_new_access': False,
    }
    atomic_json(E17 / 'results/recovery_acceptance.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if all_pass else 1)


if __name__ == '__main__':
    main()
