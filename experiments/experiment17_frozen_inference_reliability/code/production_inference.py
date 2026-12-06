"""Authorized, resumable E17 production control around E11's frozen inference kernels."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
CODE = E17 / 'code'
E11_CODE = ROOT / 'experiments/experiment11_v5_refinement_domain_robust_diagnosis/code'
E12_CONFIG = ROOT / 'experiments/experiment12_matched_domain_branch_audit_ncct_complement/configs/final_system.json'
ROOT_MANIFEST = E17 / 'configs/acceptance_manifest.json'
RUNS = E17 / 'runs'
DATA = ROOT / '训练验证/val'
sys.dont_write_bytecode = True
sys.path.insert(0, str(E11_CODE))
import final_inference as upstream  # noqa: E402
import nibabel as nib  # noqa: E402
import torch  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def path_without_symlink(path: Path) -> Path:
    absolute = Path(os.path.abspath(path))
    for index in range(1, len(absolute.parts) + 1):
        component = Path(*absolute.parts[:index])
        if component.is_symlink():
            raise ValueError(f'input path contains an unapproved symlink: {component}')
    resolved = absolute.resolve(strict=True)
    if resolved != absolute or not resolved.is_file():
        raise ValueError(f'input path is not the authorized regular file: {absolute}')
    return resolved


def queue_hash(queue):
    return json_hash({key: value for key, value in queue.items() if key != 'queue_sha256'})


def load_authorized_queue(path: Path):
    queue = read_json(path)
    if queue.get('schema') != 'e17.fire.authorized_queue.v1':
        raise ValueError('unsupported E17 authorization manifest')
    auth = queue.get('authorization', {})
    if (auth.get('status') != 'AUTHORIZED_FOR_DEVELOPMENT_ACCEPTANCE'
            or auth.get('scope') != 'Val40 only' or auth.get('competition_inference') is not False):
        raise PermissionError('only the explicitly authorized Val40 development queue is enabled')
    if queue.get('queue_sha256') != queue_hash(queue):
        raise ValueError('authorization manifest content hash mismatch')
    if len(queue.get('cases', [])) != auth.get('case_count'):
        raise ValueError('authorization manifest case count mismatch')
    case_ids = [case.get('case_id') for case in queue['cases']]
    if len(set(case_ids)) != len(case_ids) or case_ids != sorted(case_ids):
        raise ValueError('authorization manifest cases must be unique and sorted')
    if path.resolve() != ROOT_MANIFEST.resolve():
        if queue.get('parent_queue_sha256') != read_json(ROOT_MANIFEST).get('queue_sha256'):
            raise PermissionError('subset is not derived from the frozen Val40 authorization manifest')
        root_by_id = {case['case_id']: case for case in read_json(ROOT_MANIFEST)['cases']}
        for case in queue['cases']:
            if root_by_id.get(case['case_id']) != case:
                raise PermissionError('subset changed an authorized case identity')
    return queue


def validate_input(case):
    if case.get('scope') != 'DEVELOPMENT_ACCEPTANCE' or case.get('queue') != 'Val40':
        raise PermissionError(f'unsupported authorization scope for {case.get("case_id")}')
    case_id = case['case_id']
    expected_ncct = DATA / 'plain' / f'{case_id}_plain_0000.nii.gz'
    source = path_without_symlink(Path(case['ncct']['path']))
    if source != expected_ncct or Path(case['ncct']['path']) != expected_ncct:
        raise PermissionError(f'NCCT source differs from the exact Val40 path for {case_id}')
    if sha256(source) != case['ncct']['sha256']:
        raise ValueError(f'NCCT SHA256 mismatch for {case_id}')
    artifact = None
    if case.get('scta'):
        expected_scta = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization/runs/G1_generation/output_dev' / f'{case_id}_enhance.nii.gz'
        artifact = path_without_symlink(Path(case['scta']['path']))
        if artifact != expected_scta or Path(case['scta']['path']) != expected_scta:
            raise PermissionError(f'sCTA source differs from the exact Val40 path for {case_id}')
        if sha256(artifact) != case['scta']['sha256']:
            raise ValueError(f'V5 artifact SHA256 mismatch for {case_id}')
    return source, artifact


def verify_freeze(config_path: Path):
    production = read_json(config_path)
    if production.get('schema') != 'e17.fire.production.v1':
        raise ValueError('unsupported E17 production configuration')
    if production.get('e17_mode', '').startswith('AUTHORIZED_COMPETITION'):
        raise PermissionError('competition inference is disabled in this E17 run')
    if Path(production['upstream_system_config']) != E12_CONFIG:
        raise ValueError('production config does not name the frozen E12 System C configuration')
    if sha256(E12_CONFIG) != production['upstream_system_config_sha256']:
        raise ValueError('frozen upstream System C configuration changed')
    upstream_cfg, weights = upstream.verify_config(E12_CONFIG)
    deps = read_json(E17 / 'configs/dependencies.json')
    for path, item in deps['upstream_code'].items():
        if sha256(Path(path)) != item['sha256'] or not item['match']:
            raise ValueError(f'frozen upstream code changed: {path}')
    for path, expected in deps['e17_code'].items():
        if not Path(path).is_file() or sha256(Path(path)) != expected:
            raise ValueError(f'E17 control code changed since dependency freeze: {path}')
    return production, upstream_cfg, weights, sha256(config_path), sha256(E17 / 'configs/dependencies.json')


def verify_prediction(record):
    classification = record['classification']
    logits = classification.get('member_logits')
    if not isinstance(logits, dict) or set(logits) != {'E10-503', 'E10-1208', 'E10-2026'}:
        raise ValueError('the complete frozen System C member set is required')
    values = np.asarray([logits[key] for key in ('E10-503', 'E10-1208', 'E10-2026')], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite member logit')
    member_p = expit(values)
    probability = float(np.mean(member_p, dtype=np.float64))
    stored = float(classification.get('probability', np.nan))
    if not np.isfinite(stored) or abs(stored - probability) > 1e-12:
        raise ValueError('stored ensemble probability does not reproduce from three member logits')
    if float(classification.get('threshold', np.nan)) != 0.5:
        raise ValueError('classification threshold differs from frozen 0.5')
    if int(classification.get('prediction', -1)) != int(probability >= 0.5):
        raise ValueError('stored predicted label is inconsistent with the fused probability')
    if abs(float(classification.get('raw_probability', np.nan)) - probability) > 1e-12:
        raise ValueError('raw System C probability differs from the member probability mean')
    return probability


def safe_output_dir(path: Path):
    absolute = Path(os.path.abspath(path))
    allowed = Path(os.path.abspath(RUNS))
    if allowed not in absolute.parents:
        raise ValueError(f'run output must live beneath {allowed}')
    cursor = allowed
    if cursor.is_symlink():
        raise ValueError('E17 run root may not be a symlink')
    for part in absolute.relative_to(allowed).parts:
        cursor = cursor / part
        if cursor.exists() and cursor.is_symlink():
            raise ValueError(f'E17 output path contains a symlink: {cursor}')
    absolute.mkdir(parents=True, exist_ok=True)
    return absolute


def generation_state(receipt):
    prior = receipt.get('prior')
    if not isinstance(prior, dict) or not isinstance(prior.get('mask_voxels'), int):
        return 'GENERATION_RECEIPT_INVALID'
    if prior['mask_voxels'] == 0:
        return 'GENERATION_DEGRADED_EMPTY_PRIOR'
    return 'GENERATION_COMPLETE'


def validate_publishable_generation(record):
    if (record.get('run_mode') == 'FRESH_FULL_PIPELINE'
            and record.get('generation_state') == 'GENERATION_DEGRADED_EMPTY_PRIOR'):
        raise ValueError('fresh generation with an empty prior is not eligible for final publication')


def validate_case_record(record, manifest_case, output_dir, run_identity, upstream_cfg):
    if record.get('status') != 'COMPLETE' or record.get('case_id') != manifest_case['case_id']:
        raise ValueError('case record is incomplete or has the wrong case identity')
    for key, expected in run_identity.items():
        if record.get(key) != expected:
            raise ValueError(f'case record has stale {key}')
    source, _ = validate_input(manifest_case)
    if record.get('source_sha256') != manifest_case['ncct']['sha256']:
        raise ValueError('case receipt source SHA256 differs from the authorization manifest')
    artifact = Path(record['scta_path'])
    if record.get('run_mode') == 'FRESH_FULL_PIPELINE':
        expected_artifact = output_dir / 'scta' / f"{manifest_case['case_id']}_enhance.nii.gz"
        if artifact != expected_artifact:
            raise ValueError('generated artifact path is outside this E17 run')
        side = artifact.with_name(artifact.name + '.json')
        if not side.is_file() or sha256(side) != record.get('generation_receipt_sha256'):
            raise ValueError('generation receipt is missing or changed')
        generation = read_json(side)
        if generation.get('status') != 'COMPLETE' or generation.get('output_sha256') != record.get('scta_sha256'):
            raise ValueError('generation receipt is not bound to the saved sCTA')
        if generation_state(generation) == 'GENERATION_RECEIPT_INVALID':
            raise ValueError('generation prior receipt is invalid')
        expected_source = upstream.identity(source, manifest_case['ncct']['sha256'])
        prior_weights = upstream.checked_weights(['totalseg_fast', 'totalseg_crop'], upstream_cfg['weights'])
        generator_weights = upstream.checked_weights(
            ['v2', 'v4', 'v5_refiner', 'totalseg_fast', 'totalseg_crop'], upstream_cfg['weights'])
        expected_descriptor = {
            'domain': 'V5',
            'weights': {key: generator_weights[key] for key in
                        ('v2', 'v4', 'v5_refiner', 'totalseg_fast', 'totalseg_crop')},
            'protocol': upstream.PROTOCOL,
            'code': sha256(E11_CODE / 'generation_v5.py'),
            'gain': 1.0,
        }
        if generation.get('case_id') != manifest_case['case_id'] or generation.get('source') != expected_source:
            raise ValueError('generation receipt is not bound to the authorized raw NCCT identity')
        if generation.get('generation') != expected_descriptor:
            raise ValueError('generation receipt is not bound to the frozen V5 recipe and weights')
        prior = generation.get('prior', {})
        prior_path = Path(prior.get('cache', {}).get('path', ''))
        if (prior_path.parent != output_dir / 'scta' / 'priors' or not prior_path.is_file()
                or sha256(prior_path) != prior.get('cache', {}).get('sha256')):
            raise ValueError('fresh prior cache is missing or changed')
        if prior.get('segmentation', {}).get('weights') != prior_weights:
            raise ValueError('fresh segmentation receipt does not use the frozen TotalSegmentator weights')
        if record.get('generation_state') != generation_state(generation):
            raise ValueError('generation degradation state differs from the fresh prior receipt')
    elif record.get('run_mode') == 'VERIFIED_ARTIFACT_REPLAY':
        if artifact != Path(manifest_case['scta']['path']):
            raise ValueError('artifact replay path differs from the authorized Val40 V5 artifact')
        if manifest_case['scta']['sha256'] != record.get('scta_sha256'):
            raise ValueError('artifact replay SHA256 differs from authorization')
    else:
        raise ValueError('unsupported E17 production execution mode')
    if sha256(source) != record['source_sha256'] or sha256(artifact) != record['scta_sha256']:
        raise ValueError('source or generated/replayed sCTA changed after inference')
    upstream.verify_native(nib.load(str(source), mmap=True), nib.load(str(artifact), mmap=True), 'v5')
    probability = verify_prediction(record)
    return probability


def write_predictions_csv(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['case_id', 'predicted_label', 'probability'])
        writer.writeheader()
        for record in records:
            writer.writerow({'case_id': record['case_id'],
                             'predicted_label': record['classification']['prediction'],
                             'probability': format(record['classification']['probability'], '.17g')})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def merge_run(output_dir: Path, queue, run_identity, upstream_cfg, publish: bool = True):
    # A run directory is self-contained. A stale CSV without its matching
    # inference record must never be mistaken for a result of this run.
    published = output_dir / 'predictions.csv'
    record_path = output_dir / 'inference_record.json'
    if published.exists():
        if not record_path.is_file():
            raise ValueError('pre-existing predictions.csv has no E17 inference record')
        previous = read_json(record_path)
        if any(previous.get(key) != value for key, value in run_identity.items()):
            raise ValueError('pre-existing predictions.csv is bound to another run identity')
        if previous.get('predictions_csv_sha256') != sha256(published):
            raise ValueError('pre-existing predictions.csv failed its stored integrity check')
    case_map = {case['case_id']: case for case in queue['cases']}
    expected_ids = set(case_map)
    records = {}
    for shard_id in range(run_identity['num_shards']):
        shard_path = output_dir / f'shard_{shard_id:03d}.json'
        if not shard_path.is_file():
            raise ValueError(f'missing required shard {shard_id}')
        shard = read_json(shard_path)
        if shard.get('status') != 'COMPLETE':
            raise ValueError(f'shard {shard_id} is not complete')
        if any(shard.get(key) != value for key, value in run_identity.items()):
            raise ValueError(f'shard {shard_id} is bound to a different queue or configuration')
        assigned = [case['case_id'] for case in queue['cases'][shard_id::run_identity['num_shards']]]
        if shard.get('assigned_case_ids') != assigned or set(shard.get('completed_case_ids', [])) != set(assigned):
            raise ValueError(f'shard {shard_id} case assignment is incomplete')
        for case_id in assigned:
            if case_id in records or shard.get('case_receipt_hashes', {}).get(case_id) is None:
                raise ValueError(f'duplicate or missing case receipt in shard {shard_id}')
            path = output_dir / 'cases' / f'{case_id}.json'
            record = read_json(path)
            if json_hash(record) != shard['case_receipt_hashes'][case_id]:
                raise ValueError(f'case receipt changed after shard completion: {case_id}')
            validate_case_record(record, case_map[case_id], output_dir, run_identity, upstream_cfg)
            validate_publishable_generation(record)
            records[case_id] = record
    if set(records) != expected_ids:
        raise ValueError('merged case set differs from the authorized queue')
    ordered = [records[case_id] for case_id in sorted(expected_ids)]
    if not publish:
        return ordered
    staging = output_dir / 'publish.staging'
    if staging.exists():
        staging.unlink()
    write_predictions_csv(staging, ordered)
    # Read back the staging CSV independently before the atomic publish.
    with staging.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected_ids) or [row['case_id'] for row in rows] != sorted(expected_ids):
        raise ValueError('staged predictions CSV failed its independent row check')
    for row, record in zip(rows, ordered):
        if int(row['predicted_label']) != record['classification']['prediction']:
            raise ValueError(f'staged prediction label mismatch for {row["case_id"]}')
        if float(row['probability']) != record['classification']['probability']:
            raise ValueError(f'staged prediction probability mismatch for {row["case_id"]}')
    os.replace(staging, published)
    atomic_json(output_dir / 'inference_record.json', {
        **run_identity,
        'status': 'COMPLETE',
        'case_count': len(ordered),
        'case_ids': sorted(expected_ids),
        'predictions_csv': str(published),
        'predictions_csv_sha256': sha256(published),
        'case_receipt_hashes': {case_id: json_hash(records[case_id]) for case_id in sorted(expected_ids)},
        'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    })
    return ordered


def run_shard(args, queue, config, upstream_cfg, weights, run_identity):
    selected = queue['cases'][args.shard_index::args.num_shards]
    assigned = [case['case_id'] for case in selected]
    lock_path = args.output_dir / f'shard_{args.shard_index:03d}.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(args.device)
        if device.type != 'cuda':
            raise RuntimeError('formal inference requires a PPU device')
        upstream.torch_runtime()
        torch.cuda.set_device(device)
        init_started = time.monotonic()
        models = upstream.load_classifiers(upstream_cfg, weights, device)
        generator = upstream.Generator(upstream_cfg, weights, device, None)
        initialized = time.monotonic() - init_started
        records = []
        stop_after = args.test_stop_after_generation
        if stop_after:
            if os.environ.get('E17_ENABLE_TEST_INJECTION') != '1':
                raise PermissionError('failure injection is disabled unless E17_ENABLE_TEST_INJECTION=1')
            if args.mode != 'full' or args.manifest.resolve() == ROOT_MANIFEST.resolve():
                raise PermissionError('failure injection requires a derived Val40 subset and full-pipeline mode')
        for case in selected:
            case_id = case['case_id']
            case_path = args.output_dir / 'cases' / f'{case_id}.json'
            if case_path.is_file():
                record = read_json(case_path)
                try:
                    validate_case_record(record, case, args.output_dir, run_identity, upstream_cfg)
                except Exception as error:
                    raise ValueError(f'existing case output failed integrity verification: {case_id}: {error}') from error
                records.append(record)
                print(f'{case_id}: verified complete, skipping forward', flush=True)
                continue
            source, approved_scta = validate_input(case)
            source_identity = upstream.identity(source, case['ncct']['sha256'])
            case_started = time.monotonic()
            generated = None
            if args.mode in ('fresh', 'full'):
                artifact = args.output_dir / 'scta' / f'{case_id}_enhance.nii.gz'
                generation_started = time.monotonic()
                generation_errors = []
                for attempt in range(1, 3):
                    try:
                        generated = generator.get('V5', case_id, source, source_identity, artifact)
                        generated['attempts'] = attempt
                        generated['earlier_attempt_errors'] = generation_errors
                        break
                    except Exception as error:
                        generation_errors.append(f'{type(error).__name__}: {error}')
                        if attempt == 2:
                            raise RuntimeError(f'FAILED_GENERATION after {attempt} attempts for {case_id}') from error
                generation_seconds = time.monotonic() - generation_started
                artifact = Path(args.output_dir / 'scta' / f'{case_id}_enhance.nii.gz')
                if stop_after == case_id:
                    print(json.dumps({'event': 'controlled_interruption_after_generation', 'case_id': case_id,
                                      'artifact': str(artifact), 'artifact_sha256': sha256(artifact),
                                      'receipt_sha256': sha256(artifact.with_name(artifact.name + '.json'))}),
                          flush=True)
                    return records, assigned, 75
                generation_state_value = generation_state(generated)
                run_mode = 'FRESH_FULL_PIPELINE'
                generation_receipt = artifact.with_name(artifact.name + '.json')
                reference = case.get('scta')
                if reference and reference['sha256'] == sha256(artifact):
                    generated['historical_artifact_exact_sha256'] = True
                else:
                    generated['historical_artifact_exact_sha256'] = False
            else:
                if approved_scta is None:
                    raise PermissionError(f'authorized V5 artifact is unavailable for artifact replay: {case_id}')
                artifact = approved_scta
                generation_seconds = 0.0
                generation_state_value = 'VERIFIED_ARTIFACT_REPLAY'
                run_mode = 'VERIFIED_ARTIFACT_REPLAY'
                generation_receipt = None
            if args.mode == 'classify' and args.mode not in ('fresh', 'full'):
                run_mode = 'VERIFIED_ARTIFACT_REPLAY'
            upstream.verify_native(nib.load(str(source), mmap=True), nib.load(str(artifact), mmap=True), 'v5')
            classification_started = time.monotonic()
            classification_errors = []
            expected_members = {member['name'] for member in upstream_cfg['classifier']['members']}
            for classification_attempt in range(1, 3):
                try:
                    classification = upstream.classify(
                        upstream_cfg, models, device, source, {'V5': artifact})
                    member_logits = classification.get('member_logits')
                    if not isinstance(member_logits, dict) or set(member_logits) != expected_members:
                        raise ValueError('classifier did not return the complete frozen member set')
                    values = np.asarray([member_logits[name] for name in sorted(expected_members)],
                                        dtype=np.float64)
                    if not np.isfinite(values).all():
                        raise ValueError('classifier returned a nonfinite member logit')
                    break
                except Exception as error:
                    classification_errors.append(f'{type(error).__name__}: {error}')
                    if classification_attempt == 2:
                        raise RuntimeError(
                            f'FAILED_CLASSIFICATION after {classification_attempt} attempts for {case_id}'
                        ) from error
            classification_seconds = time.monotonic() - classification_started
            member_probs = {name: float(expit(np.float64(value)))
                            for name, value in classification['member_logits'].items()}
            classification['member_probabilities'] = member_probs
            record = {
                'schema': 'e17.fire.case.v1',
                'status': 'COMPLETE',
                'case_id': case_id,
                'run_mode': run_mode,
                'generation_state': generation_state_value,
                'queue_sha256': run_identity['queue_sha256'],
                'config_sha256': run_identity['config_sha256'],
                'dependencies_sha256': run_identity['dependencies_sha256'],
                'mode': run_identity['mode'],
                'num_shards': run_identity['num_shards'],
                'source_path': str(source),
                'source_sha256': case['ncct']['sha256'],
                'scta_path': str(artifact),
                'scta_sha256': sha256(artifact),
                'generation_receipt_path': str(generation_receipt) if generation_receipt else None,
                'generation_receipt_sha256': sha256(generation_receipt) if generation_receipt else None,
                'generation_record': generated,
                'member_weight_sha256': {member['name']: weights[member['role']]['sha256']
                                         for member in upstream_cfg['classifier']['members']},
                'classification': classification,
                'classification_attempts': classification_attempt,
                'classification_attempt_errors': classification_errors,
                'timing': {'model_initialization_seconds_per_process': initialized,
                           'generation_seconds': generation_seconds,
                           'classification_seconds': classification_seconds,
                           'case_total_seconds': time.monotonic() - case_started},
                'device': str(device),
            }
            verify_prediction(record)
            atomic_json(case_path, record)
            records.append(record)
            print(f'{case_id}: {run_mode}, p={classification["probability"]:.9f}, '
                  f'gen={generation_seconds:.1f}s class={classification_seconds:.1f}s', flush=True)
        return records, assigned, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT_MANIFEST)
    parser.add_argument('--config', type=Path, default=E17 / 'configs/production_system.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=('classification', 'classify', 'fresh', 'full'), required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--test-stop-after-generation', default=None,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode == 'classification':
        args.mode = 'classify'
    if args.test_stop_after_generation and os.environ.get('E17_ENABLE_TEST_INJECTION') != '1':
        raise PermissionError('failure injection is disabled unless E17_ENABLE_TEST_INJECTION=1')
    if not 1 <= args.num_shards <= 4 or not 0 <= args.shard_index < args.num_shards:
        parser.error('require 0 <= shard-index < num-shards <= 4')
    args.output_dir = safe_output_dir(args.output_dir)
    queue = load_authorized_queue(args.manifest)
    if args.mode in ('classify',) and any(not case.get('scta') for case in queue['cases']):
        raise PermissionError('artifact classification requires V5 NIfTI identities in the manifest')
    config, upstream_cfg, weights, config_sha, dependencies_sha = verify_freeze(args.config)
    identity = {
        'queue_sha256': queue['queue_sha256'],
        'config_sha256': config_sha,
        'dependencies_sha256': dependencies_sha,
        'mode': args.mode,
        'num_shards': args.num_shards,
    }
    job_path = args.output_dir / 'job.json'
    with (args.output_dir / 'job.lock').open('a') as job_lock:
        fcntl.flock(job_lock, fcntl.LOCK_EX)
        if job_path.exists():
            if read_json(job_path) != identity:
                raise ValueError('output directory belongs to another queue, config, dependency set or mode')
        elif args.merge:
            raise ValueError('cannot merge without a previously bound E17 job')
        else:
            atomic_json(job_path, identity)
    if args.verify_only:
        if not job_path.is_file():
            raise ValueError('--verify-only requires an existing E17 job binding')
        result = merge_run(args.output_dir, queue, identity, upstream_cfg, publish=False)
        print(f'Independent E17 merge verification passed for {len(result)} cases', flush=True)
        return
    if args.merge:
        with (args.output_dir / 'merge.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            records = merge_run(args.output_dir, queue, identity, upstream_cfg)
        print(f'Published {len(records)} complete predictions to {args.output_dir / "predictions.csv"}', flush=True)
        return
    worker_started = time.monotonic()
    worker_started_at = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    records, assigned, exit_code = run_shard(args, queue, config, upstream_cfg, weights, identity)
    record_hashes = {record['case_id']: json_hash(record) for record in records}
    completed = sorted(record_hashes)
    shard = {
        **identity,
        'shard_index': args.shard_index,
        'device': args.device,
        'assigned_case_ids': assigned,
        'completed_case_ids': completed,
        'failed_case_ids': sorted(set(assigned) - set(completed)),
        'case_receipt_hashes': record_hashes,
        'model_initialization_count': 1,
        'worker_started_at': worker_started_at,
        'worker_duration_seconds': time.monotonic() - worker_started,
        'status': 'COMPLETE' if set(completed) == set(assigned) else 'PARTIAL',
        'updated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    atomic_json(args.output_dir / f'shard_{args.shard_index:03d}.json', shard)
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
