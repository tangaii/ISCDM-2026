"""Freeze E17 identities and construct the explicitly authorized Val40 queue."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
E12_CONFIG = ROOT / 'experiments/experiment12_matched_domain_branch_audit_ncct_complement/configs/final_system.json'
E16_CONFIG = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble/configs/final_system.json'
E16_VAL = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble/runs/ensembles/val_predictions.csv'
DATA = ROOT / '训练验证/val'
V5_OUTPUT = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization/runs/G1_generation/output_dev'
V5_CACHE = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization/runs/G0_preparation/classifier_1p5mm/val/V5'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


def digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def no_symlink_path(path: Path) -> Path:
    absolute = Path(os.path.abspath(path))
    parts = [Path(*absolute.parts[:index]) for index in range(1, len(absolute.parts) + 1)]
    if any(part.is_symlink() for part in parts):
        raise ValueError(f'authorized file path contains a symbolic link: {absolute}')
    real = absolute.resolve(strict=True)
    if real != absolute or not real.is_file():
        raise ValueError(f'authorized path does not resolve to the exact regular file: {absolute}')
    return real


def checked_under(path: Path, root: Path) -> Path:
    real = no_symlink_path(path)
    real_root = no_symlink_path(root / '.sentinel') if (root / '.sentinel').exists() else Path(os.path.abspath(root))
    if real.parent != real_root:
        raise ValueError(f'file is outside the exact authorized directory: {real}')
    return real


def read_val_rows():
    with E16_VAL.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 40 or len({row['case_id'] for row in rows}) != 40:
        raise ValueError('the E16 fixed Val40 index is incomplete or duplicated')
    if sum(int(row['label']) for row in rows) != 20:
        raise ValueError('the fixed Val40 index does not have the expected class balance')
    return sorted(rows, key=lambda row: row['case_id'])


def memory_snapshot():
    cg = Path('/sys/fs/cgroup/memory')
    stat = dict(line.split() for line in (cg / 'memory.stat').read_text().splitlines())
    events = dict(line.split() for line in (cg / 'memory.oom_control').read_text().splitlines())
    return {
        'current_bytes': int((cg / 'memory.usage_in_bytes').read_text()),
        'limit_bytes': int((cg / 'memory.limit_in_bytes').read_text()),
        'anon_bytes': int(stat['total_rss']),
        'file_bytes': int(stat['total_cache']),
        'inactive_file_bytes': int(stat['total_inactive_file']),
        'oom_kill': int(events['oom_kill']),
        'failcnt': int((cg / 'memory.failcnt').read_text()),
    }


def main():
    E17.mkdir(parents=True, exist_ok=True)
    system = json.loads(E12_CONFIG.read_text(encoding='utf-8'))
    e16_system = json.loads(E16_CONFIG.read_text(encoding='utf-8'))
    if e16_system.get('recommendation') != 'System C' or e16_system.get('decision') != 'NO_GO_REPLACEMENT':
        raise ValueError('E16 deployment decision is not the frozen System C recommendation')
    if system.get('generator', {}).get('domain') != 'V5' or system.get('classifier', {}).get('calibration', {}).get('threshold') != 0.5:
        raise ValueError('upstream official generator or threshold differs from E17 protocol')

    member_roles = [member['role'] for member in system['classifier']['members']]
    if [member['name'] for member in system['classifier']['members']] != ['E10-503', 'E10-1208', 'E10-2026']:
        raise ValueError('System C member order or identity differs from the fixed protocol')
    weights = {}
    for role, item in system['weights'].items():
        path = Path(item['path'])
        path = no_symlink_path(path)
        actual = sha256(path)
        if actual != item['sha256']:
            raise ValueError(f'weight identity mismatch for {role}: {path}')
        weights[role] = {'path': str(path), 'sha256': actual, 'size_bytes': path.stat().st_size}
    if [weights[role]['sha256'] for role in member_roles] != [
        '3912315a506d3e33fe285c3e851418cba3fc337c86fa5b189abebef2b6371353',
        '492a5c07e7d02a9f96effe2bb21d017a25151ead00df025f6fa453cc0e8b8603',
        'a0f03ca61d466290fadb79602bf8e4c9ed04171e0ae06a8b4ce7bb7906b18597',
    ]:
        raise ValueError('System C formal member SHA256 differs from the frozen signatures')

    code = {}
    for path, expected in system['code_sha256'].items():
        source = Path(path)
        actual = sha256(source)
        code[path] = {'sha256': actual, 'expected_sha256': expected, 'match': actual == expected}
        if actual != expected:
            raise ValueError(f'upstream code identity mismatch: {source}')

    # The dependency identity binds the executable production control layer.
    # Analysis and report helpers are recorded separately after execution and
    # cannot silently change the entry point used by an existing receipt.
    own_code = {
        str(path): sha256(path)
        for path in sorted((E17 / 'code').glob('*.py'))
        if path.name != '__init__.py'
    }
    upstream_hash = sha256(E12_CONFIG)
    e16_hash = sha256(E16_CONFIG)
    e12_relative = E17 / 'configs/production_system.json'
    production = {
        'schema': 'e17.fire.production.v1',
        'status': 'FROZEN_UPSTREAMS_PENDING_E17_ACCEPTANCE',
        'deployment': 'System C',
        'generator': 'V5',
        'calibration': 'raw',
        'threshold': 0.5,
        'combination': 'mean(FP64 sigmoid of the three formal member logits)',
        'upstream_system_config': str(E12_CONFIG),
        'upstream_system_config_sha256': upstream_hash,
        'frozen_deployment_decision': {'path': str(E16_CONFIG), 'sha256': e16_hash,
                                       'decision': e16_system['decision'],
                                       'recommendation': e16_system['recommendation']},
        'upstream_inference_entrypoint': str(ROOT / 'experiments/experiment11_v5_refinement_domain_robust_diagnosis/code/final_inference.py'),
        'weight_roles': weights,
        'classifier_members': system['classifier']['members'],
        'e17_mode': 'DEVELOPMENT_ACCEPTANCE only; competition mode disabled pending authorization',
        'authorization_manifest': str(E17 / 'configs/acceptance_manifest.json'),
    }
    atomic_json(e12_relative, production)

    manifest_rows = []
    for row in read_val_rows():
        case = row['case_id']
        source = checked_under(DATA / 'plain' / f'{case}_plain_0000.nii.gz', DATA / 'plain')
        scta = checked_under(V5_OUTPUT / f'{case}_enhance.nii.gz', V5_OUTPUT)
        cache_meta = V5_CACHE / f'{case}.json'
        if not cache_meta.is_file():
            raise ValueError(f'missing audited V5 cache provenance for {case}')
        cache_meta_data = json.loads(cache_meta.read_text(encoding='utf-8'))
        if cache_meta_data.get('native_scta') != str(scta):
            raise ValueError(f'V5 cache provenance points to a different native artifact for {case}')
        manifest_rows.append({
            'case_id': case,
            'label': int(row['label']),
            'scope': 'DEVELOPMENT_ACCEPTANCE',
            'queue': 'Val40',
            'ncct': {'path': str(source), 'sha256': sha256(source), 'size_bytes': source.stat().st_size},
            'scta': {'path': str(scta), 'sha256': sha256(scta), 'size_bytes': scta.stat().st_size,
                     'provenance': 'E10 G1 audited V5 artifact, content-bound for this replay',
                     'cache_metadata_path': str(cache_meta),
                     'cache_metadata_sha256': sha256(cache_meta),
                     'cache_sha256': cache_meta_data.get('cache_sha256'),
                     'generator_sha256': cache_meta_data.get('generator_sha256'),
                     'refiner_sha256': cache_meta_data.get('refiner_sha256'),
                     'prior_protocol': cache_meta_data.get('prior_protocol')},
            'spacing_z_mm': float(row['spacing_z_mm']),
            'selector_metadata_source': str(E16_VAL),
        })
    queue = {
        'schema': 'e17.fire.authorized_queue.v1',
        'authorization': {
            'status': 'AUTHORIZED_FOR_DEVELOPMENT_ACCEPTANCE',
            'scope': 'Val40 only',
            'basis': 'explicit caller authorization in this execution request',
            'competition_inference': False,
            'automatic_directory_enumeration': False,
            'input_roots': [str(DATA / 'plain'), str(V5_OUTPUT)],
            'case_count': 40,
        },
        'cases': manifest_rows,
    }
    queue['queue_sha256'] = digest(queue)
    atomic_json(E17 / 'configs/acceptance_manifest.json', queue)

    dependencies = {
        'schema': 'e17.fire.dependencies.v1',
        'upstream_config': {'path': str(E12_CONFIG), 'sha256': upstream_hash},
        'frozen_deployment_decision': {'path': str(E16_CONFIG), 'sha256': e16_hash},
        'upstream_code': code,
        'e17_code': own_code,
        'formal_weights': weights,
        'e16_commit_reported_by_caller': 'a786634f573e491eb976a9a44249f667c99d7079',
        'workspace_git_checkout': False,
    }
    atomic_json(E17 / 'configs/dependencies.json', dependencies)
    atomic_json(E17 / 'configs/final_system.json', {
        **production,
        'status': 'PENDING_EXECUTION',
        'recommendation': 'System C',
        'research_candidate': 'E16 G2, research only',
        'authorization': queue['authorization'],
        'new_Test80_access': False,
        'old_Test200_new_access': False,
        'official_submission_contract': 'NOT_CONFIRMED',
    })

    try:
        ppu = subprocess.run(['ppu-smi'], check=True, text=True, capture_output=True, timeout=10).stdout
    except Exception as error:
        ppu = f'UNAVAILABLE: {type(error).__name__}: {error}'
    try:
        actual_commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], check=True,
                                       text=True, capture_output=True, timeout=5).stdout.strip()
    except Exception:
        actual_commit = None
    packages = {}
    for name in ('torch', 'numpy', 'scipy', 'nibabel', 'scikit-learn', 'TotalSegmentator'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = 'NOT_INSTALLED'
    audit = {
        'schema': 'e17.fire.audit.v1',
        'status': 'PASS',
        'at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'workspace': str(ROOT),
        'workspace_git_head': actual_commit,
        'caller_reported_e16_commit': 'a786634f573e491eb976a9a44249f667c99d7079',
        'upstream_config': {'path': str(E12_CONFIG), 'sha256': upstream_hash},
        'official_model_weights': weights,
        'official_classifier_members': member_roles,
        'upstream_code': code,
        'environment': {'python': sys.version, 'platform': platform.platform(), 'packages': packages,
                        'ppu_smi': ppu, 'cgroup': memory_snapshot()},
        'dataset_queue': {'path': str(E17 / 'configs/acceptance_manifest.json'),
                          'cases': len(manifest_rows), 'queue_sha256': queue['queue_sha256'],
                          'positive': sum(case['label'] for case in manifest_rows),
                          'negative': len(manifest_rows) - sum(case['label'] for case in manifest_rows)},
        'isolation': {'old_Test200_new_access': False, 'new_Test80_access': False,
                      'competition_queue_access': False},
    }
    atomic_json(E17 / 'results/audit.json', audit)
    state = {
        'schema': 'e17.fire.run_state.v1',
        'status': 'RUNNING',
        'phase': 'G0_AUDIT_COMPLETE',
        'updated_at': audit['at'],
        'training_jobs': 0,
        'results': {'G0': 'PASS'},
        'queue_sha256': queue['queue_sha256'],
        'new_Test80_access': False,
        'old_Test200_new_access': False,
    }
    atomic_json(E17 / 'run_state.json', state)
    print(json.dumps({'status': 'PASS', 'queue_sha256': queue['queue_sha256'],
                      'queue_cases': len(manifest_rows), 'weights': weights,
                      'code_dependencies': len(code), 'cgroup': memory_snapshot()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
