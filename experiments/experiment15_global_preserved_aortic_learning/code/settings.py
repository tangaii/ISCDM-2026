"""E15 paths, immutable upstream references, and atomic artifact helpers."""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
E03 = next(ROOT.parent.glob('experiment03_*'))
E05 = next(ROOT.parent.glob('experiment05_*'))
E07 = next(ROOT.parent.glob('experiment07_*'))
E08 = next(ROOT.parent.glob('experiment08_*'))
E09 = next(ROOT.parent.glob('experiment09_*'))
E10 = next(ROOT.parent.glob('experiment10_*'))
E11 = next(ROOT.parent.glob('experiment11_*'))
E12 = next(ROOT.parent.glob('experiment12_*'))
E13 = next(ROOT.parent.glob('experiment13_*'))
E14 = next(ROOT.parent.glob('experiment14_*'))
CONFIGS, RESULTS, RUNS = (ROOT / p for p in ('configs', 'results', 'runs'))
PROTOCOL = CONFIGS / 'protocol.json'
CODE_MANIFEST = CONFIGS / 'code_manifest.json'
UPSTREAM_AUDIT = E14 / 'results/audit.json'
UPSTREAM_FOLDS = E14 / 'configs/folds.json'
UPSTREAM_PROTOCOL = E14 / 'configs/protocol.json'
DATA = PROJECT / '训练验证'
SYSTEM_C = E12 / 'configs/final_system.json'
E14_G4 = E14 / 'runs/G4'
E14_G1 = E14 / 'runs/G1'
E14_G2 = E14 / 'runs/G2'
E14_OOF = E14 / 'runs/OOF'
E14_CACHE = E14 / 'cache'
E13_AUDIT = E13 / 'results/audit.json'
E13_CTA = E13 / 'results/teacher_audit.json'
E13_G4 = E13 / 'configs/final_system.json'
FLEXICT = E07 / 'recovery/official_weights/flexict/FlexiCT-3D.safetensors'
FLEXICT_SHA = '973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47'
DHW, GRID, SPACING, PATCH = (224, 160, 160), (14, 10, 10), 1.5, 16
PREPROCESS = 'e14-e10-hu-delta-full-grid-xy-v1'
ARCHITECTURE = 'e15-gpal-global-preserved-aortic-learning-v1'
GIB = 2**30
BJT = ZoneInfo('Asia/Shanghai')
SEEDS = (503, 1208)
GROUPS = tuple(f'G{i}' for i in range(1, 7))
EXCLUDED = ('CT202202080242', 'CT202208040959')
sys.path.extend(map(str, (E10 / 'code/classifier', E07 / 'vendor/flexict')))

def upstream(path, name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]

historical_settings = upstream(E13 / 'code/settings.py', 'e15_e13_settings')
atomic_json = historical_settings.atomic_json
atomic_csv = historical_settings.atomic_csv
sha256 = historical_settings.sha256
digest = historical_settings.digest
read_json = historical_settings.read_json
drop = historical_settings.drop
identity = historical_settings.identity
validate_identity = historical_settings.validate_identity
geometry = upstream(E13 / 'code/geometry.py', 'e15_geometry')
sys.modules.setdefault('geometry', geometry)

def now():
    return datetime.now(BJT).isoformat(timespec='seconds')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def real_file(path, expected=None):
    expected = Path(path) if expected is None else Path(expected)
    resolved = Path(path).resolve()
    require(resolved == expected.resolve() and resolved.is_file(), f'file identity or existence failed: {resolved}')
    return resolved

def check_ref(record, expected=None, content=True):
    path = real_file(record['path'], expected or record['path'])
    if content and 'sha256' in record:
        require(sha256(path) == record['sha256'], f'file hash differs: {path}')
    return path

def run_dir(group, seed, fold=None):
    return (RUNS if fold is None else RUNS / 'OOF' / f'fold{fold}') / group / f'seed{seed}'

def append_summary(title, body):
    path = PROJECT / '总结'
    heading = f'## 实验15 {title}'
    with path.open('a+', encoding='utf-8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        if heading in stream.read():
            return
        stream.seek(0, os.SEEK_END)
        stream.write(f'\n\n{heading}（{now()}）\n\n{body.rstrip()}\n')
        stream.flush()
        os.fsync(stream.fileno())

def rows(path):
    import csv
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def state(stage, **fields):
    path = ROOT / 'run_state.json'
    previous = read_json(path) if path.exists() else {}
    previous.update(stage=stage, updated_at=now(), **fields)
    atomic_json(path, previous)

def deadline(key):
    return datetime.fromisoformat(read_json(PROTOCOL)['deadline_bjt'][key]).timestamp()

def verify_code_manifest():
    manifest = read_json(CODE_MANIFEST)
    require(manifest['status'] == 'FROZEN' and manifest['protocol_sha256'] == sha256(PROTOCOL),
            'E15 source manifest is not frozen for this protocol')
    for record in manifest['files']:
        path = real_file(ROOT / record['path'], ROOT / record['path'])
        require(sha256(path) == record['sha256'], f'E15 source code changed: {record["path"]}')
    return sha256(CODE_MANIFEST)
