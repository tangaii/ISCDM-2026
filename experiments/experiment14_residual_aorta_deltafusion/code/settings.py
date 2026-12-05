"""Workspace boundaries and shared artifact I/O for E14."""
from __future__ import annotations

import csv
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
E03, E05, E07, E08, E09, E10, E11, E12, E13 = (
    next(ROOT.parent.glob(f'experiment{n:02d}_*')) for n in (3, 5, 7, 8, 9, 10, 11, 12, 13)
)
CONFIGS, RESULTS, RUNS, CACHE = (ROOT / p for p in ('configs', 'results', 'runs', 'cache'))
PROTOCOL = CONFIGS / 'protocol.json'
DATA = PROJECT / '训练验证'
SYSTEM_C = E12 / 'configs/final_system.json'
E13_G4 = E13 / 'configs/final_system.json'
E13_COMMIT = 'c003851ba78ecf50f75fabd43bf5541fd2ad6e8b'
FLEXICT = E07 / 'recovery/official_weights/flexict/FlexiCT-3D.safetensors'
FLEXICT_SHA = '973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47'
DHW, GRID, SPACING, PATCH = (224, 160, 160), (14, 10, 10), 1.5, 16
VIEW_PROTOCOL = 'e09-native-crop-then-resample-1p5mm-center-hu-f32-v2'
PREPROCESS = 'e14-e10-hu-delta-full-grid-xy-v1'
ARCHITECTURE = 'e14-residual-aorta-deltafusion-v1'
GIB = 2**30
BJT = ZoneInfo('Asia/Shanghai')
COUNTS = {'train': 158, 'val': 40, 'test': 200}
SEEDS = (503, 1208)
GROUPS = tuple(f'G{i}' for i in range(1, 7))
V5_ROLES = ('v2', 'v4', 'v5_refiner', 'totalseg_crop', 'totalseg_fast')
EXCLUDED = ('CT202202080242', 'CT202208040959')

sys.path.extend(map(str, (E10 / 'code/classifier', E07 / 'vendor/flexict')))


def upstream(path, name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


historical_settings = upstream(E13 / 'code/settings.py', 'e13_settings')
atomic_json = historical_settings.atomic_json
atomic_csv = historical_settings.atomic_csv
sha256 = historical_settings.sha256
digest = historical_settings.digest
read_json = historical_settings.read_json
drop = historical_settings.drop
identity = historical_settings.identity
validate_identity = historical_settings.validate_identity
geometry = upstream(E13 / 'code/geometry.py', 'e13_geometry')
sys.modules.setdefault('geometry', geometry)


def now():
    return datetime.now(BJT).isoformat(timespec='seconds')


def deadline(key):
    return datetime.fromisoformat(read_json(PROTOCOL)['deadline_bjt'][key]).timestamp()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def real_file(path, expected):
    expected = Path(expected)
    require(expected.is_absolute(), 'authorization requires an exact absolute path')
    resolved = Path(path).resolve()
    require(resolved == expected, f'real path is outside the authorized file identity: {path}')
    require(resolved.is_file(), f'authorized file is missing: {resolved}')
    return resolved


def check_ref(record, expected=None, content=True):
    expected = record['path'] if expected is None else expected
    path = real_file(record['path'], expected)
    if 'size' in record:
        validate_identity(path, record, hash_content=content)
    elif content:
        require(sha256(path) == record['sha256'], f'file hash differs: {path}')
    return path


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def run_dir(group, seed, fold=None):
    base = RUNS if fold is None else RUNS / 'OOF' / f'fold{fold}'
    return base / group / f'seed{seed}'


def append_summary(title, body):
    path = PROJECT / '总结'
    heading = f'## 实验14 {title}'
    marker = heading.encode()
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND)
    with os.fdopen(descriptor, 'r+b', buffering=0) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if marker in stream.read():
            return
        payload = f'\n\n{heading}（{now()}）\n\n{body.rstrip()}\n'.encode()
        stream.write(payload)
        os.fsync(stream.fileno())


def save_text(path, contents):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(contents, encoding='utf-8')
    temp.replace(path)


def state(stage, **fields):
    path = ROOT / 'run_state.json'
    previous = read_json(path) if path.exists() else {}
    previous.update(stage=stage, updated_at=now(), **fields)
    atomic_json(path, previous)
