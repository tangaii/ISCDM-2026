"""Frozen E18 paths and artifact helpers."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
E07 = PROJECT / 'experiments/experiment07_safe_recovery_innovation'
E10 = PROJECT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E13 = PROJECT / 'experiments/experiment13_aorta_aware_patch_evidence'
E14 = PROJECT / 'experiments/experiment14_residual_aorta_deltafusion'
E15 = PROJECT / 'experiments/experiment15_global_preserved_aortic_learning'
CODE = ROOT / 'code'
CONFIGS = ROOT / 'configs'
RESULTS = ROOT / 'results'
RUNS = ROOT / 'runs'
PROTOCOL = CONFIGS / 'protocol.json'
PROTOCOL_LOCK = CONFIGS / 'protocol.sha256'
FOLDS = E15 / 'configs/folds.json'
FLEXICT = E07 / 'recovery/official_weights/flexict/FlexiCT-3D.safetensors'
FLEXICT_SHA = '973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47'
DHW = (224, 160, 160)
GRID = (14, 10, 10)
PATCH = 16
EMBED_DIM = 864
SEEDS = (503, 1208)
GROUPS = tuple(f'G{i}' for i in range(2, 10))
GIB = 2**30
BJT = ZoneInfo('Asia/Shanghai')


def now():
    return datetime.now(BJT).isoformat(timespec='seconds')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb', buffering=0) as stream:
        while block := stream.read(8 * 1024 * 1024):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_protocol():
    locked = PROTOCOL_LOCK.read_text(encoding='utf-8').split()[0]
    require(locked == sha256(PROTOCOL), 'frozen E18 protocol identity changed')
    protocol = read_json(PROTOCOL)
    require(protocol['status'] == 'FROZEN_BEFORE_TRAINING', 'E18 protocol is not frozen')
    upstream_audit = read_json(E14 / 'results/audit.json')
    checkpoint = upstream_audit['upstream']['weights']['flexict']
    require(checkpoint['sha256'] == FLEXICT_SHA and checkpoint['path'] == str(FLEXICT)
            and FLEXICT.is_file(), 'official FlexiCT-3D checkpoint identity differs from the frozen E15 audit')
    require(sha256(FOLDS) == protocol['oof']['fold_sha256'], 'frozen E15 fold list changed')
    return protocol


def run_dir(group, seed, fold=None):
    if fold is None:
        return RUNS / 'full' / group / f'seed{seed}'
    return RUNS / 'oof' / f'fold{fold}' / group / f'seed{seed}'

