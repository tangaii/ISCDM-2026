"""E12 local runtime paths and fixed cohort services."""
from __future__ import annotations
import csv
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path('/model/ISCDM-2026/experiments/experiment12_matched_domain_branch_audit_ncct_complement')
PROJECT = Path('/model/ISCDM-2026')
E07 = PROJECT / 'experiments/experiment07_safe_recovery_innovation'
E08 = PROJECT / 'experiments/experiment08_aorta_fidelity_robust_diagnosis'
E09 = PROJECT / 'experiments/experiment09_aorta_refinement_ensemble'
E10 = PROJECT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E11 = PROJECT / 'experiments/experiment11_v5_refinement_domain_robust_diagnosis'
FLEXICT = E07 / 'recovery/official_weights/flexict/FlexiCT-3D.safetensors'
DATA = PROJECT / '训练验证'
DEADLINE = datetime.fromisoformat('2026-12-05T21:00:00+08:00').timestamp()
sys.path.extend([str(E07/'code'), str(E07/'vendor/flexict'), str(E07/'envs/madunet_pkgs')])

def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + chr(10), encoding='utf-8')
    os.replace(temporary, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f'empty CSV {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)

def cases(split):
    from cohort import selected_rows
    expected = {'train': 158, 'val': 40, 'test': 200}
    rows = sorted(selected_rows(split), key=lambda row: row['id'])
    if len(rows) != expected[split] or len({row['id'] for row in rows}) != expected[split]:
        raise ValueError(f'unexpected {split} cohort {len(rows)}')
    return rows

def ncct_path(split, case_id):
    return DATA / split / 'plain' / f'{case_id}_plain_0000.nii.gz'

def torch_runtime():
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

def amp(device):
    import torch
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported())

class Stop:
    def __init__(self, until=DEADLINE):
        self.requested = False
        self.until = until
        signal.signal(signal.SIGTERM, self._stop)
        signal.signal(signal.SIGINT, self._stop)

    def _stop(self, *_):
        self.requested = True

    def __bool__(self):
        return self.requested or time.time() >= self.until
