"""Frozen workspace paths, authorized cohorts and atomic artifact I/O."""
from __future__ import annotations

import csv
from datetime import datetime
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
E07 = Path('/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation')
E08 = Path('/model/ISCDM-2026/experiments/experiment08_aorta_fidelity_robust_diagnosis')
E09 = Path('/model/ISCDM-2026/experiments/experiment09_aorta_refinement_ensemble')
E10 = Path('/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization')
E11 = Path('/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis')
E12 = Path('/model/ISCDM-2026/experiments/experiment12_matched_domain_branch_audit_ncct_complement')
SAFE_MANIFEST = E10 / 'configs/case_manifest.csv'
SELECTED = PROJECT / 'selected_cases.csv'
DATA = PROJECT / '训练验证'
FLEXICT = E07 / 'recovery/official_weights/flexict/FlexiCT-3D.safetensors'
FLEXICT_SHA = '973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47'
SYSTEM_C = E12 / 'configs/final_system.json'
PRIOR_ROOT = E11 / 'runs/G0/verified_priors'
PROTOCOL = ROOT / 'configs/protocol.json'
DHW = (224, 160, 160)
PATCH = 16
GRID = tuple(n // PATCH for n in DHW)
SPACING = 1.5
SHANGHAI = ZoneInfo('Asia/Shanghai')
END = datetime(2026, 12, 6, 9, 0, tzinfo=SHANGHAI).timestamp()
FREEZE = END - 30 * 60
NO_LARGE_LAUNCH = END - 60 * 60
COUNTS = {'train': 158, 'val': 40, 'test': 200}
NAMES = {'train': 'Train158', 'val': 'Val40', 'test': 'old_Test200'}
GIB = 2**30


def now():
    return datetime.now(SHANGHAI).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def drop_stream(file, offset=0, length=0):
    if hasattr(os, 'posix_fadvise'):
        os.posix_fadvise(file.fileno(), offset, length, os.POSIX_FADV_DONTNEED)


def drop(path):
    with Path(path).open('rb') as file:
        drop_stream(file)


def sha256(path):
    """Bound cache accumulation even for several large source NIfTI reads."""
    hash_value = hashlib.sha256()
    with Path(path).open('rb', buffering=0) as file:
        block_size = 8 * 1024 * 1024
        offset = 0
        while block := file.read(block_size):
            hash_value.update(block)
            drop_stream(file, offset, len(block))
            offset += len(block)
        drop_stream(file)
    return hash_value.hexdigest()


def identity(path, checksum=None):
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    record = {'path': str(resolved), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if checksum is not None:
        record['sha256'] = checksum
    return record


def validate_identity(path, record, hash_content=True):
    current = identity(path, sha256(path) if hash_content else None)
    expected = record if hash_content else {k: v for k, v in record.items() if k != 'sha256'}
    if current != expected:
        raise ValueError(f'identity mismatch for {path}')
    return current


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    temp.replace(path)


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def append_summary(title, body):
    path = PROJECT / '总结'
    lock = ROOT / 'results/summary.lock'
    heading = f'## {title}'
    with lock.open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        contents = path.read_bytes()
        if heading.encode('utf-8') in contents:
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.e13-summary-', delete=False) as out:
            temporary = Path(out.name)
            try:
                out.write(contents)
                out.write(f'\n\n{heading}（{now()}）\n\n{body.rstrip()}\n'.encode())
                shutil.copymode(path, temporary)
                out.flush()
                os.fsync(out.fileno())
                temporary.replace(path)
                dir_fd = os.open(path.parent, os.O_DIRECTORY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            finally:
                temporary.unlink(missing_ok=True)


def ncct_path(split, case):
    return DATA / split / 'plain' / f'{case}_plain_0000.nii.gz'


def cohort(split):
    if split not in COUNTS:
        raise ValueError(f'unauthorized split {split}')
    with SAFE_MANIFEST.open(newline='', encoding='utf-8-sig') as stream:
        fixed = {row['id']: row for row in csv.DictReader(stream) if row['split'] == split}
    if len(fixed) != COUNTS[split] or any(not re.fullmatch(r'[A-Za-z0-9-]+', case) for case in fixed):
        raise ValueError(f'invalid audited E10 allowlist for {split}')
    # Select by the reviewed E10 identifiers before decoding any selected_cases.csv row.
    alternatives = b'|'.join(re.escape(case.encode('ascii')) for case in fixed)
    authorized_row = re.compile(rb'(?m)^(?:' + alternatives + rb'),[^\r\n]*')
    with SELECTED.open('rb') as fd, mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as shared:
        header = shared.readline().decode('utf-8-sig')
        records = csv.DictReader([header, *(m.group().decode('utf-8') for m in authorized_row.finditer(shared))])
        rows = {}
        for source in records:
            if source['split'] != split:
                raise ValueError(f'ambiguous split for allowlisted ID {source["id"]}')
            case = source['id']
            expected = fixed[case]
            if (case in rows or source['label'] != expected['label']
                    or source['patient_group'] != expected['patient_group']
                    or expected['source_ncct'] != str(ncct_path(split, case))):
                raise ValueError(f'cohort identity mismatch for {split}/{case}')
            row = {key: source[key] for key in ('id', 'hospital', 'equipment', 'patient_group')}
            row.update(label=int(source['label']), spacing_z=float(source['spacing_z_nifti']),
                       registration_pass=source['registration_pass'] == '1', qc_pass=source['qc_pass'] == '1')
            if split == 'train':
                row['source_cta'] = expected['source_cta']
            rows[case] = row
    if set(rows) != set(fixed) or len({r['patient_group'] for r in rows.values()}) != COUNTS[split]:
        raise ValueError(f'incomplete or duplicated cohort {split}')
    return dict(sorted(rows.items()))
