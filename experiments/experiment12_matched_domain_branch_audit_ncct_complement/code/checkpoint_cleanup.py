"""Remove verified redundant E12 checkpoints after complete restore acceptance."""
from __future__ import annotations

import os
from pathlib import Path
import stat

import torch

from common import ROOT, atomic_json, read_json
from runtime import identity, now, sha256


RUN = ROOT / 'runs/G2-E/seed1208'
EVIDENCE = RUN / 'checkpoint_cleanup.json'


def references(path, st):
    aliases = {str(p) for p in ROOT.rglob('*')
               if p.is_symlink() and p.resolve(strict=False) == path}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / 'fd').iterdir():
                try:
                    other = fd.stat()
                    if (other.st_dev, other.st_ino) == (st.st_dev, st.st_ino):
                        aliases.add(str(fd))
                except OSError:
                    continue
            for row in (proc / 'maps').read_text(errors='replace').splitlines():
                cells = row.split(maxsplit=5)
                if len(cells) < 5 or cells[4] != str(st.st_ino):
                    continue
                dev = os.makedev(*(int(part, 16) for part in cells[3].split(':')))
                if dev == st.st_dev or (len(cells) == 6 and cells[5] == str(path)):
                    aliases.add(f'{proc}/maps: {row}')
        except (ProcessLookupError, FileNotFoundError):
            continue
    return sorted(aliases)


def candidate_entry(path, expected_signature, verification):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError(f'must be an unshared regular file: {path}')
    record = identity(path, sha256(path))
    if path.name == 'latest.pt':
        if record != {key: verification['resume'][key] for key in record}:
            raise ValueError('resume checkpoint differs from the restored copy')
        reason = '800 updates complete, optimizer/scheduler/RNG restored, best and formal predictions retained'
    else:
        step = int(path.stem.removeprefix('candidate_'))
        data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if data['signature'] != expected_signature or data['best']['steps'] != step:
            raise ValueError(f'candidate checkpoint does not match its training record: {path}')
        del data
        reason = 'fixed-step training candidate; complete best checkpoint and validation history retained'
    if references(path, st):
        raise RuntimeError(f'checkpoint has an open descriptor, mapping or symlink: {path}')
    return {**record, 'device': st.st_dev, 'inode': st.st_ino, 'nlink': st.st_nlink,
            'allocated_bytes': st.st_blocks * 512, 'reason': reason,
            'duplicate_of_best': record['sha256'] == verification['best']['checkpoint']['sha256'],
            'open_mapped_or_symlink': False, 'status': 'PLANNED'}


def main():
    training = read_json(RUN / 'training.json')
    verification = read_json(RUN / 'training_verification.json')
    expected = verification['best']['checkpoint']
    best = Path(expected['path'])
    if (training['status'] != 'COMPLETE' or training['step'] != 800 or verification['status'] != 'COMPLETE'
            or identity(best, sha256(best)) != expected
            or not all(verification['best'][split]['byte_identical'] for split in ('val', 'old_test'))):
        raise ValueError('completed training and restored best are required before checkpoint cleanup')
    paths = [RUN / 'latest.pt', *(RUN / f'candidate_{step:04d}.pt' for step in (200, 400, 600, 800))]
    if EVIDENCE.exists():
        report = read_json(EVIDENCE)
        if report['status'] == 'COMPLETE' and not any(path.exists() for path in paths):
            return
        raise RuntimeError('an existing partial deletion journal requires reconciliation')
    config = read_json(RUN / 'config.json')
    records = [candidate_entry(path, config, verification) for path in paths]
    report = {'status': 'PLANNED', 'created': now(), 'best_retained': expected, 'files': records}
    atomic_json(EVIDENCE, report)
    for record in records:
        path = Path(record['path'])
        st = path.lstat()
        if ((st.st_dev, st.st_ino, st.st_nlink, st.st_size, st.st_mtime_ns) !=
                tuple(record[key] for key in ('device', 'inode', 'nlink', 'size', 'mtime_ns'))
                or references(path, st)):
            raise RuntimeError(f'checkpoint changed or is in use: {path}')
        path.unlink()
        record.update(status='DELETED', removed_at=now())
        atomic_json(EVIDENCE, report)
    report.update(status='COMPLETE', allocated_bytes=sum(record['allocated_bytes'] for record in records))
    atomic_json(EVIDENCE, report)
    print(f'Removed {len(records)} redundant E12 checkpoints; retained verified best.pt.')


if __name__ == '__main__':
    main()
