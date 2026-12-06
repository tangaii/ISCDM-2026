"""E12 PPU sampling plus the memory statistics available on each cgroup version."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess

from settings import E12, GIB

spec = importlib.util.spec_from_file_location('e12_runner_readonly', E12 / 'code/e12_resource_runner.py')
e12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e12)


def number(path):
    value = path.read_text().strip()
    return None if value == 'max' else int(value)


def key_values(path):
    return {key: int(value) for key, value in
            (line.split() for line in path.read_text().splitlines())}


def memory():
    base = Path('/sys/fs/cgroup')
    if (base / 'memory.current').is_file():
        stats, events = key_values(base / 'memory.stat'), key_values(base / 'memory.events')
        return {'version': 2, 'current': number(base / 'memory.current'),
                'limit': number(base / 'memory.max'), 'anon': stats['anon'], 'file': stats['file'],
                'oom': events['oom'], 'oom_kill': events['oom_kill'], 'failcnt': None,
                'event_source': 'memory.events', 'under_oom': None, 'events': events}
    base /= 'memory'
    stats = key_values(base / 'memory.stat')
    events = key_values(base / 'memory.oom_control')
    limit = min(number(base / 'memory.limit_in_bytes'), stats.get('hierarchical_memory_limit', 2**63))
    return {'version': 1, 'current': number(base / 'memory.usage_in_bytes'), 'limit': limit,
            'anon': stats['total_rss'], 'file': stats['total_cache'], 'oom': None,
            'oom_kill': events['oom_kill'], 'failcnt': number(base / 'memory.failcnt'),
            'under_oom': events['under_oom'], 'event_source': 'memory.oom_control + memory.failcnt',
            'events': events}


def ppu():
    # The CUDA-compatibility SMI exposes the same physical devices in a stable CSV form.
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True, capture_output=True, timeout=2, check=True)
        cards = {}
        for line in result.stdout.splitlines():
            number, used, total, utilization = map(int, line.split(','))
            cards[number] = {'used_mib': used, 'total_mib': total, 'util_percent': utilization}
        if set(cards) == {0, 1}:
            return cards
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    cards = {record['ppu']: record for record in e12.ppu_state().get('cards', [])}
    if set(cards) != {0, 1}:
        raise RuntimeError('both physical PPUs must be visible')
    return cards


def disk_free():
    stat = os.statvfs('/model')
    return stat.f_bavail * stat.f_frsize


def cpu_io(pid):
    try:
        base = Path('/proc') / str(pid)
        cols = (base / 'stat').read_text().rsplit(')', 1)[1].split()
        io = key_values_with_colons(base / 'io')
        return ((int(cols[11]) + int(cols[12])) / os.sysconf('SC_CLK_TCK'),
                io['read_bytes'], io['write_bytes'], io['rchar'], io['wchar'])
    except (FileNotFoundError, ProcessLookupError):
        return (0, 0, 0, 0, 0)


def key_values_with_colons(path):
    return {key.rstrip(':'): int(value) for key, value in
            (line.split() for line in path.read_text().splitlines())}


def memory_level(usage):
    bounds = ((128, 'EXIT'), (125, 'EMERGENCY'), (120, 'SAFE_STOP_LOW'),
              (115, 'ESSENTIAL_ONLY'), (110, 'NO_EXPANSION'), (105, 'WATCH_CACHE'))
    return next((name for threshold, name in bounds if usage >= threshold * GIB), 'NORMAL')

