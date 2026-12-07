"""Supplement the formal scheduler telemetry with file-cache and I/O-wait fields."""
from __future__ import annotations

import csv
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CGROUP = Path('/sys/fs/cgroup/memory')
OUTPUT = ROOT / 'runs/resource_supplement.csv'
STOP = False


def stop(*_):
    global STOP
    STOP = True


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def cgroup():
    stat = {key: int(value) for key, value in
            (line.split()[:2] for line in (CGROUP / 'memory.stat').read_text().splitlines())}
    events = {key: int(value) for key, value in
              (line.split()[:2] for line in (CGROUP / 'memory.oom_control').read_text().splitlines()
               if len(line.split()) >= 2)}
    return {
        'current': int((CGROUP / 'memory.usage_in_bytes').read_text()),
        'limit': int((CGROUP / 'memory.limit_in_bytes').read_text()),
        'peak': int((CGROUP / 'memory.max_usage_in_bytes').read_text()),
        'anon': stat.get('rss', stat.get('anon', 0)),
        'file': stat.get('cache', stat.get('file', 0)),
        'inactive_file': stat.get('inactive_file', 0),
        'active_file': stat.get('active_file', 0),
        'failcnt': int((CGROUP / 'memory.failcnt').read_text()),
        'oom_kill': events.get('oom_kill', 0),
        'under_oom': events.get('under_oom', 0),
    }


def io_counters():
    line = next(item for item in Path('/proc/stat').read_text().splitlines() if item.startswith('cpu '))
    values = [int(value) for value in line.split()[1:]]
    return sum(values), values[4]


def io_pressure():
    path = Path('/proc/pressure/io')
    if not path.exists():
        return {}
    pressure = path.read_text().splitlines()
    result = {}
    for line in pressure:
        fields = dict(item.split('=') for item in line.split()[1:])
        result[f'{line.split()[0]}_avg10'] = fields.get('avg10')
        result[f'{line.split()[0]}_total'] = fields.get('total')
    return result


def ppu():
    result = subprocess.run([
        'nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
    return {int(parts[0].strip()): {
        'used_mib': int(parts[1].strip()), 'total_mib': int(parts[2].strip()),
        'utilization': int(parts[3].strip()),
    } for parts in (line.split(',') for line in result.stdout.splitlines())}


def main():
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    columns = ('at_bjt', 'cgroup_current_bytes', 'cgroup_limit_bytes', 'cgroup_peak_bytes',
               'anon_bytes', 'file_bytes', 'inactive_file_bytes', 'active_file_bytes',
               'failcnt', 'oom_kill', 'under_oom', 'disk_free_bytes', 'cpu_iowait_percent',
               'io_some_avg10', 'io_some_total', 'io_full_avg10', 'io_full_total',
               'ppu0_mib', 'ppu1_mib', 'ppu0_util', 'ppu1_util')
    previous_total, previous_wait = io_counters()
    with OUTPUT.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        while not STOP:
            mem = cgroup()
            cards = ppu()
            total, wait = io_counters()
            total_delta = total - previous_total
            wait_delta = wait - previous_wait
            pressure = io_pressure()
            free = os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize
            writer.writerow({
                'at_bjt': now(), 'cgroup_current_bytes': mem['current'],
                'cgroup_limit_bytes': mem['limit'], 'cgroup_peak_bytes': mem['peak'],
                'anon_bytes': mem['anon'], 'file_bytes': mem['file'],
                'inactive_file_bytes': mem['inactive_file'], 'active_file_bytes': mem['active_file'],
                'failcnt': mem['failcnt'], 'oom_kill': mem['oom_kill'], 'under_oom': mem['under_oom'],
                'disk_free_bytes': free,
                'cpu_iowait_percent': (100 * wait_delta / total_delta) if total_delta > 0 else 0.0,
                'io_some_avg10': pressure.get('some_avg10'), 'io_some_total': pressure.get('some_total'),
                'io_full_avg10': pressure.get('full_avg10'), 'io_full_total': pressure.get('full_total'),
                'ppu0_mib': cards.get(0, {}).get('used_mib'),
                'ppu1_mib': cards.get(1, {}).get('used_mib'),
                'ppu0_util': cards.get(0, {}).get('utilization'),
                'ppu1_util': cards.get(1, {}).get('utilization'),
            })
            stream.flush()
            previous_total, previous_wait = total, wait
            for _ in range(10):
                if STOP:
                    break
                time.sleep(.5)


if __name__ == '__main__':
    main()
