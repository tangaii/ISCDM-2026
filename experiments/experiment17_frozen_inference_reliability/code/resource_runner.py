"""Sample E17 cgroup, PPU and disk resources without changing other processes."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path('/model/ISCDM-2026')
E17 = ROOT / 'experiments/experiment17_frozen_inference_reliability'
CGROUP = Path('/sys/fs/cgroup/memory')
GIB = 1024 ** 3


def sample_ppu():
    output = subprocess.run(['ppu-smi'], text=True, capture_output=True, timeout=5, check=True).stdout
    devices = {}
    current = None
    for line in output.splitlines():
        match = re.match(r'\|\s*(\d+)\s+PPU-ZW\w+', line)
        if match:
            current = int(match.group(1))
            continue
        if current is None:
            continue
        memory = re.search(r'(\d+)MiB\s*/\s*(\d+)MiB', line)
        util = re.search(r'\|\s*(\d+)%\s+', line)
        if memory:
            devices[current] = {'memory_used_mib': int(memory.group(1)),
                                'memory_total_mib': int(memory.group(2)),
                                'utilization_pct': int(util.group(1)) if util else None}
            current = None
    return devices


def sample():
    stat = dict(line.split() for line in (CGROUP / 'memory.stat').read_text().splitlines())
    oom = dict(line.split() for line in (CGROUP / 'memory.oom_control').read_text().splitlines())
    io = (Path('/sys/fs/cgroup/io.stat').read_text() if Path('/sys/fs/cgroup/io.stat').exists() else '')
    return {
        'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
        'cgroup_bytes': int((CGROUP / 'memory.usage_in_bytes').read_text()),
        'cgroup_limit_bytes': int((CGROUP / 'memory.limit_in_bytes').read_text()),
        'anon_bytes': int(stat['total_rss']), 'file_bytes': int(stat['total_cache']),
        'inactive_file_bytes': int(stat['total_inactive_file']),
        'active_file_bytes': int(stat['total_active_file']),
        'oom_kill': int(oom['oom_kill']), 'failcnt': int((CGROUP / 'memory.failcnt').read_text()),
        'ppu': sample_ppu(), 'disk_free_bytes': shutil.disk_usage(ROOT).free,
        'load_average': os.getloadavg(), 'io_stat': io,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--interval', type=float, default=2.)
    parser.add_argument('--stop-file', type=Path, required=True)
    args = parser.parse_args()
    output_dir = E17 / 'runs' / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'resource_samples.csv'
    started = time.monotonic()
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    samples = []
    fields = ['timestamp', 'cgroup_bytes', 'cgroup_limit_bytes', 'anon_bytes', 'file_bytes',
              'inactive_file_bytes', 'active_file_bytes', 'oom_kill', 'failcnt', 'disk_free_bytes',
              'ppu0_memory_used_mib', 'ppu0_utilization_pct', 'ppu1_memory_used_mib',
              'ppu1_utilization_pct', 'load1', 'load5', 'load15']
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        while not stop_requested and not args.stop_file.exists():
            current = sample()
            samples.append(current)
            ppu = current['ppu']
            row = {key: current[key] for key in fields if key in current}
            row.update({
                'ppu0_memory_used_mib': ppu.get(0, {}).get('memory_used_mib'),
                'ppu0_utilization_pct': ppu.get(0, {}).get('utilization_pct'),
                'ppu1_memory_used_mib': ppu.get(1, {}).get('memory_used_mib'),
                'ppu1_utilization_pct': ppu.get(1, {}).get('utilization_pct'),
                'load1': current['load_average'][0], 'load5': current['load_average'][1],
                'load15': current['load_average'][2],
            })
            writer.writerow(row)
            stream.flush()
            time.sleep(args.interval)
    if not samples:
        samples.append(sample())
    summary = {
        'status': 'PASS', 'run': args.name, 'samples': len(samples),
        'started_at': samples[0]['timestamp'], 'ended_at': samples[-1]['timestamp'],
        'elapsed_seconds': time.monotonic() - started,
        'cgroup_peak_bytes': max(row['cgroup_bytes'] for row in samples),
        'anon_peak_bytes': max(row['anon_bytes'] for row in samples),
        'file_peak_bytes': max(row['file_bytes'] for row in samples),
        'minimum_disk_free_bytes': min(row['disk_free_bytes'] for row in samples),
        'oom_kill_start': samples[0]['oom_kill'], 'oom_kill_end': samples[-1]['oom_kill'],
        'failcnt_start': samples[0]['failcnt'], 'failcnt_end': samples[-1]['failcnt'],
        'ppu_peak_mib': {str(device): max(row['ppu'].get(device, {}).get('memory_used_mib', 0)
                                         for row in samples) for device in (0, 1)},
        'ppu_peak_utilization_pct': {str(device): max(row['ppu'].get(device, {}).get('utilization_pct', 0)
                                                     or 0 for row in samples) for device in (0, 1)},
        'resource_samples_csv': str(csv_path),
        'budget_bytes': 130 * GIB,
    }
    summary['budget_pass'] = summary['cgroup_peak_bytes'] < summary['budget_bytes']
    (output_dir / 'resource_audit.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary['budget_pass'] or summary['oom_kill_end'] != summary['oom_kill_start']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
