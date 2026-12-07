"""Single-lock admission and resource telemetry for E18 post-training work."""
from __future__ import annotations

import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from e18_settings import GIB, RESULTS, ROOT, RUNS, atomic_json, now

CGROUP = Path('/sys/fs/cgroup/memory')
LOCK = RUNS / '.global_admission.lock'
STOP = False


def memory():
    stat = {key: int(value) for key, value in
            (line.split()[:2] for line in (CGROUP / 'memory.stat').read_text().splitlines())}
    return {
        'current': int((CGROUP / 'memory.usage_in_bytes').read_text()),
        'limit': int((CGROUP / 'memory.limit_in_bytes').read_text()),
        'anon': stat.get('rss', stat.get('anon', 0)),
        'file': stat.get('cache', stat.get('file', 0)),
        'failcnt': int((CGROUP / 'memory.failcnt').read_text()),
        'oom_kill': int(next((line.split()[1] for line in (CGROUP / 'memory.oom_control').read_text().splitlines()
                              if line.startswith('oom_kill ')), '0')),
    }


def cards():
    result = subprocess.run([
        'nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
    values = {}
    for line in result.stdout.splitlines():
        index, used, total, utilization = [item.strip() for item in line.split(',')]
        values[int(index)] = {'used_mib': int(used), 'total_mib': int(total),
                              'utilization': int(utilization)}
    return values


def stop(*_):
    global STOP
    STOP = True


def command(kind, arguments):
    python = sys.executable
    scripts = ROOT / 'code'
    if kind == 'robustness':
        return [python, '-B', str(scripts / 'robustness.py'), *arguments]
    if kind == 'analysis_oof':
        return [python, '-B', str(scripts / 'analysis.py'), '--oof-only']
    if kind == 'selection_prepare':
        return [python, '-B', str(scripts / 'selection.py'), 'prepare']
    if kind == 'selection_finalize':
        return [python, '-B', str(scripts / 'selection.py'), 'finalize']
    if kind == 'analysis_full':
        return [python, '-B', str(scripts / 'analysis.py')]
    if kind == 'acceptance':
        return [python, '-B', str(scripts / 'acceptance.py')]
    if kind == 'coverage':
        return [python, '-B', str(scripts / 'coverage_reaudit.py')]
    raise ValueError(f'unsupported evaluation kind {kind}')


def run(kind, arguments):
    global STOP
    if kind == 'robustness' and len(arguments) != 1:
        raise ValueError('robustness requires exactly one frozen group name')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    initial = memory()
    initial_cards = cards()
    started_at = now()
    if initial['limit'] < 160 * GIB or initial['current'] + 4 * GIB >= 115 * GIB:
        raise RuntimeError(f'global admission rejected {kind}: memory snapshot {initial}')
    if any(value['used_mib'] >= 70 * 1024 for value in initial_cards.values()):
        raise RuntimeError(f'global admission rejected {kind}: PPU memory snapshot {initial_cards}')
    monitor_path = RUNS / 'evaluation_resource_monitor.csv'
    events_path = RUNS / 'evaluation_events.jsonl'
    start = time.monotonic()
    peaks = {'current': initial['current'], 'anon': initial['anon'], 'file': initial['file']}
    gpu_peaks = {index: value['used_mib'] for index, value in initial_cards.items()}
    minimum_disk = os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize
    process = None
    status = 'STARTING'
    error = None
    with monitor_path.open('a', newline='', encoding='utf-8') as monitor:
        fields = ('at_bjt', 'kind', 'elapsed_seconds', 'cgroup_current_bytes', 'anon_bytes',
                  'file_bytes', 'oom_kill', 'failcnt', 'disk_free_bytes', 'ppu0_mib',
                  'ppu1_mib', 'ppu0_util', 'ppu1_util', 'status')
        writer = csv.DictWriter(monitor, fieldnames=fields)
        if monitor.tell() == 0:
            writer.writeheader()
        env = os.environ.copy()
        if kind == 'robustness' or kind == 'acceptance':
            env['CUDA_VISIBLE_DEVICES'] = '0'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
        with (RUNS / f'evaluation_{kind}.log').open('ab') as log:
            try:
                process = subprocess.Popen(command(kind, arguments), cwd=ROOT, env=env,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                status = 'RUNNING'
                with events_path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'at_bjt': now(), 'kind': kind, 'event': 'start',
                                             'pid': process.pid, 'initial_memory': initial,
                                             'initial_ppu': initial_cards}, ensure_ascii=False) + '\n')
                    stream.flush()
                signal.signal(signal.SIGINT, stop)
                signal.signal(signal.SIGTERM, stop)
                while process.poll() is None:
                    current = memory()
                    current_cards = cards()
                    disk = os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize
                    for key in peaks:
                        peaks[key] = max(peaks[key], current[key])
                    for index, value in current_cards.items():
                        gpu_peaks[index] = max(gpu_peaks.get(index, 0), value['used_mib'])
                    minimum_disk = min(minimum_disk, disk)
                    writer.writerow({
                        'at_bjt': now(), 'kind': kind, 'elapsed_seconds': time.monotonic() - start,
                        'cgroup_current_bytes': current['current'], 'anon_bytes': current['anon'],
                        'file_bytes': current['file'], 'oom_kill': current['oom_kill'],
                        'failcnt': current['failcnt'], 'disk_free_bytes': disk,
                        'ppu0_mib': current_cards.get(0, {}).get('used_mib'),
                        'ppu1_mib': current_cards.get(1, {}).get('used_mib'),
                        'ppu0_util': current_cards.get(0, {}).get('utilization'),
                        'ppu1_util': current_cards.get(1, {}).get('utilization'), 'status': status,
                    })
                    monitor.flush()
                    emergency = (current['current'] >= 128 * GIB
                                 or current['oom_kill'] > initial['oom_kill']
                                 or current['failcnt'] > initial['failcnt']
                                 or any(value['used_mib'] >= 81920 for value in current_cards.values()))
                    shrink = current['current'] >= 120 * GIB or disk < 50 * GIB
                    if emergency or shrink or STOP:
                        status = 'STOPPING_FOR_RESOURCE' if not STOP else 'STOPPING_FOR_OPERATOR'
                        process.terminate()
                        try:
                            process.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            process.kill()
                        break
                    time.sleep(2)
                return_code = process.wait()
                status = 'COMPLETE' if return_code == 0 else 'FAILED'
                with events_path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'at_bjt': now(), 'kind': kind, 'event': 'finish',
                                             'return_code': return_code, 'status': status}, ensure_ascii=False) + '\n')
                    stream.flush()
            except Exception as exception:
                error = f'{type(exception).__name__}: {exception}'
                status = 'FAILED'
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait(timeout=20)
                raise
    output = {
        'status': status, 'kind': kind, 'arguments': arguments,
        'started_at_bjt': started_at, 'finished_at_bjt': now(),
        'elapsed_seconds': time.monotonic() - start,
        'initial_memory': initial, 'observed_peak': peaks, 'initial_ppu': initial_cards,
        'peak_ppu_mib': gpu_peaks, 'minimum_disk_free_bytes': minimum_disk,
        'cgroup_limit_verified': initial['limit'] >= 160 * GIB,
        'new_Test80_access': False, 'old_Test200_new_access': False,
        'error': error,
    }
    atomic_json(RESULTS / 'evaluation_resource_audit.json', output)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    return 0 if status == 'COMPLETE' else 1


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('robustness', 'analysis_oof', 'selection_prepare',
                                         'selection_finalize', 'analysis_full', 'acceptance', 'coverage'))
    parser.add_argument('arguments', nargs='*')
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(run(args.kind, args.arguments))


if __name__ == '__main__':
    main()
