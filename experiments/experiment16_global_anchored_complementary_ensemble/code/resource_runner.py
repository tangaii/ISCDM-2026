"""Run the 15 frozen System C OOF tasks with global cgroup admission control."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
RUNS = E16 / 'runs/G1/OOF'
RESULTS = E16 / 'results'
GIB = 2**30
BJT = ZoneInfo('Asia/Shanghai')


def now():
    return datetime.now(BJT).isoformat(timespec='seconds')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def key_values(path):
    result = {}
    for line in path.read_text().splitlines():
        key, value = line.split()[:2]
        result[key.rstrip(':')] = int(value)
    return result


def memory():
    base = Path('/sys/fs/cgroup/memory')
    stat = key_values(base / 'memory.stat')
    control = key_values(base / 'memory.oom_control')
    return {'current': int((base / 'memory.usage_in_bytes').read_text()),
            'limit': int((base / 'memory.limit_in_bytes').read_text()),
            'peak': int((base / 'memory.max_usage_in_bytes').read_text()),
            'anon': stat.get('total_rss', stat.get('rss', 0)),
            'file': stat.get('total_cache', stat.get('cache', 0)),
            'inactive_file': stat.get('total_inactive_file', stat.get('inactive_file', 0)),
            'active_file': stat.get('total_active_file', stat.get('active_file', 0)),
            'oom_kill': control.get('oom_kill', 0), 'under_oom': control.get('under_oom', 0),
            'failcnt': int((base / 'memory.failcnt').read_text())}


def cards():
    result = subprocess.run(['/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi'],
                            capture_output=True, text=True, timeout=3, check=True)
    found = {}
    current_index = None
    for line in result.stdout.splitlines():
        identity = re.search(r'\|\s*(\d+)\s+PPU-ZW810E', line)
        if identity:
            current_index = int(identity.group(1))
            continue
        measurement = re.search(r'\|\s*(\d+)MiB\s*/\s*\d+MiB\s*\|\s*(\d+)%', line)
        if current_index is not None and measurement:
            found[current_index] = {'memory_mib': int(measurement.group(1)),
                                    'util_percent': int(measurement.group(2))}
            current_index = None
    if set(found) != {0, 1}:
        raise RuntimeError(f'could not reliably read both PPUs from ppu-smi: {result.stdout[-1200:]}')
    return found


def disk_free():
    stat = os.statvfs('/model')
    return stat.f_bavail * stat.f_frsize


def process_io(pid):
    try:
        base = Path('/proc') / str(pid)
        stat = (base / 'stat').read_text().rsplit(')', 1)[1].split()
        ticks = int(stat[11]) + int(stat[12])
        io = key_values(base / 'io')
        return {'cpu_seconds': ticks / os.sysconf('SC_CLK_TCK'),
                'read_bytes': io.get('read_bytes', 0), 'write_bytes': io.get('write_bytes', 0),
                'read_chars': io.get('rchar', 0), 'write_chars': io.get('wchar', 0)}
    except (OSError, ValueError, IndexError):
        return {'cpu_seconds': 0., 'read_bytes': 0, 'write_bytes': 0, 'read_chars': 0, 'write_chars': 0}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jobs():
    result = []
    # Keep the long 640-update runs at the front to reduce a long tail.
    for fold in range(1, 6):
        for seed in (1208, 503, 2026):
            updates = {503: 480, 1208: 640, 2026: 320}[seed]
            out = RUNS / f'fold{fold}' / f'seed{seed}'
            result.append({'id': f'F{fold}-S{seed}', 'fold': fold, 'seed': seed,
                           'updates': updates, 'card': None, 'output': out,
                           'command': [sys.executable, '-B', str(E16 / 'code/train_system_c_oof.py'),
                                       '--fold', str(fold), '--seed', str(seed)],
                           'failures': 0, 'wait_until': 0., 'elapsed_seconds': 0.,
                           'last_step': 0})
    return result


def step(job):
    progress = job['output'] / 'progress.json'
    training = job['output'] / 'training.json'
    for path in (progress, training):
        if path.is_file():
            try:
                state = load(path)
                value = state.get('steps', state.get('step', 0))
                if isinstance(value, int):
                    job['last_step'] = max(job['last_step'], value)
            except (OSError, ValueError, TypeError):
                pass
    return job['last_step']


def complete(job):
    path = job['output'] / 'training.json'
    weight = job['output'] / 'best.pt'
    prediction = job['output'] / 'held_predictions.csv'
    verification = job['output'] / 'checkpoint_verification.json'
    if not all(path.is_file() for path in (path, weight, prediction, verification)):
        return False
    try:
        training = load(path)
        checked = load(verification)
        return (training.get('status') == 'COMPLETE' and training.get('steps') == job['updates']
                and training.get('weight_sha256') == sha(weight)
                and training.get('held_predictions_sha256') == sha(prediction)
                and checked.get('status') == 'PASS')
    except (OSError, ValueError, KeyError):
        return False


def event(events_path, name, job=None, **fields):
    record = {'at': now(), 'event': name, **fields}
    if job is not None:
        record.update({'task': job['id'], 'fold': job['fold'], 'seed': job['seed'],
                       'ppu': job.get('card')})
    line = json.dumps(record, ensure_ascii=False)
    with events_path.open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(line, flush=True)


def launch(job, card):
    job['card'] = card
    job['output'].mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': str(card), 'OMP_NUM_THREADS': '2',
                'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'NUMEXPR_NUM_THREADS': '2', 'PYTHONUNBUFFERED': '1',
                'PYTHONDONTWRITEBYTECODE': '1'})
    log_path = job['output'] / 'train.log'
    with log_path.open('ab') as log:
        process = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    job['process'] = process
    job['started_monotonic'] = time.monotonic()
    event(RUNS / 'task_events.jsonl', 'started', job, pid=process.pid)


def stop_for_safety(active, events_path, reason):
    for job in active.values():
        if job.get('signal_at') is None:
            job['process'].send_signal(signal.SIGTERM)
            job['signal_at'] = time.monotonic()
            event(events_path, 'checkpoint_and_pause', job, reason=reason)


def append_summary(title, text):
    import fcntl
    path = ROOT / '总结'
    with (ROOT / '.experiment16_summary.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = path.read_text(encoding='utf-8')
        if title in existing:
            return
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n\n## {title}\n\n{text.rstrip()}\n')
            stream.flush()
            os.fsync(stream.fileno())


def run():
    protocol = load(E16 / 'configs/protocol.json')
    lock_path = E16 / 'runs/.resource_runner.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another E16 resource runner is already active') from exc

        tasks = jobs()
        initial = memory()
        initial_cards = cards()
        if disk_free() < protocol['resource']['disk_min_gib'] * GIB:
            raise RuntimeError('less than the frozen 50 GiB disk reserve remains')
        if initial['current'] >= protocol['resource']['hard_ceiling_gib'] * GIB:
            raise RuntimeError('cgroup already exceeds the E16 memory admission ceiling')
        active = {}
        failed = []
        completed = []
        latest = {job['id']: 0 for job in tasks}
        events_path = RUNS / 'task_events.jsonl'
        resource_path = RUNS / 'resource_monitor.csv'
        report_path = RESULTS / 'resource_audit.json'
        started = now()
        begin = time.monotonic()
        max_active = 0
        max_per_card = {0: 0, 1: 0}
        peaks = {'current': initial['current'], 'anon': initial['anon'], 'file': initial['file']}
        ppu_peak = {i: initial_cards[i]['memory_mib'] for i in (0, 1)}
        disk_min = disk_free()
        oom_start, fail_start = initial['oom_kill'], initial['failcnt']
        windows = {2: {'seconds': 0., 'updates': 0}, 4: {'seconds': 0., 'updates': 0},
                   6: {'seconds': 0., 'updates': 0}}
        last_tick = time.monotonic()
        last_updates = 0
        first_two_started = None
        two_window_elapsed = 0.
        safety_pause = False

        with resource_path.open('a', newline='', encoding='utf-8') as output:
            columns = ['at', 'elapsed_seconds', 'cgroup_bytes', 'anon_bytes', 'file_bytes',
                       'inactive_file_bytes', 'active_file_bytes', 'cgroup_limit_bytes',
                       'oom_kill', 'failcnt', 'disk_free_bytes', 'ppu0_mib', 'ppu1_mib',
                       'ppu0_util', 'ppu1_util', 'active_jobs', 'completed_jobs', 'updates_total',
                       'aggregate_updates_per_second', 'cpu_seconds_active', 'read_bytes_active',
                       'write_bytes_active', 'read_chars_active', 'write_chars_active']
            writer = csv.DictWriter(output, fieldnames=columns)
            if output.tell() == 0:
                writer.writeheader()

            while True:
                tick = time.monotonic()
                for task_id, job in list(active.items()):
                    code = job['process'].poll()
                    if code is None:
                        continue
                    del active[task_id]
                    job['elapsed_seconds'] += tick - job['started_monotonic']
                    original = next(task for task in tasks if task['id'] == task_id)
                    original.update({'elapsed_seconds': job['elapsed_seconds'], 'card': job['card'],
                                     'last_step': max(original['last_step'], job['last_step'])})
                    if code == 0 and complete(job):
                        completed.append(task_id)
                        event(events_path, 'finished', job, exit_code=code,
                              elapsed_seconds=round(job['elapsed_seconds'], 3), steps=job['updates'])
                    elif job.get('signal_at') is not None or code == 75:
                        original['wait_until'] = tick + 10.
                        event(events_path, 'resumable', job, exit_code=code,
                              elapsed_step=step(job), elapsed_seconds=round(job['elapsed_seconds'], 3))
                    else:
                        original['failures'] += 1
                        event(events_path, 'failure', job, exit_code=code,
                              attempt=original['failures'], log=str(job['output'] / 'train.log'))
                        if original['failures'] > 1:
                            failed.append(task_id)
                        else:
                            original['wait_until'] = tick + 8.

                mem = memory()
                ppu = cards()
                free = disk_free()
                for key in peaks:
                    peaks[key] = max(peaks[key], mem[key])
                for card in (0, 1):
                    ppu_peak[card] = max(ppu_peak[card], ppu[card]['memory_mib'])
                disk_min = min(disk_min, free)
                per_card = {i: sum(job['card'] == i for job in active.values()) for i in (0, 1)}
                max_active = max(max_active, len(active))
                max_per_card = {i: max(max_per_card[i], per_card[i]) for i in (0, 1)}
                for task in tasks:
                    latest[task['id']] = max(latest[task['id']], step(task))
                updates_total = sum(latest.values())
                elapsed = max(tick - last_tick, 1e-6)
                updates_delta = max(0, updates_total - last_updates)
                if len(active) in windows:
                    windows[len(active)]['seconds'] += elapsed
                    windows[len(active)]['updates'] += updates_delta
                if len(active) == 2:
                    if first_two_started is None:
                        first_two_started = tick
                    two_window_elapsed += elapsed
                active_io = [process_io(job['process'].pid) for job in active.values()]
                sums = {name: sum(item[name] for item in active_io) for name in
                        ('cpu_seconds', 'read_bytes', 'write_bytes', 'read_chars', 'write_chars')}
                writer.writerow({'at': now(), 'elapsed_seconds': round(tick - begin, 3),
                    'cgroup_bytes': mem['current'], 'anon_bytes': mem['anon'], 'file_bytes': mem['file'],
                    'inactive_file_bytes': mem['inactive_file'], 'active_file_bytes': mem['active_file'],
                    'cgroup_limit_bytes': mem['limit'], 'oom_kill': mem['oom_kill'],
                    'failcnt': mem['failcnt'], 'disk_free_bytes': free,
                    'ppu0_mib': ppu[0]['memory_mib'], 'ppu1_mib': ppu[1]['memory_mib'],
                    'ppu0_util': ppu[0]['util_percent'], 'ppu1_util': ppu[1]['util_percent'],
                    'active_jobs': len(active), 'completed_jobs': len(completed),
                    'updates_total': updates_total, 'aggregate_updates_per_second': round(updates_delta/elapsed, 5),
                    'cpu_seconds_active': round(sums['cpu_seconds'], 3),
                    'read_bytes_active': sums['read_bytes'], 'write_bytes_active': sums['write_bytes'],
                    'read_chars_active': sums['read_chars'], 'write_chars_active': sums['write_chars']})
                output.flush()

                current_gib = mem['current'] / GIB
                if current_gib >= 128:
                    safety_pause = True
                    stop_for_safety(active, events_path, 'cgroup reached 128 GiB safety stop')
                elif current_gib >= 125 and len(active) > 1:
                    safety_pause = True
                    victim = max(active.values(), key=lambda item: item['started_monotonic'])
                    stop_for_safety({victim['id']: victim}, events_path, 'cgroup reached 125 GiB concurrency-reduction point')
                elif current_gib < 120 and safety_pause:
                    safety_pause = False

                run_state = load(E16 / 'run_state.json')
                run_state.update({'status': 'RUNNING', 'stage': 'SYSTEM_C_MATCHED_OOF_TRAINING',
                    'updated_at': now(), 'tasks': {'planned': 15, 'expected_updates': 7200,
                    'completed': len(completed), 'failed': len(failed),
                    'active': [{'id': k, 'pid': v['process'].pid, 'ppu': v['card'],
                                'step': latest[k], 'budget': v['updates']} for k, v in active.items()],
                    'max_concurrent': max_active, 'max_per_ppu': max_per_card}})
                atomic_json(E16 / 'run_state.json', run_state)

                if not active and len(completed) + len(failed) == len(tasks):
                    break

                if not safety_pause:
                    # Start one real task on each available PPU. Hold a measured
                    # two-job window before admitting one more task per device.
                    queued = [task for task in tasks if task['id'] not in completed and task['id'] not in failed
                              and task['id'] not in active and task['wait_until'] <= tick]
                    counts = {i: sum(job['card'] == i for job in active.values()) for i in (0, 1)}
                    for card in (0, 1):
                        if counts[card] == 0 and queued and mem['current'] / GIB < 115:
                            if ppu[card]['memory_mib'] < 75 * 1024 and disk_free() >= 50 * GIB:
                                job = queued.pop(0)
                                launch(job, card)
                                active[job['id']] = job
                                counts[card] += 1
                                break

                    counts = {i: sum(job['card'] == i for job in active.values()) for i in (0, 1)}
                    ready_to_expand = (len(active) >= 2 and two_window_elapsed >= 12.
                                       and mem['current'] / GIB < 110)
                    if ready_to_expand:
                        queued = [task for task in tasks if task['id'] not in completed and task['id'] not in failed
                                  and task['id'] not in active and task['wait_until'] <= tick]
                        for card in (0, 1):
                            if counts[card] < 2 and queued and mem['current'] / GIB < 115:
                                if ppu[card]['memory_mib'] < 75 * 1024 and free >= 50 * GIB:
                                    job = queued.pop(0)
                                    launch(job, card)
                                    active[job['id']] = job
                                    counts[card] += 1
                                    break

                last_tick, last_updates = tick, updates_total
                time.sleep(2)

        aggregate = sum(latest.values())
        final_mem, final_cards = memory(), cards()
        status = 'COMPLETE' if len(completed) == 15 and aggregate == 7200 else 'PARTIAL'
        result = {'status': status, 'started': started, 'finished': now(),
            'elapsed_seconds': time.monotonic()-begin, 'planned_tasks': 15,
            'completed_tasks': sorted(completed), 'failed_tasks': sorted(failed),
            'completed_count': len(completed), 'task_count': 15, 'planned_updates': 7200,
            'completed_updates': aggregate, 'task_elapsed_seconds': {task['id']: round(task['elapsed_seconds'], 3) for task in tasks},
            'tasks': [{'id': task['id'], 'fold': task['fold'], 'seed': task['seed'],
                       'updates': latest[task['id']], 'ppu': task['card'],
                       'elapsed_seconds': round(task['elapsed_seconds'], 3),
                       'weight_sha256': load(task['output']/'training.json').get('weight_sha256')
                           if (task['output']/'training.json').exists() else None}
                      for task in tasks],
            'max_concurrent': max_active, 'max_jobs_per_ppu': max_per_card,
            'initial_cgroup': initial, 'final_cgroup': final_mem, 'peak_cgroup': peaks,
            'initial_ppu': initial_cards, 'final_ppu': final_cards, 'peak_ppu_memory_mib': ppu_peak,
            'oom_kill_delta': final_mem['oom_kill']-oom_start,
            'failcnt_delta': final_mem['failcnt']-fail_start,
            'minimum_disk_free_bytes': disk_min,
            'concurrency_windows': {f'{n}_jobs': {'seconds': round(item['seconds'], 3),
                'updates': item['updates'], 'updates_per_second': item['updates']/item['seconds'] if item['seconds'] else None,
                'status': 'MEASURED' if item['seconds'] else 'NOT_RUN'} for n,item in windows.items()},
            'six_job_probe': False, 'six_jobs': {'status': 'NOT_RUN', 'reason': 'four jobs remained within the frozen memory and PPU envelope'},
            'new_Test80_access': False, 'e16_protocol_sha256': sha(E16/'configs/protocol.json'),
            'monitor_csv': str(resource_path.resolve()), 'events_jsonl': str(events_path.resolve())}
        atomic_json(report_path, result)
        run_state = load(E16 / 'run_state.json')
        run_state.update({'status': status, 'stage': 'SYSTEM_C_MATCHED_OOF_TRAINING_FINISHED',
                          'updated_at': result['finished'], 'resource_audit_sha256': sha(report_path),
                          'tasks': {'planned': 15, 'expected_updates': 7200,
                                    'completed': len(completed), 'failed': len(failed),
                                    'max_concurrent': max_active, 'max_per_ppu': max_per_card}})
        atomic_json(E16/'run_state.json', run_state)
        append_summary('实验16 System C匹配五折训练资源收据（' + result['finished'] + ')',
            f"15个计划折内任务完成{len(completed)}个，完成更新{aggregate}/7200，最大并发{max_active}，每卡峰值任务数{max_per_card}。"
            f"cgroup采样峰值{peaks['current']/GIB:.2f} GiB、匿名页{peaks['anon']/GIB:.2f} GiB、文件页缓存{peaks['file']/GIB:.2f} GiB；"
            f"PPU采样峰值{ppu_peak} MiB，OOM增量{result['oom_kill_delta']}。详细任务墙钟、聚合吞吐及并发窗口见`{report_path.relative_to(ROOT)}`。")
        print(json.dumps({'status': status, 'completed': len(completed), 'failed': failed,
                          'updates': aggregate, 'peak_cgroup_gib': peaks['current']/GIB,
                          'peak_ppu_mib': ppu_peak}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
