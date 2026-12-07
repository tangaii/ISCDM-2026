"""Single-lock, resource-measured admission for all E18 formal tasks."""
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

from e18_settings import (E14, E15, GIB, GROUPS, RESULTS, ROOT, RUNS, SEEDS, atomic_json,
                          now, read_json, require, run_dir, sha256, verify_protocol)

STOP = False
CGROUP = Path('/sys/fs/cgroup/memory')
LOCK = RUNS / '.global_admission.lock'
STATE = ROOT / 'run_state.json'


def stop(*_):
    global STOP
    STOP = True


def memory():
    current = int((CGROUP / 'memory.usage_in_bytes').read_text())
    limit = int((CGROUP / 'memory.limit_in_bytes').read_text())
    peak = int((CGROUP / 'memory.max_usage_in_bytes').read_text())
    stat = {key: int(value) for key, value in
            (line.split()[:2] for line in (CGROUP / 'memory.stat').read_text().splitlines())}
    events = (CGROUP / 'memory.oom_control').read_text()
    event_values = {key: int(value) for key, value in
                    (line.split()[:2] for line in events.splitlines() if len(line.split()) >= 2)}
    return {'current': current, 'limit': limit, 'peak': peak,
            'anon': stat.get('rss', stat.get('anon', 0)),
            'file': stat.get('cache', stat.get('file', 0)),
            'failcnt': int((CGROUP / 'memory.failcnt').read_text()),
            'oom_kill': event_values.get('oom_kill', 0),
            'under_oom': event_values.get('under_oom', 0)}


def ppu_state():
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return {}
    values = {}
    for line in result.stdout.splitlines():
        columns = [item.strip() for item in line.split(',')]
        if len(columns) != 4:
            continue
        index, used, total, utilization = map(int, columns)
        values[index] = {'used_mib': used, 'total_mib': total, 'utilization': utilization}
    return values


def disk_free():
    return os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize


def release_audited_page_cache():
    """Advise the kernel to drop only inactive inputs and completed model artifacts."""
    sys.path.insert(0, str(E15 / 'code'))
    from data import samples
    paths = set()
    for split in ('train', 'val'):
        for sample in samples(split):
            paths.add(sample['ncct']['path'])
            paths.add(sample['v5']['path'])
    for experiment in (E14, E15):
        for record_path in experiment.glob('runs/**/training.json'):
            try:
                record = read_json(record_path)
                if record.get('status') == 'COMPLETE':
                    weight = record_path.with_name('best.pt')
                    if weight.is_file():
                        paths.add(str(weight))
            except (OSError, ValueError, KeyError):
                continue
    released_paths = 0
    advised_bytes = 0
    if not hasattr(os, 'posix_fadvise'):
        return {'status': 'UNAVAILABLE', 'paths': 0, 'advised_bytes': 0}
    for value in sorted(paths):
        path = Path(value)
        with path.open('rb') as stream:
            advised_bytes += path.stat().st_size
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        released_paths += 1
    return {'status': 'PASS', 'paths': released_paths, 'advised_bytes': advised_bytes,
            'scope': 'audited active development input cache files only'}


def task_plan(groups):
    tasks = []
    for group in groups:
        for seed in SEEDS:
            tasks.append({'id': f'{group}-full-{seed}', 'group': group, 'seed': seed,
                          'fold': None, 'card': 0 if seed == 503 else 1})
    for fold in range(1, 6):
        for group in groups:
            for seed in SEEDS:
                tasks.append({'id': f'{group}-fold{fold}-{seed}', 'group': group, 'seed': seed,
                              'fold': fold, 'card': 0 if seed == 503 else 1})
    return tasks


def task_output(task):
    return run_dir(task['group'], task['seed'], task['fold'])


def complete(task):
    output = task_output(task)
    record_path = output / 'training.json'
    weight = output / 'best.pt'
    try:
        record = read_json(record_path)
        expected_steps = 600 if task['fold'] is None else 480
        return (record.get('status') == 'COMPLETE' and record.get('step') == expected_steps
                and record.get('weight_sha256') == sha256(weight)
                and read_json(output / 'checkpoint_verification.json').get('status') == 'PASS')
    except (OSError, ValueError, KeyError):
        return False


def step(task):
    path = task_output(task) / 'progress.json'
    try:
        return int(read_json(path).get('step', 0))
    except (OSError, ValueError):
        return 0


def event(name, task, **extra):
    record = {'at': now(), 'event': name, 'task': task['id'], 'ppu': task['card'], **extra}
    with (RUNS / 'task_events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
    print(json.dumps(record, ensure_ascii=False), flush=True)


def launch(task):
    output = task_output(task)
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({
        'CUDA_VISIBLE_DEVICES': str(task['card']), 'OMP_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'NUMEXPR_NUM_THREADS': '2',
        'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
    })
    fold_args = [] if task['fold'] is None else ['--fold', str(task['fold'])]
    command = [sys.executable, '-B', str(ROOT / 'code/train.py'), task['group'],
               '--seed', str(task['seed']), '--ppu', str(task['card']), *fold_args]
    log_path = output / 'train.log'
    with log_path.open('ab') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    return {**task, 'process': process, 'started': time.monotonic(), 'signal_at': None,
            'dynamic_extra': False}


def save_state(status, active, completed_count, total, **fields):
    old = read_json(STATE) if STATE.exists() else {}
    old.update({'status': status, 'last_update_bjt': now(),
                'active_tasks': sorted(active), 'completed_tasks': completed_count,
                'total_tasks': total, **fields})
    atomic_json(STATE, old)


def run(groups, stage_name):
    protocol = verify_protocol()
    require(read_json(RESULTS / 'audit.json')['status'] == 'PASS', 'E18 development-data audit must pass')
    require(read_json(RESULTS / 'model_preflight.json')['status'] == 'PASS', 'E18 model preflight must pass')
    tasks = task_plan(groups)
    total_expected = len(tasks)
    done = {task['id']: complete(task) for task in tasks}
    initial = memory()
    initial_events = {'oom_kill': initial['oom_kill'], 'failcnt': initial['failcnt']}
    initial_release = release_audited_page_cache()
    after_release = memory()
    peak = {key: max(initial[key], after_release[key]) for key in ('current', 'anon', 'file')}
    ppu_peaks = {index: value['used_mib'] for index, value in ppu_state().items()}
    minimum_disk = disk_free()
    active = {}
    failed = set()
    event_samples = []
    rates = {2: [], 4: [], 6: []}
    last_sample = None
    scale_start = time.monotonic()
    four_stable = 0
    two_stable = 0
    six_started = None
    six_tested = False
    six_probe_started = False
    max_parallel = 2
    max_concurrency_observed = 0
    hard_stop = False
    launches_allowed = True
    started = time.monotonic()
    started_at_bjt = now()
    quiet_until = 0.0
    monitor_path = RUNS / f'{stage_name}_resource_monitor.csv'
    with monitor_path.open('w', newline='', encoding='utf-8') as monitor:
        fields = ('at', 'elapsed_seconds', 'cgroup_bytes', 'anon_bytes', 'file_bytes', 'cgroup_limit_bytes',
                  'oom_kill', 'failcnt', 'under_oom', 'disk_free_bytes', 'ppu0_mib', 'ppu1_mib',
                  'ppu0_util', 'ppu1_util', 'active_tasks', 'completed_tasks', 'updates_total')
        writer = csv.DictWriter(monitor, fieldnames=fields)
        writer.writeheader()
        while True:
            tick = time.monotonic()
            for task_id, job in list(active.items()):
                return_code = job['process'].poll()
                if return_code is None:
                    continue
                del active[task_id]
                original = next(task for task in tasks if task['id'] == task_id)
                if return_code == 0 and complete(original):
                    done[task_id] = True
                    event('complete', job, step=step(original), seconds=tick - job['started'])
                elif return_code == 75 or job['signal_at'] is not None:
                    original['retry_after'] = tick + 15
                    event('checkpoint_saved', job, return_code=return_code, step=step(original))
                else:
                    original.setdefault('failures', 0)
                    original['failures'] += 1
                    event('failure', job, return_code=return_code, attempt=original['failures'],
                          log=str(task_output(original) / 'train.log'))
                    if original['failures'] >= 2:
                        failed.add(task_id)
                    else:
                        original['retry_after'] = tick + 10

            current = memory()
            cards = ppu_state()
            disk = disk_free()
            peak = {key: max(peak[key], current[key]) for key in peak}
            ppu_peaks = {index: max(ppu_peaks.get(index, 0), value['used_mib'])
                         for index, value in cards.items()}
            minimum_disk = min(minimum_disk, disk)
            total_step = sum(step(task) for task in tasks)
            counts = {index: sum(job['card'] == index for job in active.values()) for index in (0, 1)}
            writer.writerow({
                'at': now(), 'elapsed_seconds': tick - started, 'cgroup_bytes': current['current'],
                'anon_bytes': current['anon'], 'file_bytes': current['file'], 'cgroup_limit_bytes': current['limit'],
                'oom_kill': current['oom_kill'], 'failcnt': current['failcnt'],
                'under_oom': current['under_oom'], 'disk_free_bytes': disk,
                'ppu0_mib': cards.get(0, {}).get('used_mib'), 'ppu1_mib': cards.get(1, {}).get('used_mib'),
                'ppu0_util': cards.get(0, {}).get('utilization'), 'ppu1_util': cards.get(1, {}).get('utilization'),
                'active_tasks': ' '.join(sorted(active)),
                'completed_tasks': sum(complete(task) for task in tasks), 'updates_total': total_step,
            })
            monitor.flush()
            if last_sample is not None:
                old_tick, old_steps, old_count = last_sample
                count = len(active)
                if count == old_count and count in rates:
                    rates[count].append((max(total_step - old_steps, 0), tick - old_tick))
                    rates[count] = rates[count][-90:]
            last_sample = (tick, total_step, len(active))
            event_samples.append({'elapsed': tick - started, 'tasks': len(active),
                                  'updates': total_step, 'memory': current['current']})
            max_concurrency_observed = max(max_concurrency_observed, len(active))
            event_samples = event_samples[-120:]

            growth = (current['current'] - event_samples[-2]['memory']) if len(event_samples) > 1 else 0
            emergency = (current['current'] >= 128 * GIB or current['oom_kill'] > initial_events['oom_kill']
                         or current['failcnt'] > initial_events['failcnt']
                         or current['under_oom'] > 0 or any(value['used_mib'] >= 81920 for value in cards.values()))
            reduce = (current['current'] >= 120 * GIB or disk < 50 * GIB
                      or any(value['used_mib'] >= 81920 for value in cards.values()))
            if emergency or reduce:
                candidates = [job for job in reversed(list(active.values())) if job['signal_at'] is None]
                selected = candidates if emergency else candidates[:max(1, len(candidates) // 2)]
                for job in selected:
                    job['process'].terminate()
                    job['signal_at'] = tick
                    event('resource_shrink', job, cgroup_bytes=current['current'], emergency=emergency)
                quiet_until = tick + 30
                if emergency:
                    hard_stop = True

            if current['current'] >= 130 * GIB or disk < 48 * GIB:
                hard_stop = True
                for job in active.values():
                    if job['signal_at'] is None:
                        job['process'].terminate()
                        job['signal_at'] = tick
                        event('hard_budget_stop', job, cgroup_bytes=current['current'], disk_free=disk)
            if hard_stop:
                for job in active.values():
                    if job['signal_at'] is not None and tick - job['signal_at'] > 25:
                        job['process'].kill()

            if tick >= quiet_until and not hard_stop and not STOP:
                if len(active) == 2:
                    if current['current'] < 110 * GIB and growth <= 2 * GIB:
                        two_stable += 1
                    else:
                        two_stable = 0
                    both_started = all(step(job) >= 20 for job in active.values())
                    if (max_parallel == 2 and two_stable >= 8 and both_started
                            and all(cards.get(index, {}).get('used_mib', 0) < 70 * 1024 for index in (0, 1))):
                        max_parallel = 4
                        event('expand_to_four', {'id': 'resource_admission', 'card': -1},
                              cgroup_bytes=current['current'], memory_growth_bytes=growth)
                if len(active) >= 4:
                    if current['current'] < 105 * GIB and not growth > 2 * GIB:
                        four_stable += 1
                    else:
                        four_stable = 0
                if len(active) == 4 and four_stable >= 20 and not six_tested:
                    two_rate = rate(rates[2])
                    four_rate = rate(rates[4])
                    if (current['current'] + 6 * GIB < 105 * GIB
                            and two_rate is not None and four_rate is not None
                            and four_rate >= two_rate * 1.05
                            and all(cards.get(index, {}).get('used_mib', 0) < 70 * 1024 for index in (0, 1))):
                        max_parallel = 6
                    else:
                        six_tested = True
                if len(active) == 6 and six_started is None:
                    six_started = tick
                    six_tested = True
                    six_probe_started = True
                if six_started is not None and tick - six_started >= 120:
                    four_rate = rate(rates[4])
                    six_rate = rate(rates[6])
                    if (four_rate is None or six_rate is None or six_rate < four_rate * 1.05
                            or current['current'] >= 110 * GIB or growth > 2 * GIB
                            or any(value['used_mib'] >= 76800 for value in cards.values())):
                        extras = [job for job in reversed(list(active.values()))
                                  if job.get('dynamic_extra') and job['signal_at'] is None]
                        for job in extras[:2]:
                            job['process'].terminate()
                            job['signal_at'] = tick
                            event('six_task_probe_shrink', job, four_updates_per_second=four_rate,
                                  six_updates_per_second=six_rate)
                        max_parallel = 4
                        six_started = None
                        quiet_until = tick + 30
                    else:
                        max_parallel = 6

            if STOP:
                launches_allowed = False
            deadline = time.mktime(time.strptime('2026-12-07 08:00:00', '%Y-%m-%d %H:%M:%S')) - 8 * 3600
            # Convert Beijing wall time explicitly rather than relying on the host timezone.
            from datetime import datetime
            from zoneinfo import ZoneInfo
            launch_cut = datetime(2026, 12, 7, 8, 0, tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()
            if time.time() >= launch_cut:
                launches_allowed = False
            if hard_stop and not active:
                break
            if not active and (all(done.values()) or not launches_allowed or len(failed) == len(tasks)):
                break

            if launches_allowed and not hard_stop and tick >= quiet_until:
                max_per_card = 3 if max_parallel >= 6 else 2 if max_parallel >= 4 else 1
                for card in (0, 1):
                    if counts[card] >= max_per_card or cards.get(card, {}).get('used_mib', 0) >= 76800:
                        continue
                    for task in tasks:
                        if task['card'] != card or task['id'] in active or task['id'] in failed:
                            continue
                        if task.get('retry_after', 0) > tick or done[task['id']]:
                            continue
                        fresh = memory()['current']
                        projected = 3 * GIB
                        if fresh + projected >= 115 * GIB or disk_free() < 52 * GIB:
                            break
                        if current['current'] >= 110 * GIB and counts[card] > 0:
                            break
                        job = launch(task)
                        if max_per_card == 3 and counts[card] >= 2:
                            job['dynamic_extra'] = True
                        active[task['id']] = job
                        counts[card] += 1
                        event('launch', job, cgroup_bytes=fresh, max_parallel=max_parallel)
                        break

            completed_count = sum(done.values())
            save_state(f'{stage_name.upper()}_RUNNING', active, completed_count, total_expected,
                       cgroup_memory_bytes=current['current'], max_parallel=max_parallel,
                       active_updates_per_second=rate(rates[len(active)]) if len(active) in rates else None)
            time.sleep(2.5)

    completed_tasks = [task['id'] for task in tasks if done[task['id']]]
    pending = [task['id'] for task in tasks if not done[task['id']]]
    final = memory()
    report = {
        'status': 'COMPLETE' if len(completed_tasks) == total_expected else 'PARTIAL',
        'stage': stage_name, 'started_at_bjt': started_at_bjt, 'finished_at_bjt': now(),
        'elapsed_seconds': time.monotonic() - started,
        'completed': completed_tasks, 'completed_count': len(completed_tasks), 'task_count': total_expected,
        'failed': sorted(failed), 'pending': pending,
        'planned_updates': sum(600 if task['fold'] is None else 480 for task in tasks),
        'actual_updates': sum(step(task) for task in tasks), 'max_concurrency': max_concurrency_observed,
        'max_tasks_per_ppu': (max_concurrency_observed + 1) // 2,
        'peak_cgroup_bytes_observed': peak, 'peak_ppu_memory_mib': ppu_peaks,
        'minimum_disk_free_bytes': minimum_disk, 'initial_cgroup': initial,
        'after_input_cache_advice': after_release, 'page_cache_advice': initial_release,
        'final_cgroup': final, 'oom_kill_delta': final['oom_kill'] - initial_events['oom_kill'],
        'failcnt_delta': final['failcnt'] - initial_events['failcnt'],
        'observed_throughput_updates_per_second': {
            str(count): rate(samples) for count, samples in rates.items()},
        'six_task_tested': six_probe_started, 'six_task_eligibility_evaluated': six_tested,
        'cgroup_limit_verified': initial['limit'] >= 160 * GIB,
        'new_Test80_access': False, 'old_Test200_new_access': False,
    }
    atomic_json(RESULTS / f'{stage_name}_resource_audit.json', report)
    save_state(f'{stage_name.upper()}_{report["status"]}', {}, len(completed_tasks), total_expected,
               resource_audit_sha256=sha256(RESULTS / f'{stage_name}_resource_audit.json'))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report['status'] == 'COMPLETE' else 1


def rate(samples):
    total_updates = sum(updates for updates, _ in samples)
    total_seconds = sum(seconds for _, seconds in samples)
    return total_updates / total_seconds if total_seconds > 0 else None


def main():
    parser = __import__('argparse').ArgumentParser()
    parser.add_argument('stage', choices=('core', 'extensions', 'all'))
    args = parser.parse_args()
    groups = {
        'core': ('G2', 'G3', 'G4', 'G8', 'G9'),
        'extensions': ('G5', 'G6', 'G7'),
        'all': ('G2', 'G3', 'G4', 'G8', 'G9', 'G5', 'G6', 'G7'),
    }[args.stage]
    RUNS.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        return run(groups, args.stage)


if __name__ == '__main__':
    raise SystemExit(main())

