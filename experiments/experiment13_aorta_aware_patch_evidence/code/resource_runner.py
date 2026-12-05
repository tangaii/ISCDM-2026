"""Guard and schedule experimental work across two physical PPUs."""
from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from resources import cpu_io, disk_free, memory, memory_level, ppu
from settings import (FREEZE, GIB, NO_LARGE_LAUNCH, ROOT, append_summary, atomic_json,
                      now, read_json, sha256)

RUNS = ROOT / 'runs'
RESULTS = ROOT / 'results'
SEEDS = (503, 1208)
CORE = ('G1', 'G2', 'G3', 'G4')
ALL = (*CORE, 'Teacher', 'G5', 'G6')
STOP = False


def stop(*_):
    global STOP
    STOP = True


def event(kind, **metadata):
    with (RUNS / 'task_events.jsonl').open('a', encoding='utf-8') as out:
        out.write(json.dumps({'timestamp': now(), 'event': kind, **metadata}, ensure_ascii=False) + '\n')


def env_for(card):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    if card is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(card)
    return env


@dataclass
class Task:
    name: str
    card: int | None
    priority: int
    process: subprocess.Popen
    directory: Path
    started: float
    stopping: float | None = None
    memory_peak: int = 0
    ppu_peak: int = 0
    cpu_io_last: tuple | None = None
    stopped_reason: str | None = None

    def progress(self):
        path = self.directory / 'progress.json'
        return read_json(path) if path.is_file() else {}

    def ask_stop(self, reason, urgent=False):
        if self.stopping is None:
            event('stop_requested', task=self.name, reason=reason, pid=self.process.pid)
            self.stopping = time.monotonic()
            self.stopped_reason = reason
        try:
            os.killpg(self.process.pid, signal.SIGKILL if urgent else signal.SIGTERM)
        except ProcessLookupError:
            pass


def start(name, cmd, card, directory, priority):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ('train.log' if name.startswith(('G', 'Teacher')) else f'{name}.log')).open('a') as log:
        child = subprocess.Popen([sys.executable, '-B', *map(str, cmd)], cwd=ROOT, env=env_for(card),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    event('started', task=name, physical_ppu=card, pid=child.pid, priority=priority, command=list(map(str, cmd)))
    return Task(name, card, priority, child, directory, time.monotonic())


def observe(tasks, io_state):
    m = memory()
    gpu = ppu()
    stamp = time.monotonic()
    free_bytes = disk_free()
    rows = []
    total_read = total_write = total_cpu = 0.
    for task in tasks.values():
        task.memory_peak = max(task.memory_peak, m['current'])
        task.ppu_peak = max(task.ppu_peak, gpu[task.card]['used_mib'] if task.card is not None else 0)
        prev = task.cpu_io_last
        info = cpu_io(task.process.pid)
        task.cpu_io_last = (stamp, info)
        if prev is not None and stamp > prev[0]:
            elapsed = stamp - prev[0]
            cpu, read, write, *_ = [max(0, current - old) / elapsed for current, old in zip(info, prev[1])]
            total_cpu += cpu * 100.
            total_read += read / 2**20
            total_write += write / 2**20
        rows.append(f'{task.name}:{task.progress().get("step", 0)}')
    cpu = Path('/proc/stat').read_text().splitlines()[0].split()[1:]
    total_jiffies, wait_jiffies = sum(map(int, cpu)), int(cpu[4])
    iowait = 0. if not io_state else 100. * max(0, wait_jiffies - io_state[1]) / max(1, total_jiffies - io_state[0])
    io_state[:] = [total_jiffies, wait_jiffies]
    sample = {'timestamp': now(), 'cgroup_version': m['version'], 'current_bytes': m['current'],
              'limit_bytes': m['limit'], 'anon_bytes': m['anon'], 'file_bytes': m['file'],
              'oom_count': m['oom'], 'oom_kill': m['oom_kill'], 'failcnt': m['failcnt'], 'under_oom': m['under_oom'],
              'memory_level': memory_level(m['current']), 'disk_available_bytes': free_bytes,
              'ppu0_used_mib': gpu[0]['used_mib'], 'ppu1_used_mib': gpu[1]['used_mib'],
              'ppu0_util_pct': gpu[0]['util_percent'], 'ppu1_util_pct': gpu[1]['util_percent'],
              'task_cpu_pct': round(total_cpu, 1), 'task_disk_read_mib_s': round(total_read, 3),
              'task_disk_write_mib_s': round(total_write, 3), 'system_iowait_pct': round(iowait, 2),
              'active': ' '.join(rows)}
    path = RUNS / 'resource_monitor.csv'
    with path.open('a', newline='') as out:
        writer = csv.DictWriter(out, list(sample))
        if out.tell() == 0:
            writer.writeheader()
        writer.writerow(sample)
    return m, gpu, sample


def protective_stop(tasks, m, gpu, sample):
    usage = m['current']
    for task in sorted(tasks.values(), key=lambda job: job.priority):
        reason = None
        urgent = usage >= 128 * GIB
        if STOP or time.time() >= FREEZE - 75 or urgent or m['under_oom']:
            reason = 'operator/deadline/emergency memory stop'
        elif usage >= 120 * GIB and task.priority < 90:
            reason = 'cgroup safety threshold stopped lower-priority work'
        elif usage >= 125 * GIB:
            reason = 'cgroup emergency safety stop before hard limit'
        elif sample['disk_available_bytes'] < 50 * GIB:
            reason = '50 GiB disk reserve'
        elif task.card is not None and gpu[task.card]['used_mib'] >= 80 * 1024:
            peers = [p for p in tasks.values() if p.card == task.card]
            if task.priority == min(p.priority for p in peers):
                reason = '80 GiB physical PPU safety threshold'
        if reason and task.stopping is None:
            task.ask_stop(reason, urgent=urgent)
        elif task.stopping is not None and (urgent or time.monotonic() - task.stopping >= 40.):
            task.ask_stop(task.stopped_reason, urgent=True)


def configuration_ready():
    path = RESULTS / 'audit.json'
    return path.is_file() and read_json(path)['status'] == 'PASS'


def run_ready(directory):
    path = directory / 'training.json'
    return path.is_file() and read_json(path)['status'] == 'COMPLETE'


def coverage(group):
    return {str(s): run_ready(RUNS / group / f'seed{s}') for s in SEEDS}


def complete(group):
    return all(coverage(group).values())


def allowed(m, gpu, card, active_count):
    if m['current'] >= (110 if active_count else 115) * GIB or disk_free() < 50 * GIB:
        return False
    used = gpu[card]['used_mib']
    return used < (25 if active_count else 70) * 1024 and time.time() < NO_LARGE_LAUNCH


def publish_phase(groups, reasons):
    state = read_json(ROOT / 'run_state.json')
    state.update(status='RUNNING', phase='formal training', updated_at=now(), groups={'G0': 'REFERENCE', **groups},
                 reasons=reasons)
    atomic_json(ROOT / 'run_state.json', state)


def record_core(groups):
    lines = ['| 组别 | seed503 | seed1208 |', '|---|---:|---:|']
    for group in CORE:
        records = []
        for seed in SEEDS:
            path = RUNS / group / f'seed{seed}/training.json'
            if path.is_file() and read_json(path)['status'] == 'COMPLETE':
                m = read_json(path)['val40']
                records.append(f'600 步，AUROC {m["auroc"]:.5f}，ACC {m["acc"]:.3f}')
            else:
                records.append(groups[group])
        lines.append(f'| {group} | {records[0]} | {records[1]} |')
    append_summary('实验13 AAER G1–G4 正式训练阶段', '\n'.join(lines) +
                   '\n\n正式比较只使用第 600 步。PPU 0 和 PPU 1 分别执行 seed503 和 seed1208。')


def training():
    tasks, attempts, reasons = {}, {}, {}
    history, io_state = deque(maxlen=14), []
    failed = set()
    core_logged = False
    expanded, benchmark = False, None
    monitor_errors = 0
    while True:
        try:
            m, gpu, sample = observe(tasks, io_state)
            monitor_errors = 0
        except (RuntimeError, OSError, ValueError) as err:
            monitor_errors += 1
            event('monitor_failure', detail=str(err), consecutive=monitor_errors)
            if monitor_errors >= 2:
                for task in tasks.values():
                    task.ask_stop('lost reliable resource sampling', urgent=monitor_errors >= 5)
                if not tasks:
                    return 1
            m, gpu, sample = None, {}, {}
        if m is not None:
            history.append(sample)
            protective_stop(tasks, m, gpu, sample)
        for (group, card), task in list(tasks.items()):
            rc = task.process.poll()
            if rc is None:
                continue
            del tasks[group, card]
            success = rc == 0 and run_ready(task.directory)
            event('finished', task=task.name, return_code=rc, success=success, stopped_reason=task.stopped_reason,
                  cgroup_peak_bytes=task.memory_peak, ppu_peak_mib=task.ppu_peak, wall_seconds=time.monotonic() - task.started)
            atomic_json(task.directory / 'resource_summary.json',
                        {'peak_cgroup_bytes': task.memory_peak, 'peak_physical_ppu_mib': task.ppu_peak,
                         'elapsed_seconds': time.monotonic() - task.started, 'finished_at': now(), 'last_return_code': rc})
            if not success and (rc != 75 or attempts[group, card] >= 3):
                failed.add((group, card))
                reasons[f'{group}/seed{SEEDS[card]}'] = f'exit {rc}; see train.log'
        done = {group for group in ALL if complete(group)}
        terminal = {group for group, _ in failed if not any(g == group for g, _ in tasks)}
        statuses = {group: ('COMPLETE' if group in done else 'RUNNING' if any(g == group for g, _ in tasks)
                    else 'PARTIAL' if group in terminal else 'NOT_RUN') for group in ALL}
        if not core_logged and set(CORE) <= done | terminal:
            record_core(statuses)
            core_logged = True
        teacher_path = RESULTS / 'teacher_audit.json'
        teacher_status = read_json(teacher_path)['status'] if teacher_path.is_file() else 'PENDING'
        if teacher_status == 'FAIL':
            for group in ('Teacher', 'G5', 'G6'):
                reasons[group] = 'Train158 real CTA data did not fully pass identity/registration audit'
        ready = [group for group in CORE if group not in done | terminal]
        if not ready and teacher_status == 'PASS':
            for group in ('Teacher', 'G5', 'G6'):
                if group in terminal:
                    break
                if group not in done:
                    ready = [group]
                    break
        if STOP or time.time() >= NO_LARGE_LAUNCH:
            ready = []
            if not tasks:
                break
        if m is not None and ready and not STOP:
            primary = ready[0]
            want = [primary]
            active_primary = [p for (g, _), p in tasks.items() if g == primary]
            if (not expanded and len(ready) >= 2 and len(active_primary) == 2 and len(history) >= 11
                    and all(t.progress().get('step', 0) >= 100 for t in active_primary)):
                window = list(history)[-11:]
                stable = (all(x['current_bytes'] < 110 * GIB and x['system_iowait_pct'] < 4
                              and x['task_disk_read_mib_s'] < 150 for x in window)
                          and window[-1]['file_bytes'] - window[0]['file_bytes'] < .25 * GIB)
                idle = all(max(x[f'ppu{i}_used_mib'] for x in window) < 25 * 1024
                           and sum(x[f'ppu{i}_util_pct'] for x in window) / len(window) < 70
                           for i in (0, 1))
                measured = [t.progress()['hundred_step_seconds'].get('100') for t in active_primary]
                if stable and idle and all(measured):
                    expanded = True
                    benchmark = {'cards': set(), 'parallel': ready[1], 'start': None,
                                 'single_ups': sum(100. / t for t in measured)}
                    event('expansion_trial', primary=primary, concurrent=ready[1], single_updates_s=benchmark['single_ups'])
            if benchmark is not None and not benchmark.get('closed'):
                want += [benchmark['parallel']]
                trial = [p for (g, _), p in tasks.items() if g in want]
                if len(trial) == 4 and all(t.progress().get('step', 0) >= 20 for t in trial):
                    steps = sum(t.progress()['step'] for t in trial)
                    if benchmark['start'] is None:
                        benchmark['start'] = (time.monotonic(), steps)
                    elif time.monotonic() - benchmark['start'][0] >= 35.:
                        delta = steps - benchmark['start'][1]
                        parallel_ups = delta / (time.monotonic() - benchmark['start'][0])
                        if parallel_ups < .97 * benchmark['single_ups']:
                            for (g, _), job in tasks.items():
                                if g == benchmark['parallel']:
                                    job.ask_stop('measured aggregate updates/s declined with four trainers')
                            event('expansion_reverted', aggregate_updates_s=parallel_ups)
                        else:
                            event('expansion_retained', aggregate_updates_s=parallel_ups)
                        benchmark['closed'] = True
            for group in want:
                for card, seed in enumerate(SEEDS):
                    key = (group, card)
                    out = RUNS / group / f'seed{seed}'
                    on_ppu = sum(p.card == card for p in tasks.values())
                    priority = 95 if group == primary else 60
                    if (key in tasks or key in failed or run_ready(out) or on_ppu >= 2
                            or (on_ppu and group == primary) or not allowed(memory(), gpu, card, on_ppu)):
                        continue
                    if attempts.get(key, 0) >= 3:
                        failed.add(key)
                        reasons[f'{group}/seed{seed}'] = 'three bounded recovery attempts used'
                        continue
                    if group == 'G6' and time.time() + 15 * 60 >= FREEZE:
                        reasons['G6'] = 'insufficient conservative time budget after G5'
                        continue
                    attempts[key] = attempts.get(key, 0) + 1
                    tasks[key] = start(f'{group}-seed{seed}', [ROOT / 'code/train.py', group, '--seed', seed, '--ppu', card],
                                       card, out, priority)
        publish_phase(statuses, reasons)
        if not tasks and (not ready or ('G6' in reasons and ready == ['G6'])):
            if not ready and teacher_status in ('PENDING', 'RUNNING') and not STOP and time.time() < NO_LARGE_LAUNCH:
                time.sleep(3)
                continue
            break
        time.sleep(3)
    statuses = {g: 'COMPLETE' if complete(g) else
                'PARTIAL' if any((RUNS / g / f'seed{s}/progress.json').is_file() for s in SEEDS) else 'NOT_RUN'
                for g in ALL}
    if not core_logged:
        record_core(statuses)
    append_summary('实验13 AAER Teacher、G5 和 G6 训练阶段',
                   f'真实 CTA 审计状态 {teacher_status}。Teacher {statuses["Teacher"]}，'
                   f'G5 {statuses["G5"]}，G6 {statuses["G6"]}。'
                   + ('执行记录见 E13 runs 与 results/teacher_audit.json。' if not reasons else
                      '未完成原因见 E13 run_state.json 和各运行日志。'))
    if not expanded:
        event('concurrency_kept_at_one_per_ppu', reason='no sampled admission window met all safe expansion conditions')
    atomic_json(RESULTS / 'training_summary.json', {'status': 'COMPLETE' if all(statuses[g] == 'COMPLETE' for g in CORE) else 'PARTIAL',
             'finished': now(), 'groups': {g: {'status': statuses[g], 'seeds': coverage(g)} for g in ALL}, 'reasons': reasons})
    publish_phase(statuses, reasons)
    return 0


def guarded(name, command, card=None, priority=80):
    tasks, io_state = {}, []
    m, gpu, sample = observe(tasks, io_state)
    if (m['current'] >= 115 * GIB or sample['disk_available_bytes'] < 50 * GIB
            or (card is not None and gpu[card]['used_mib'] >= 75 * 1024)):
        event('launch_blocked', task=name, reason='resource admission threshold')
        return 75
    job = start(name, command, card, RUNS / 'operations', priority)
    tasks[name] = job
    missing = 0
    while job.process.poll() is None:
        try:
            m, gpu, sample = observe(tasks, io_state)
            protective_stop(tasks, m, gpu, sample)
            missing = 0
        except (RuntimeError, OSError, ValueError) as err:
            missing += 1
            event('monitor_failure', task=name, detail=str(err), consecutive=missing)
            if missing >= 2:
                job.ask_stop('lost reliable resource sampling', urgent=missing >= 5)
        time.sleep(3)
    code = job.process.returncode
    event('finished', task=name, return_code=code, cgroup_peak_bytes=job.memory_peak, ppu_peak_mib=job.ppu_peak,
          wall_seconds=time.monotonic() - job.started, stopped_reason=job.stopped_reason)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('training', 'guard'))
    parser.add_argument('--name')
    parser.add_argument('--ppu', type=int, choices=(0, 1))
    args, command = parser.parse_known_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.mode == 'guard':
        if command and command[0] == '--':
            command = command[1:]
        if not args.name or not command:
            parser.error('guard requires --name and a Python entrypoint')
        return guarded(args.name, command, args.ppu)
    if not configuration_ready():
        raise RuntimeError('formal training requires passing Train158 and Val40 audit')
    with (RUNS / 'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return training()


if __name__ == '__main__':
    raise SystemExit(main())
