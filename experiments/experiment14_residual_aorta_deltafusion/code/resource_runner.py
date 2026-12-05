"""Dispatch formal jobs through one lock with cgroup and PPU admission controls."""
from __future__ import annotations

import argparse
import csv
import fcntl
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

from settings import (CONFIGS, E13, GIB, GROUPS, RESULTS, ROOT, RUNS, SEEDS, append_summary,
                      atomic_json, deadline, now, read_json, require, run_dir, state, upstream)

resources = upstream(E13 / 'code/resources.py', 'e13_resources')
STOP = False


def stop(*_):
    global STOP
    STOP = True


def task(stage, group, seed, fold=None):
    id_ = f'{group}-{seed}' if fold is None else f'F{fold}-{group}-{seed}'
    fit_group = 'Teacher' if group == 'Targets' else group
    output = run_dir(group, seed, fold)
    marker = (ROOT / 'cache' / 'teacher_targets' / ('full' if fold is None else f'fold{fold}')
              / f'seed{seed}.json')
    if group != 'Targets':
        command = ['code/train.py', fit_group, '--seed', str(seed), '--ppu', str(SEEDS.index(seed))]
        completed = output / 'training.json'
    else:
        command = ['code/teacher.py', '--seed', str(seed)]
        completed = marker
    if fold is not None:
        command += ['--fold', str(fold)]
    dependency = marker if group in ('G4', 'G6') or group == 'Teacher' else None
    return {'id': id_, 'stage': stage, 'group': group, 'seed': seed, 'fold': fold, 'completed': completed,
            'dependency': dependency, 'output': output, 'card': SEEDS.index(seed), 'command': command,
            'failures': 0, 'after': 0.}


def plan(stage):
    if stage == 'full':
        # The target worker makes the two future KD groups eligible on its device.
        order = ('G1', 'G2', 'G3', 'Targets', 'G4', 'G5', 'G6')
        return [task(stage, group, seed) for group in order for seed in SEEDS]
    config = read_json(CONFIGS / 'candidate_freeze.json')
    result = []
    for group in config['candidates']:
        for fold in range(1, 6):
            for seed in SEEDS:
                if group in ('G4', 'G6'):
                    id_ = f'F{fold}-Teacher-{seed}'
                    if not any(j['id'] == id_ for j in result):
                        result.append(task(stage, 'Teacher', seed, fold))
                result.append(task(stage, group, seed, fold))
    return result


def complete(job):
    path = job['completed']
    return path.is_file() and read_json(path).get('status') == 'COMPLETE' and (
        job['group'] != 'Teacher' or job['dependency'].is_file())


def eligible(job):
    return (job['dependency'] is None or job['group'] == 'Teacher'
            or job['dependency'].is_file())


def launch(job):
    job['output'].mkdir(parents=True, exist_ok=True)
    card = job['card']
    cmd = list(job['command'])
    if job['group'] == 'Teacher' and job['completed'].exists():
        cmd = ['code/teacher.py', '--seed', str(job['seed']), '--fold', str(job['fold'])]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(card), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    with (job['output'] / 'train.log').open('ab') as log:
        p = subprocess.Popen([sys.executable, '-B', *cmd], cwd=ROOT, env=env, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
    return {**job, 'process': p, 'started': time.monotonic(), 'signal_time': None}


def last_step(job):
    path = job['output'] / 'progress.json'
    return read_json(path).get('step', 0) if path.is_file() else 0


def event(name, job, **fields):
    import json
    line = json.dumps({'at': now(), 'event': name, 'id': job['id'], 'ppu': job['card'], **fields})
    print(line, flush=True)
    with (RUNS / 'task_events.jsonl').open('a') as stream:
        stream.write(line + '\n')


def touch_caches(jobs, resources_state):
    if resources_state['current'] >= 115 * GIB:
        # Workers use fadvise on their just-read audited files. Requesting a safe
        # checkpoint at 120 GiB also closes their mappings.
        for j in jobs:
            if j['group'] == 'Targets' and j['signal_time'] is None:
                j['process'].terminate()
                j['signal_time'] = time.monotonic()
                event('pause_target_for_memory', j)


def run(stage):
    require(read_json(RESULTS / 'model_preflight.json')['status'] == 'PASS', 'model preflight must pass')
    tasks = plan(stage)
    initial = resources.memory()
    peak = dict.fromkeys(('current', 'anon', 'file'), 0)
    ppu_peaks = {0: 0, 1: 0}
    disk_min = resources.disk_free()
    launch_cut = deadline('no_large_launch')
    freeze_cut = deadline('freeze')
    active = {}
    failed = set()
    completed_modules = set()
    started = time.monotonic()
    expanded = False
    quiet_for = 0.
    check_count = 0
    last_sample = None
    last_usage = None
    scale_samples = {'two_jobs': [], 'four_jobs': []}
    file = RUNS / f'{stage}_resource_monitor.csv'
    with file.open('a', newline='', encoding='utf-8') as stream:
        fieldnames = ('at', 'elapsed_seconds', 'cgroup_bytes', 'anon_bytes', 'file_bytes', 'limit_bytes',
                      'oom', 'oom_kill', 'failcnt', 'under_oom', 'disk_free', 'ppu0_mib', 'ppu1_mib',
                      'ppu0_util', 'ppu1_util', 'active', 'updates_total', 'cpu_seconds_active',
                      'cpu_threads_active', 'read_bytes_active', 'write_bytes_active', 'rchar_active', 'wchar_active')
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if stream.tell() == 0:
            writer.writeheader()
        while True:
            clock = time.monotonic()
            for id_, job in list(active.items()):
                result = job['process'].poll()
                if result is None:
                    continue
                del active[id_]
                original = next(j for j in tasks if j['id'] == id_)
                if result == 0 and complete(job):
                    event('complete', job, seconds=clock-job['started'], step=last_step(job))
                elif result == 75 or job['signal_time'] is not None:
                    original['after'] = clock + (30. if job['signal_time'] else 0.)
                    event('resumable', job, code=result, step=last_step(job))
                else:
                    original['failures'] += 1
                    event('failure', job, code=result, log=str(job['output'] / 'train.log'))
                    if original['failures'] >= 1:
                        failed.add(id_)
            mem = resources.memory()
            ppu = resources.ppu()
            free = resources.disk_free()
            for key in peak:
                peak[key] = max(peak[key], mem[key])
            for card in ppu:
                ppu_peaks[card] = max(ppu_peaks[card], ppu[card]['used_mib'])
            disk_min = min(disk_min, free)
            total_steps = sum(last_step(j) for j in tasks)
            visible = list(active.values())
            counts = [sum(j['card'] == i for j in visible) for i in range(2)]
            io = [resources.cpu_io(j['process'].pid) for j in visible]
            sums = list(map(sum, zip(*io))) if io else [0]*5
            threads = 0
            for j in visible:
                try:
                    entry = (Path('/proc') / str(j['process'].pid) / 'status').read_text()
                    threads += int(next(line.split()[1] for line in entry.splitlines() if line.startswith('Threads:')))
                except (OSError, StopIteration):
                    pass
            writer.writerow(dict(at=now(), elapsed_seconds=clock-started, cgroup_bytes=mem['current'],
                                 anon_bytes=mem['anon'], file_bytes=mem['file'], limit_bytes=mem['limit'],
                                 oom=mem['oom'], oom_kill=mem['oom_kill'], failcnt=mem['failcnt'],
                                 under_oom=mem['under_oom'], disk_free=free, ppu0_mib=ppu[0]['used_mib'],
                                 ppu1_mib=ppu[1]['used_mib'], ppu0_util=ppu[0]['util_percent'],
                                 ppu1_util=ppu[1]['util_percent'], active=' '.join(sorted(active)),
                                 updates_total=total_steps, cpu_seconds_active=sums[0], cpu_threads_active=threads,
                                 read_bytes_active=sums[1], write_bytes_active=sums[2],
                                 rchar_active=sums[3], wchar_active=sums[4]))
            stream.flush()
            same_jobs = last_sample and last_sample[2] == tuple(sorted(active))
            if same_jobs and len(active) in (2,4) and total_steps > last_sample[1]:
                key = 'two_jobs' if len(active) == 2 else 'four_jobs'
                scale_samples[key].append((total_steps-last_sample[1], clock-last_sample[0]))
            last_sample = (clock, total_steps, tuple(sorted(active)))
            if stage == 'full':
                for label, names in [('G1–G3', GROUPS[:3]), ('G4–G6', GROUPS[3:])]:
                    if label not in completed_modules and all(complete(j) for j in tasks if j['group'] in names):
                        completed_modules.add(label)
                        append_summary(f'{label} 全量双 seed 训练完成',
                                       '两张 PPU 均完成各组固定第 600 步。独立重载复现 Val40 Logit。'
                                       '训练摘要、权重 SHA256 和逐病例预测保存在组内各 seed 目录。')
            touch_caches(visible, mem)
            danger_all = mem['current'] >= 128 * GIB or (mem['oom_kill'] or 0) > (initial['oom_kill'] or 0)
            danger_low = mem['current'] >= 120 * GIB or free < 52 * GIB
            hard_cut = STOP or time.time() >= freeze_cut - 100
            if danger_all or danger_low or hard_cut or any(p['used_mib'] >= 80 * 1024 for p in ppu.values()):
                shrink = [j for j in reversed(visible) if j['signal_time'] is None and
                          (danger_all or danger_low or hard_cut or ppu[j['card']]['used_mib'] >= 80*1024)]
                if shrink:
                    selected = shrink if (danger_all or hard_cut) else shrink[:2 if mem['current'] >= 125*GIB else 1]
                    for j in selected:
                        j['process'].terminate()
                        j['signal_time'] = clock
                        event('checkpoint_signal', j, memory=mem['current'], free=free)
                    quiet_for = clock + 35
                if danger_all:
                    for j in visible:
                        if j['signal_time'] is not None and clock - j['signal_time'] >= 5:
                            j['process'].kill()
                            event('emergency_kill', j, memory=mem['current'])
            if not active and (all(complete(j) for j in tasks) or hard_cut or time.time() >= launch_cut):
                break
            if not active and all(complete(j) or j['id'] in failed or
                                  (not eligible(j) and j['after'] <= clock) for j in tasks):
                break
            growing = last_usage is not None and mem['current'] - last_usage > 3 * GIB
            last_usage = mem['current']
            check_count += 1
            enough = clock >= quiet_for and not hard_cut and time.time() < launch_cut and not danger_all
            enough = enough and free >= 53*GIB and mem['current'] < 110 * GIB
            if not expanded and enough and check_count >= 5 and len(visible) >= 2:
                train_jobs = [j for j in visible if j['group'] not in ('Targets', 'Teacher')]
                if train_jobs and all(last_step(j) >= 20 for j in train_jobs) and not growing:
                    expanded = True
            if enough:
                maximum = 2 if expanded else 1
                for card in (0,1):
                    if ppu[card]['used_mib'] >= 75*1024:
                        continue
                    for job in tasks:
                        if counts[card] >= maximum:
                            break
                        if job['card'] != card or job['id'] in active or job['id'] in failed or complete(job):
                            continue
                        if not eligible(job) or job['after'] > clock:
                            continue
                        fresh = resources.memory()['current']
                        projected_start_buffer = (3 if job['group'] not in ('Teacher', 'Targets') else 7)*GIB
                        if fresh + projected_start_buffer >= 115*GIB or (
                                counts[card] and (fresh >= 107*GIB or growing)):
                            break
                        current = launch(job)
                        active[job['id']] = current
                        counts[card] += 1
                        event('launch', current, pid=current['process'].pid, cgroup=fresh)
            time.sleep(2.5)
    finished = [j['id'] for j in tasks if complete(j)]
    final = resources.memory()
    report = {'status': 'COMPLETE' if len(finished) == len(tasks) else 'PARTIAL', 'stage': stage,
              'elapsed_seconds': time.monotonic()-started, 'completed': finished, 'failed': sorted(failed),
              'pending': [j['id'] for j in tasks if not complete(j)], 'peak_bytes': peak,
              'peak_ppu_mib': ppu_peaks, 'disk_min_bytes': disk_min, 'initial_events': initial, 'final_events': final,
              'observed_step_throughput': {k: {'updates': sum(u for u,t in v), 'seconds': sum(t for u,t in v),
                                              'updates_per_second': sum(u for u,t in v)/sum(t for u,t in v) if v else None}
                                           for k,v in scale_samples.items()}}
    atomic_json(RESULTS / f'{stage}_resource_audit.json', report)
    print(report['status'], 'finished', len(finished), 'of', len(tasks), flush=True)
    return 0 if report['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('full', 'oof'))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (RUNS / 'admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state(f'{args.stage.upper()}_TRAINING_RUNNING', status='RUNNING')
        raise SystemExit(run(args.stage))
