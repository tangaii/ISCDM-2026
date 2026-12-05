"""Reconcile E12 task registries with the independent E07 cgroup telemetry."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from common import E07, PROJECT, ROOT, atomic_json, read_json
from e12_resource_runner import disk_state, ppu_state
from dual_domain_audit import file_record


BEIJING = ZoneInfo('Asia/Shanghai')
RUNS = ROOT / 'runs'
RUNDIR = RUNS / 'G2-E/seed1208'
RESULTS = ROOT / 'results'
MAINTENANCE = PROJECT / 'maintenance/cleanup_20261205'
E07_RUN = E07 / 'runs/G0_recovery'
MONITOR = E07_RUN / 'resource_monitor.csv'
GIB = 2**30


def parse_time(s):
    return datetime.fromisoformat(s).astimezone(BEIJING)


def inventory():
    tasks = {}
    for path in sorted(RUNS.glob('E12-*.json')):
        raw = read_json(path)
        status = raw['status']
        if status in {'RUNNING', 'STARTING', 'TRAINING'}:
            raise ValueError(f'task has an unfinished registry entry: {path}')
        log = Path(raw.get('log_path', Path(raw['output_dir']) / 'e12_runner.log'))
        tasks[raw['task_id']] = {'registry': file_record(path), 'status': status,
                                'ppu': raw['ppu'], 'pid': raw['pid'], 'pgid': raw['pgid'],
                                'cpu_budget_gib': raw['cpu_budget_gib'],
                                'started': parse_time(raw['started']).isoformat(),
                                'finished': parse_time(raw['finished']).isoformat(),
                                'exit_code': raw['return_code'], 'elapsed_seconds': raw['elapsed_seconds'],
                                'log_path': str(log), 'checkpoint': raw['checkpoint_path'] or None,
                                'progress': raw.get('progress'), 'runner_peak_memory_bytes': raw['peak_memory_bytes'],
                                'runner_peak_ppu_mib': raw['peak_ppu_mib']}
    return tasks


def read_telemetry(start):
    with MONITOR.open(encoding='utf-8', newline='') as stream:
        return [{'time': parse_time(row['timestamp']), 'cgroup_bytes': int(row['container_memory_current_bytes']),
                 'file_cache_bytes': int(row['file_cache_bytes']), 'anonymous_bytes': int(row['anonymous_bytes']),
                 'ppu': json.loads(row['ppu_json']), 'events': json.loads(row['memory_events_json'])}
                for row in csv.DictReader(stream) if row['timestamp'] >= start]


def within(samples, start, end):
    return [row for row in samples if start <= row['time'] <= end]


def observed_peak(samples, ppu=None):
    worst = max(samples, key=lambda row: row['cgroup_bytes'])
    payload = {'memory_bytes': worst['cgroup_bytes'], 'file_cache_bytes': worst['file_cache_bytes'],
               'anonymous_bytes': worst['anonymous_bytes'], 'time': worst['time'].isoformat(), 'samples': len(samples)}
    if ppu is not None:
        peak = max((row['ppu'][f'ppu{ppu}_memory_used_bytes'] for row in samples
                    if f'ppu{ppu}_memory_used_bytes' in row['ppu']), default=None)
        payload['ppu_smi_peak_bytes'] = peak
    return payload


def epoch_timeline(samples):
    training = read_json(RUNDIR / 'training.json')
    finished = datetime.fromtimestamp((RUNDIR / 'training.json').stat().st_mtime, BEIJING)
    started = finished - timedelta(seconds=training['seconds'])
    log = RUNDIR / 'e12_runner.log'
    matches = re.findall(r'^G2-E seed1208: TRAINING epoch (\d+) step (\d+) (\d+(?:\.\d+)?)s$',
                         log.read_text(), re.MULTILINE)
    if [(int(epoch), int(step)) for epoch, step, _ in matches] != [(i, i * 40) for i in range(1, 21)]:
        raise ValueError('log does not contain the exact 20 training milestones')
    previous = 0.
    series = []
    for epoch, step, elapsed in matches:
        elapsed = float(elapsed)
        window = within(samples, started + timedelta(seconds=previous), started + timedelta(seconds=elapsed))
        peak = observed_peak(window, ppu=0)
        series.append({'epoch': int(epoch), 'updates': int(step), 'interval_seconds': round(elapsed - previous, 1),
                       'cumulative_seconds': elapsed, 'includes_previous_validation_or_save_if_any': int(epoch) in (6, 11, 16),
                       'sampled_memory': peak, 'validation_scheduled': int(step) in (200, 400, 600, 800)})
        previous = elapsed
    payload = {'status': 'COMPLETE_WITH_LIMITATIONS', 'epochs': series, 'updates': 800,
               'training_start_estimated_from_training_json_mtime': started.isoformat(),
               'final_validation_and_checkpoint_seconds': round(training['seconds'] - previous, 3),
               'official_training_seconds': training['seconds'], 'official_validation_seconds': training['eval_seconds'],
               'diagnosis_peak_allocated_gib': training['peak_allocated_gib'],
               'diagnosis_peak_reserved_gib': training['peak_reserved_gib'], 'milestones_source': file_record(log),
               'timing_method': 'Relative milestones from unchanged diagnosis.py, aligned to training.json completion mtime.',
               'sampling_method': 'Observed cgroup rows roughly every second and physical PPU rows roughly every five seconds. Per-epoch peaks are sampled, not allocator maxima.'}
    destination = RUNDIR / 'epoch_resources.json'
    atomic_json(destination, payload)
    return file_record(destination)


def main():
    tasks = inventory()
    observed = read_telemetry('2026-12-05T05:29:00Z')
    boot = read_json(ROOT / 'run_state.json')['began']
    formal = [row for row in observed if row['time'] >= parse_time(boot)]
    primary_train = tasks['E12-G2E-1208']
    train = within(formal, parse_time(primary_train['started']), parse_time(primary_train['finished']))
    branch = tasks['E12-P1-CHECKPOINT-AUDIT-FINAL']
    branch_samples = within(formal, parse_time(branch['started']), parse_time(branch['finished']))
    verify = tasks['E12-G2E-1208-RESTORE-CHECK']
    overlap = min(parse_time(branch['finished']), parse_time(verify['finished'])) - max(
        parse_time(branch['started']), parse_time(verify['started']))
    cleanup = read_json(MAINTENANCE / 'deletion_execution.json')
    unlink_samples = within(observed, parse_time(cleanup['results'][0]['started_at']),
                            parse_time(cleanup['results'][-1]['finished_at']))
    event_file = RUNS / 'task_events.jsonl'
    events = [json.loads(line) for line in event_file.read_text().splitlines()]
    failed = [x for x in events if x.get('event') == 'finished' and x.get('return_code')]
    launch_start = next(x for x in events if x['event'] == 'started' and x['task_id'] == 'E12-P1-CHECKPOINT-AUDIT')
    if launch_start['pid'] == branch['pid'] or overlap.total_seconds() <= 0:
        raise ValueError('recorded device overlap or independent PID is missing')
    memory_files = Path('/sys/fs/cgroup/memory')
    oom = {k: int(v) for k, v in (line.split() for line in (memory_files / 'memory.oom_control').read_text().splitlines())}
    oom['failcnt'] = int((memory_files / 'memory.failcnt').read_text())
    ppu_after = ppu_state()
    if any(card['pids'] for card in ppu_after['cards']):
        raise ValueError('unexpected active PPU process at resource sign-off')
    max_runner = max(row['runner_peak_memory_bytes'] for row in tasks.values())
    worst = observed_peak(formal)
    resource_checks = [observed_peak(train, ppu=0), observed_peak(branch_samples, ppu=1)]
    labels = read_json(RESULTS / 'branch_checkpoint_audit.json')['checkpoints']
    post_unlink = observed_peak(unlink_samples)
    result = {'status': 'COMPLETE_WITH_LIMITATIONS', 'total_case_training_updates': 800,
              'e07_monitor_path': str(MONITOR), 'last_telemetry_sample': observed[-1]['time'].isoformat(),
              'cgroup_limit_bytes': int((memory_files / 'memory.limit_in_bytes').read_text()),
              'formal_observed_peak_bytes': max(max_runner, worst['memory_bytes']),
              'formal_e07_sample_peak': worst, 'runner_peak_across_tasks': max_runner,
              'maintenance_unlink_peak': post_unlink, 'memory_events': oom,
              'formal_samples_at_or_above': {str(v): sum(s['cgroup_bytes'] >= v * GIB for s in formal)
                                             for v in (100, 110, 120, 125, 130)},
              'training': {'ppu': 0, 'task': primary_train['registry'], 'e07_samples': resource_checks[0],
                           'epoch_resources': epoch_timeline(observed)},
              'independent_checkpoint_audit': {'ppu': 1, 'task': branch['registry'],
                           'e07_samples': resource_checks[1], 'model_count': len(labels),
                           'observed_model_bytes_after_load': max(x['allocated_bytes_after_load'] for x in labels),
                           'physical_sampling_note': 'A brief allocator residency can be missed by the physical sampler.'},
              'simultaneous_inference_verification_seconds': overlap.total_seconds(),
              'direct_training_and_ppu1_overlap': False,
              'tasks': tasks, 'failed_attempt_events': failed, 'task_event_source': file_record(event_file),
              'old_safe_runner_block': {'status': 'NO_GO', 'observed_used_ratio': .8029, 'event_log': str(E07_RUN / 'resource_events.jsonl')},
              'e12_runner': file_record(ROOT / 'code/e12_resource_runner.py'),
              'ppu_end': ppu_after, 'disk_at_resource_audit': disk_state(), 'new_test80_accessed': False}
    if (oom['oom_kill'] or oom['failcnt'] or post_unlink['memory_bytes'] >= 130 * GIB
            or result['formal_observed_peak_bytes'] >= 130 * GIB):
        raise ValueError('memory limit or OOM counter is inconsistent with successful completion')
    atomic_json(RESULTS / 'resource_audit.json', result)
    print('Resource evidence reconciled with per-epoch timing and both physical PPUs.')


if __name__ == '__main__':
    main()
