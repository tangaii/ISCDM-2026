#!/usr/bin/env python3
"""Run one E12 task with explicit cgroup, PPU and deadline accounting."""
from __future__ import annotations
import argparse, csv, fcntl, json, os, re, signal, subprocess, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
EVENTS = RUNS / 'task_events.jsonl'
MONITOR = RUNS / 'resource_monitor.csv'
DEADLINE = datetime.fromisoformat('2026-12-05T21:00:00+08:00').timestamp()
WARN = 110 * 2**30
BLOCK = 120 * 2**30
STOP_LOW = 125 * 2**30
HARD = 130 * 2**30
MIN_DISK_BYTES = 50 * 2**30
SHANGHAI = ZoneInfo('Asia/Shanghai')


def memory_state():
    for base in (Path('/sys/fs/cgroup/memory'), Path('/sys/fs/cgroup')):
        usage = base / 'memory.usage_in_bytes'
        limit = base / 'memory.limit_in_bytes'
        if usage.exists() and limit.exists():
            try:
                return int(usage.read_text()), int(limit.read_text())
            except ValueError:
                pass
        usage = base / 'memory.current'
        limit = base / 'memory.max'
        if usage.exists() and limit.exists():
            try:
                value = limit.read_text().strip()
                return int(usage.read_text()), (int(value) if value != 'max' else 0)
            except ValueError:
                pass
    return 0, 0


def ppu_state():
    try:
        out = subprocess.run(['ppu-smi'], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=5, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {'raw_status': 'unavailable'}
    cards = []
    current_card = None
    for line in out.splitlines():
        header = re.search(r'\|\s*(\d+)\s+PPU-ZW810E', line)
        if header:
            current_card = int(header.group(1))
            continue
        if current_card is None or 'MiB /' not in line:
            continue
        memory = re.search(r'(\d+)MiB\s*/\s*(\d+)MiB', line)
        utilization = re.search(r'(\d+)%', line)
        if memory:
            cards.append({'ppu': current_card, 'used_mib': int(memory.group(1)),
                          'total_mib': int(memory.group(2)),
                          'util_percent': int(utilization.group(1)) if utilization else None})
        current_card = None
    for card in cards:
        card['pids'] = [int(match[1]) for match in re.findall(
            r'^\|\s*(\d+)\s+\S+\s+\S+\s+(\d+)\s+[CG]', out, flags=re.MULTILINE)
                       if int(match[0]) == card['ppu']]
    return {'cards': cards}


def disk_state():
    st = os.statvfs(ROOT)
    total = st.f_blocks * st.f_frsize
    free = st.f_bavail * st.f_frsize
    return {'total_bytes': total, 'free_bytes': free, 'used_ratio': (total-free)/total if total else None,
            'inode_free': st.f_favail}


def now():
    return datetime.now(SHANGHAI).isoformat(timespec='seconds')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def event(payload):
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with EVENTS.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'timestamp': now(), **payload}, ensure_ascii=False) + '\n')
        f.flush()


def append_monitor(row):
    MONITOR.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row)
    with MONITOR.open('a', encoding='utf-8', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--experiment-group', default='E12')
    parser.add_argument('--ppu', required=True, choices=('0', '1', 'cpu'))
    parser.add_argument('--cpu-budget-gib', type=float, default=24)
    parser.add_argument('--priority', type=int, default=100)
    parser.add_argument('--checkpoint-path', default='')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--interval', type=float, default=2)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == '--' else args.command
    if not command:
        raise SystemExit('command required after --')
    if args.cpu_budget_gib <= 0 or not 0.2 <= args.interval <= 30:
        parser.error('positive CPU budget and a sampling interval from 0.2 to 30 seconds are required')
    output = Path(args.output_dir).resolve()
    if not output.is_relative_to(RUNS):
        parser.error('output directory must be inside E12 runs')
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / 'e12_runner.log'
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
                'NUMEXPR_NUM_THREADS': '2', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS': '2',
                'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                'E12_SAFE_RUNNER': '1', 'TZ': 'Asia/Shanghai'})
    if str(args.ppu).isdigit():
        env['CUDA_VISIBLE_DEVICES'] = str(args.ppu)
        env['PPU_DEVICE'] = str(args.ppu)
    else:
        env['CUDA_VISIBLE_DEVICES'] = ''
    started = time.monotonic()
    task = {'task_id': args.task_id, 'experiment_group': args.experiment_group, 'ppu': args.ppu,
            'cpu_budget_gib': args.cpu_budget_gib, 'priority': args.priority, 'command': command,
            'checkpoint_path': args.checkpoint_path, 'output_dir': str(output), 'status': 'STARTING',
            'log_path': str(log_path), 'started': now(), 'pid': None, 'pgid': None,
            'return_code': None, 'peak_memory_bytes': 0, 'peak_ppu_mib': 0, 'peak_disk_used_ratio': 0}
    state_path = RUNS / f'{args.task_id}.json'
    progress_file = output / 'progress.json'
    lock = (RUNS / f'.resource-{args.ppu}.lock').open('a')
    event({'event': 'launch_attempt', 'task_id': args.task_id, 'ppu': args.ppu, 'command': command})
    current, limit = memory_state()
    disk = disk_state()
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        reason = 'an E12 task already holds this device or CPU slot'
    else:
        card = next((item for item in ppu_state().get('cards', [])
                     if str(item['ppu']) == args.ppu), None) if args.ppu != 'cpu' else None
        reason = None
        if time.time() >= DEADLINE:
            reason = 'deadline reached'
        elif not 0 < current < limit or current >= BLOCK or current + args.cpu_budget_gib * 2**30 >= HARD:
            reason = 'cgroup memory unavailable or insufficient headroom'
        elif disk['free_bytes'] < MIN_DISK_BYTES or disk['inode_free'] < 1024:
            reason = 'insufficient disk headroom'
        elif args.ppu != 'cpu' and (card is None or card['pids']):
            reason = 'assigned PPU unavailable or already in use'
    if reason is not None:
        task.update(status='NO_GO', reason=reason, finished=now(), return_code=75)
        write_json(state_path, task)
        event({'event': 'launch_blocked', 'task_id': args.task_id, 'reason': reason})
        lock.close()
        return 75
    write_json(state_path, task)
    with log_path.open('a', encoding='utf-8', buffering=1) as log:
        try:
            process = subprocess.Popen(command, cwd=ROOT.parent.parent, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            task.update(status='FAILED', finished=now(), return_code=127, reason=str(error))
            write_json(state_path, task)
            lock.close()
            return 127
        task['pid'] = process.pid
        task['pgid'] = process.pid
        task['status'] = 'RUNNING'
        write_json(state_path, task)
        event({'event': 'started', 'task_id': args.task_id, 'pid': process.pid, 'pgid': task['pgid']})
        stop_requested = None
        last_level = None
        while True:
            current, limit = memory_state()
            disk = disk_state()
            ppu = ppu_state()
            used_ppu = (next((x['used_mib'] for x in ppu.get('cards', []) if x['ppu'] == int(args.ppu)), 0)
                        if str(args.ppu).isdigit() else 0)
            task['peak_memory_bytes'] = max(task['peak_memory_bytes'], current)
            task['peak_ppu_mib'] = max(task['peak_ppu_mib'], used_ppu)
            task['peak_disk_used_ratio'] = max(task['peak_disk_used_ratio'], disk['used_ratio'] or 0)
            task['last_check'] = now()
            task['memory_bytes'] = current
            task['memory_limit_bytes'] = limit
            task['memory_level'] = ('HARD_STOP' if current >= HARD else 'STOP_LOW_PRIORITY' if current >= STOP_LOW
                                    else 'NO_NEW_HEAVY' if current >= BLOCK else 'WARNING' if current >= WARN else 'NORMAL')
            if progress_file.is_file():
                progress = json.loads(progress_file.read_text())
                task['progress'] = {key: progress.get(key) for key in ('status', 'epoch', 'step')}
            if task['memory_level'] != last_level:
                event({'event': 'memory_level', 'task_id': args.task_id, 'level': task['memory_level'],
                       'memory_bytes': current})
                last_level = task['memory_level']
            append_monitor({'timestamp': task['last_check'], 'task_id': args.task_id, 'pid': process.pid,
                            'ppu': args.ppu, 'memory_bytes': current, 'memory_limit_bytes': limit,
                            'memory_gib': round(current/2**30, 3), 'memory_level': task['memory_level'],
                            'ppu_used_mib': used_ppu, 'disk_free_bytes': disk['free_bytes'],
                            'disk_used_ratio': round(disk['used_ratio'], 6), 'inode_free': disk['inode_free']})
            write_json(state_path, task)
            return_code = process.poll()
            if return_code is not None:
                break
            stop_reason = None
            if time.time() >= DEADLINE or not current or current >= HARD - 2 * 2**30:
                stop_reason = 'deadline or protective memory stop'
            elif current >= STOP_LOW and args.priority < 90:
                stop_reason = 'low priority memory stop'
            elif disk['free_bytes'] < MIN_DISK_BYTES:
                stop_reason = 'disk reserve stop'
            if stop_reason and stop_requested is None:
                stop_requested = time.monotonic()
                task['stop_reason'] = stop_reason
                event({'event': 'stop_requested', 'task_id': args.task_id, 'reason': stop_reason})
                try:
                    os.killpg(task['pgid'], signal.SIGTERM)
                except ProcessLookupError:
                    pass
            elif stop_requested is not None and (current >= HARD or time.monotonic() - stop_requested > 20):
                try:
                    os.killpg(task['pgid'], signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(args.interval)
        return_code = process.returncode
    task['return_code'] = return_code
    task['status'] = ('PARTIAL' if stop_requested is not None else 'COMPLETE' if return_code == 0 else 'FAILED')
    task['finished'] = now()
    task['elapsed_seconds'] = time.monotonic() - started
    task['memory_level_at_finish'] = task.get('memory_level')
    write_json(state_path, task)
    event({'event': 'finished', 'task_id': args.task_id, 'return_code': return_code,
           'elapsed_seconds': task['elapsed_seconds'], 'peak_memory_bytes': task['peak_memory_bytes'],
           'peak_ppu_mib': task['peak_ppu_mib']})
    lock.close()
    return int(return_code) if return_code else int(stop_requested is not None)

if __name__ == '__main__':
    raise SystemExit(main())
