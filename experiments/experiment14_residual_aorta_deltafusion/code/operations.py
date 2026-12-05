"""Run two assigned research workers under the common E14 resource lock."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

from audit import DEV, expected_cache
from settings import (E13, GIB, RESULTS, ROOT, RUNS, atomic_json, check_ref, drop, now,
                      read_json, require, sha256, upstream)

resources = upstream(E13/'code/resources.py', 'e13_resources')
STOP = False


def stop(*_):
    global STOP
    STOP = True


def release_cold_headroom():
    before = resources.memory()['current']
    if before < 94*GIB:
        return 0
    paths = sorted(RUNS.glob('G*/seed*/best.pt')) + sorted(RUNS.glob('OOF/fold*/G*/seed*/best.pt'))
    released = 0
    for path in paths:
        if path.is_file() and path.resolve()==path:
            drop(path)
            released += 1
        if released % 12 == 0 and resources.memory()['current'] < 93*GIB:
            return released
    audit = read_json(DEV)
    source = read_json(check_ref(audit['e13_audit'], E13/'results/audit.json'))
    require(audit['status']=='PASS', 'page-cache hint requires audited pre-read application files')
    for split in ('train','val'):
        for case,sample in source['splits'][split]['cases'].items():
            for name in ('ncct','v5'):
                ref=sample[name]
                drop(check_ref(ref,expected_cache(split,case,name,ref),content=False))
                released += 1
            if released % 12 == 0 and resources.memory()['current'] < 93*GIB:
                return released
    return released


def dual(stage):
    scripts = {
        'val': [('evaluate.py', 'val', '--seed', str(seed)) for seed in (503,1208)],
        'oof-replay': [('oof.py', '--replay-seed', str(seed)) for seed in (503,1208)],
        'final-replay': [('deployment_audit.py','verify-final','--shard-index',str(card)) for card in (0,1)],
        'mechanisms': [('analysis.py', 'mechanisms', '--seed', str(seed)) for seed in (503,1208)],
        'historical': [('evaluate.py', 'test', '--seed', str(seed)) for seed in (503,1208)],
        'cold': [('inference.py', '--input-dir', str(RUNS/'acceptance/inputs'), '--output-dir',
                  str(RUNS/'acceptance/inference'), '--config', str(ROOT/'configs/acceptance_system.json'),
                  '--device', 'cuda:0', '--num-shards', '2', '--shard-index', str(card), '--resume')
                 for card in range(2)],
    }
    scripts['cold-resume'] = scripts['cold']
    jobs = {}
    peak = {name:0 for name in ('current','anon','file')}
    cards = {card:0 for card in range(2)}
    limit = None
    t0 = time.monotonic()
    minimum = resources.disk_free()
    output = RUNS/'operations'
    output.mkdir(exist_ok=True)
    statuses = {}
    first = resources.memory()
    with (RUNS/'admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache_hints = release_cold_headroom() if stage.startswith('cold') else 0
        monitor = (output/f'{stage}_monitor.jsonl').open('a')
        try:
            while len(statuses) != 2:
                mem = resources.memory()
                ppu = resources.ppu()
                for name in peak:
                    peak[name] = max(peak[name], mem[name])
                for card in cards:
                    cards[card] = max(cards[card], ppu[card]['used_mib'])
                free = resources.disk_free()
                minimum = min(free, minimum)
                monitor.write(json.dumps({'at':now(), 'memory':mem, 'devices':ppu, 'disk_free':free,
                                          'workers':{i: p.pid for i,p in jobs.items()}})+'\n')
                monitor.flush()
                pending = [i for i in range(2) if i not in jobs and i not in statuses]
                if not STOP and time.monotonic() - t0 < 600:
                    for i in pending:
                        projected = resources.memory()['current'] + (14 if stage.startswith('cold') else 4)*GIB
                        if projected >= 113*GIB or free <= 53*GIB or ppu[i]['used_mib'] >= 75*1024:
                            continue
                        env = os.environ.copy()
                        env.update(CUDA_VISIBLE_DEVICES=str(i), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                                   MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1',
                                   PYTHONUNBUFFERED='1')
                        with (output/f'{stage}_ppu{i}.log').open('ab') as stream:
                            cmd = [sys.executable, '-B', 'code/'+scripts[stage][i][0], *scripts[stage][i][1:]]
                            jobs[i] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                                       start_new_session=True)
                if STOP or mem['current'] >= 120*GIB or free < 51*GIB or (mem['oom_kill'] or 0) > (first['oom_kill'] or 0) or any(
                        p['used_mib'] >= 80*1024 for p in ppu.values()):
                    if limit is None:
                        limit = time.monotonic()
                        for p in jobs.values():
                            if p.poll() is None:
                                os.killpg(p.pid, signal.SIGTERM)
                    elif time.monotonic() - limit > 5:
                        for p in jobs.values():
                            if p.poll() is None:
                                os.killpg(p.pid, signal.SIGKILL)
                    for i in pending:
                        statuses[i] = 75
                for i,p in list(jobs.items()):
                    result = p.poll()
                    if result is not None:
                        statuses[i] = result
                        del jobs[i]
                if not jobs and time.monotonic() - t0 >= 600:
                    statuses.update({i:75 for i in pending})
                if len(statuses) != 2:
                    time.sleep(2.5)
        finally:
            monitor.close()
    result = {'status': 'COMPLETE' if all(v == 0 for v in statuses.values()) else 'PARTIAL',
              'wall_seconds': time.monotonic()-t0, 'exit_codes': statuses, 'peak_memory': peak,
              'peak_ppu_mib': cards, 'minimum_disk_bytes': minimum, 'initial_events':first,
              'final_events':resources.memory(), 'cold_cache_hints':cache_hints}
    atomic_json(RESULTS/f'{stage}_operations.json', result)
    print(result, flush=True)
    return 0 if result['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('val','oof-replay','mechanisms','historical','cold','cold-resume','final-replay'))
    args = parser.parse_args()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    raise SystemExit(dual(args.stage))
