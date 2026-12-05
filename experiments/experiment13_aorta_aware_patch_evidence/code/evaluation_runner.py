"""Run independent validation, inference acceptance, and the historical evaluation in order."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import signal
import time

import resource_runner
from settings import FREEZE, ROOT, append_summary, atomic_json, now, read_json

TRAINING = ROOT / 'results/training_summary.json'
WORK = ROOT / 'code'


def mark(phase):
    path = ROOT / 'run_state.json'
    state = read_json(path)
    state.update(status='RUNNING', phase=phase, updated_at=now())
    atomic_json(path, state)
    print(now(), phase, flush=True)


def run(name, script, *args, card=None):
    return resource_runner.guarded(name, [WORK / script, *args], card)


def require(code, stage):
    if code != 0:
        raise RuntimeError(f'{stage} failed ({code}); inspect runs/operations/{stage}.log')


def duo(stage):
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, f'{stage}-{seed}', 'evaluate.py', stage, '--seed', seed, card=card)
                for card, seed in enumerate((503, 1208))]
        for seed, job in zip((503, 1208), jobs):
            require(job.result(), f'{stage}-{seed}')


def wait_for_fit():
    while time.time() < FREEZE - 100 and not resource_runner.STOP:
        if TRAINING.is_file():
            with (ROOT / 'runs/scheduler.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    return
        time.sleep(4)
    raise InterruptedError('formal training did not release the evaluation phase before the freeze window')


def execute(start, wait):
    if wait:
        wait_for_fit()
    stage_order = ('val', 'acceptance', 'history', 'report')
    begin = stage_order.index(start)
    if begin <= 0:
        mark('Val40 evaluation, checkpoint reload and mechanisms')
        duo('val')
        require(run('val-analysis', 'analysis.py', 'val'), 'val-analysis')
        val = read_json(ROOT / 'results/val_selection.json')
        append_summary('实验13 AAER Val40 正式评价与历史评价前排序',
                       f'两 seed 等权概率，固定阈值 0.5。Val40 AUROC、ACC 和 LogLoss 排序为 '
                       f'{", ".join(val["val40_group_order"])}。通过 Val40 与局部贡献门槛的组为 '
                       f'{", ".join(val["eligible_local_groups"]) or "无"}。'
                       '已完成固定分支屏蔽和成像扰动评价。该排序仅使用 Val40。')
    if begin <= 1:
        mark('independent native NCCT inference and Val40-only deployment seal')
        require(run('prepare-acceptance', 'deployment_audit.py', 'prepare'), 'prepare-acceptance')
        with ThreadPoolExecutor(max_workers=2) as pool:
            aaer = pool.submit(run, 'acceptance-aaer', 'deployment_audit.py', 'aaer', card=0)
            fallback = pool.submit(run, 'acceptance-system-c', 'deployment_audit.py', 'fallback', card=1)
            aaer_code, fallback_code = aaer.result(), fallback.result()
        if aaer_code or fallback_code:
            raise RuntimeError(f'independent inference needs inspection, AAER exit {aaer_code}, System C exit {fallback_code}')
        require(run('seal-deployment', 'deployment_audit.py', 'seal'), 'seal-deployment')
        acceptance = read_json(ROOT / 'results/inference_acceptance.json')['tests']
        if any(test['status'] != 'PASS' for test in acceptance.values()):
            raise RuntimeError(f'independent inference failed verification: {acceptance}')
    if begin <= 2:
        mark('sealed old_Test200 historical evaluation')
        require(run('historical-audit', 'audit.py', 'historical', '--workers', 6), 'historical-audit')
        duo('historical')
        require(run('historical-analysis', 'analysis.py', 'test'), 'historical-analysis')
    mark('artifact verification and final report')
    require(run('freeze-report', 'report.py'), 'freeze-report')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-training', action='store_true')
    parser.add_argument('--start', choices=('val', 'acceptance', 'history', 'report'), default='val')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, resource_runner.stop)
    signal.signal(signal.SIGINT, resource_runner.stop)
    try:
        execute(args.start, args.wait_training)
    except Exception as error:
        atomic_json(ROOT / 'results/pipeline_interruption.json',
                    {'timestamp': now(), 'status': 'PARTIAL', 'error': f'{type(error).__name__}: {error}'})
        raise


if __name__ == '__main__':
    main()

