"""Run every frozen E15 training job under one measured global admission lock."""
from __future__ import annotations

import argparse
import csv
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from resources import disk_free, memory, ppu, cpu_io
from settings import (CONFIGS, GIB, RESULTS, ROOT, RUNS, SEEDS, append_summary, atomic_json,
                      now, read_json, require, sha256, state, verify_code_manifest)

STOP=False

def stop(*_):
    global STOP
    STOP=True

def make_task(group,seed,fold=None):
    cards={503:0,1208:1,2026:0}
    runner='code/train_frozen_local.py' if group.startswith('G6') else 'code/train.py'
    args=[runner,group,'--seed',str(seed),'--ppu',str(cards[seed])]
    if fold is not None: args.extend(['--fold',str(fold)])
    key=f'{group}-{seed}' if fold is None else f'F{fold}-{group}-{seed}'
    output=(RUNS if fold is None else RUNS/'OOF'/f'fold{fold}')/group/f'seed{seed}'
    return {'id':key,'group':group,'seed':seed,'fold':fold,'card':cards[seed],
            'command':args,'output':output,'completed':output/'training.json','failures':0,'after':0.,
            'dynamic_extra':False}

def plan():
    tasks=[]
    for group in ('G2','G3','G4','G5'):
        for seed in SEEDS: tasks.append(make_task(group,seed))
    for fold in range(1,6):
        for group in ('G1','G2','G3','G4','G5'):
            for seed in SEEDS: tasks.append(make_task(group,seed,fold))
    for fold in range(1,6):
        for seed in SEEDS: tasks.append(make_task('G6A',seed,fold))
    for seed in SEEDS: tasks.append(make_task('G6A',seed))
    for seed in (503,1208,2026): tasks.append(make_task('G6B',seed))
    return tasks

def completed(task):
    path=task['completed']
    if not path.is_file(): return False
    try:
        item=read_json(path)
        return item.get('status')=='COMPLETE' and item.get('weight_sha256')==sha256(task['output']/'best.pt')
    except (OSError,KeyError,ValueError):
        return False

def progress_step(task):
    path=task['output']/'progress.json'
    return read_json(path).get('step',0) if path.exists() else 0

def event(name,job,**extra):
    import json
    record={'at':now(),'event':name,'task':job['id'],'ppu':job['card'],**extra}
    line=json.dumps(record,ensure_ascii=False)
    with (RUNS/'task_events.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(line+'\n');stream.flush()
    print(line,flush=True)

def launch(task):
    task['output'].mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(task['card']),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
        MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    with (task['output']/'train.log').open('ab') as log:
        proc=subprocess.Popen([sys.executable,'-B',*task['command']],cwd=ROOT,env=env,stdout=log,
                              stderr=subprocess.STDOUT,start_new_session=True)
    return {**task,'process':proc,'started':time.monotonic(),'signal_at':None}

def release_registered_cache():
    # The E15 data reader uses posix_fadvise on each mapped NCCT/sCTA file after copying its crop.
    return None

def run():
    code_manifest_sha256=verify_code_manifest()
    require(read_json(RESULTS/'audit.json')['status']=='PASS','upstream reuse audit is required')
    preflight=read_json(RESULTS/'model_preflight.json')
    require(preflight['status']=='PASS' and preflight['code_manifest_sha256']==code_manifest_sha256,
            'numerical preflight and frozen source manifest are required')
    protocol=read_json(CONFIGS/'protocol.json');resource=protocol['resource']
    tasks=plan();active={};failed=set();completed_groups=set();started=time.monotonic()
    initial=memory();oom_initial=initial.get('oom_kill',0) or 0;fail_initial=initial.get('failcnt',0) or 0
    peak={'current':initial['current'],'anon':initial['anon'],'file':initial['file']}
    gpu_peak={0:0,1:0};disk_min=disk_free()
    samples={'two_jobs':[],'four_jobs':[],'six_jobs':[]}
    last_sample=None;stable_samples=0;last_usage=initial['current'];last_growth=[]
    expanded=False;six_tested=False;six_started=None;quiet_until=0.;hard_stop=False
    launches_allowed=True;monitor=RUNS/'resource_monitor.csv'
    run_state=ROOT/'run_state.json'
    with monitor.open('a',newline='',encoding='utf-8') as stream:
        fields=('at','elapsed_seconds','cgroup_bytes','anon_bytes','file_bytes','limit_bytes','oom','oom_kill',
            'failcnt','under_oom','disk_free_bytes','ppu0_mib','ppu1_mib','ppu0_util','ppu1_util',
            'active_tasks','updates_total','cpu_seconds_active','cpu_read_bytes','cpu_write_bytes','cpu_rchar','cpu_wchar')
        writer=csv.DictWriter(stream,fieldnames=fields)
        if stream.tell()==0: writer.writeheader()
        while True:
            tick=time.monotonic()
            for key,job in list(active.items()):
                rc=job['process'].poll()
                if rc is None: continue
                del active[key]
                source=next(x for x in tasks if x['id']==key)
                if rc==0 and completed(source):
                    event('complete',job,step=progress_step(source),seconds=tick-job['started'])
                elif rc==75 or job['signal_at'] is not None:
                    source['after']=tick+20.
                    event('resumable',job,code=rc,step=progress_step(source))
                else:
                    source['failures']+=1
                    event('failure',job,code=rc,attempt=source['failures'],log=str(source['output']/'train.log'))
                    if source['failures']>=2: failed.add(key)
                    else: source['after']=tick+10.
            mem=memory();cards=ppu();free=disk_free()
            peak={key:max(peak[key],mem[key]) for key in peak}
            gpu_peak={i:max(gpu_peak[i],cards[i]['used_mib']) for i in (0,1)}
            disk_min=min(disk_min,free)
            jobs=list(active.values());counts={i:sum(j['card']==i for j in jobs) for i in (0,1)}
            io=[cpu_io(j['process'].pid) for j in jobs]
            values=list(map(sum,zip(*io))) if io else [0,0,0,0,0]
            total_steps=sum(progress_step(t) for t in tasks)
            current_ids=tuple(sorted(active))
            writer.writerow({'at':now(),'elapsed_seconds':tick-started,'cgroup_bytes':mem['current'],
                'anon_bytes':mem['anon'],'file_bytes':mem['file'],'limit_bytes':mem['limit'],
                'oom':mem.get('oom'),'oom_kill':mem.get('oom_kill'),'failcnt':mem.get('failcnt'),
                'under_oom':mem.get('under_oom'),'disk_free_bytes':free,
                'ppu0_mib':cards[0]['used_mib'],'ppu1_mib':cards[1]['used_mib'],
                'ppu0_util':cards[0]['util_percent'],'ppu1_util':cards[1]['util_percent'],
                'active_tasks':' '.join(current_ids),'updates_total':total_steps,
                'cpu_seconds_active':values[0],'cpu_read_bytes':values[1],'cpu_write_bytes':values[2],
                'cpu_rchar':values[3],'cpu_wchar':values[4]})
            stream.flush()
            same=last_sample is not None and last_sample[2]==current_ids
            if same and len(active) in samples and total_steps>last_sample[1]:
                label={2:'two_jobs',4:'four_jobs',6:'six_jobs'}[len(active)]
                samples[label].append((total_steps-last_sample[1],tick-last_sample[0]))
            last_sample=(tick,total_steps,current_ids)
            for label,groups in (('FULL_G2_G3_G4_G5',('G2','G3','G4','G5')),
                                 ('MAIN_OOF',('G1','G2','G3','G4','G5'))):
                stage_tasks=[t for t in tasks if (t['group'] in groups and
                    ((label.startswith('FULL') and t['fold'] is None) or (label=='MAIN_OOF' and t['fold'] is not None)))]
                if label not in completed_groups and stage_tasks and all(completed(t) for t in stage_tasks):
                    completed_groups.add(label)
                    if label.startswith('FULL'):
                        append_summary('主线全量双 seed 正式训练完成',
                            'G2 至 G5 各完成固定 600 步。G1 全量直接复用通过审计的 E14 G2。每个新成员有独立配置、训练日志、固定末步权重及权重身份记录。')
                    else:
                        append_summary('G1—G5 正式五折 OOF 训练完成',
                            'G1 至 G5 的两个 seed、五个 fold 均完成固定 480 步。折外预测及双 seed 集成等待独立重放和完整病例核验。')
            usage=(tick-last_usage>2.5 and mem['current']-last_usage or 0)
            last_growth.append(mem['current']-last_usage)
            last_growth=last_growth[-5:]
            last_usage=mem['current']
            growing=max(last_growth,default=0)>2*GIB
            emergency=(mem['current']>=128*GIB or (mem.get('oom_kill') or 0)>oom_initial or
                       (mem.get('failcnt') or 0)>fail_initial or any(cards[i]['used_mib']>=81920 for i in (0,1)))
            reduce=(mem['current']>=120*GIB or free<52*GIB or any(cards[i]['used_mib']>=81920 for i in (0,1)))
            if emergency or reduce:
                to_signal=[j for j in reversed(jobs) if j['signal_at'] is None]
                if emergency: selected=to_signal
                else: selected=to_signal[:max(1,len(to_signal)//2)]
                for job in selected:
                    job['process'].terminate();job['signal_at']=tick
                    event('checkpoint_signal',job,memory_bytes=mem['current'],disk_free_bytes=free)
                quiet_until=tick+35.
                if emergency: hard_stop=True
            if mem['current']>=130*GIB or free<50*GIB:
                hard_stop=True
                for job in active.values():
                    if job['signal_at'] is None:
                        job['process'].terminate();job['signal_at']=tick;event('hard_budget_stop',job,memory_bytes=mem['current'],free=free)
            if hard_stop:
                for job in active.values():
                    if job['signal_at'] is not None and tick-job['signal_at']>25:
                        job['process'].kill();event('forced_recovery_stop',job,memory_bytes=mem['current'])
            if time.time()>=__import__('datetime').datetime.fromisoformat(protocol['deadline_bjt']['no_large_launch']).timestamp():
                launches_allowed=False
            if STOP: launches_allowed=False
            if not active and (all(completed(t) for t in tasks) or hard_stop or not launches_allowed): break
            if not active and all(completed(t) or t['id'] in failed for t in tasks): break
            stable_samples=stable_samples+1 if not growing and mem['current']<110*GIB and tick>=quiet_until else 0
            if launches_allowed and not hard_stop and tick>=quiet_until:
                # Bootstrap one training stream on each PPU. Expand to two/card only
                # after a stable measured window below the E15 memory guardrails.
                per_card_limit=2 if stable_samples>=8 and mem['current']<110*GIB else 1
                for card in (0,1):
                    if counts[card]>=per_card_limit or cards[card]['used_mib']>=76800:
                        continue
                    for task in tasks:
                        if len(active)>=4: break
                        if task['card']!=card or task['id'] in active or task['id'] in failed or completed(task) or task['after']>tick: continue
                        fresh=memory()['current']
                        if fresh+3*GIB>=115*GIB or disk_free()<52*GIB: break
                        job=launch(task);active[task['id']]=job;counts[card]+=1
                        event('launch_four_task_window' if per_card_limit==2 else 'launch_bootstrap',job,cgroup_bytes=fresh)
                        break
            if len(active)==4 and launches_allowed and not six_tested and stable_samples>=16 and mem['current']+6*GIB<105*GIB \
                    and all(cards[i]['used_mib']<70*1024 for i in (0,1)) and not growing:
                for task in tasks:
                    if len(active)>=6: break
                    if task['id'] in active or task['id'] in failed or completed(task) or task['after']>tick: continue
                    if counts[task['card']]>=3: continue
                    fresh=memory()['current']
                    if fresh+3*GIB>=110*GIB or cards[task['card']]['used_mib']>=70*1024: break
                    job=launch(task);job['dynamic_extra']=True;active[task['id']]=job
                    counts[task['card']]+=1;event('launch_six_task_probe',job,cgroup_bytes=fresh)
                if len(active)==6:
                    six_tested=True;six_started=tick;stable_samples=0
            if len(active)==6 and six_started and tick-six_started>=60:
                four=samples['four_jobs'];six=samples['six_jobs']
                four_rate=sum(u for u,t in four)/sum(t for u,t in four) if four else None
                six_rate=sum(u for u,t in six)/sum(t for u,t in six) if six else None
                if ((four_rate is not None and six_rate is not None and six_rate<four_rate*1.05)
                        or mem['current']>=110*GIB or growing or any(cards[i]['used_mib']>=76800 for i in (0,1))):
                    extras=[j for j in reversed(list(active.values())) if j['dynamic_extra'] and j['signal_at'] is None]
                    for job in extras[:2]:
                        job['process'].terminate();job['signal_at']=tick
                        event('shrink_to_four_after_probe',job,four_updates_per_second=four_rate,six_updates_per_second=six_rate)
                    six_started=None;quiet_until=tick+35.
            state('TRAINING_RUNNING',status='RUNNING',active_tasks=sorted(active),memory_bytes=mem['current'],
                  ppu_cards=cards,completed=sum(completed(t) for t in tasks),total_tasks=len(tasks))
            time.sleep(resource['monitor_seconds'])
    done=[t['id'] for t in tasks if completed(t)]
    pending=[t['id'] for t in tasks if not completed(t)]
    final_mem=memory()
    report={'status':'COMPLETE' if len(done)==len(tasks) else ('PARTIAL' if done else 'NOT_RUN'),
        'started':now(),'finished':now(),'elapsed_seconds':time.monotonic()-started,'completed':done,
        'failed':sorted(failed),'pending':pending,'completed_count':len(done),'task_count':len(tasks),
        'peak_cgroup_bytes':peak,'peak_ppu_memory_mib':gpu_peak,'minimum_disk_free_bytes':disk_min,
        'initial_cgroup':initial,'final_cgroup':final_mem,'initial_oom_kill':oom_initial,'initial_failcnt':fail_initial,
        'observed_throughput':{name:{'updates':sum(u for u,t in seq),'seconds':sum(t for u,t in seq),
            'updates_per_second':sum(u for u,t in seq)/sum(t for u,t in seq) if seq else None} for name,seq in samples.items()},
        'six_task_probe':six_tested,'oom_kill_delta':(final_mem.get('oom_kill') or 0)-oom_initial,
        'failcnt_delta':(final_mem.get('failcnt') or 0)-fail_initial,'new_Test80_access':False,
        'code_manifest_sha256':code_manifest_sha256}
    atomic_json(RESULTS/'resource_audit.json',report)
    state('TRAINING_COMPLETE' if report['status']=='COMPLETE' else 'TRAINING_PARTIAL',status=report['status'],resource_audit_sha256=sha256(RESULTS/'resource_audit.json'))
    append_summary('正式训练资源审计',f"E15 正式新增训练任务完成 {len(done)}/{len(tasks)}。cgroup 当前用量峰值 {peak['current']/GIB:.2f} GiB，匿名内存峰值 {peak['anon']/GIB:.2f} GiB，文件缓存峰值 {peak['file']/GIB:.2f} GiB。双卡显存峰值分别为 {gpu_peak[0]/1024:.2f}/{gpu_peak[1]/1024:.2f} GiB。OOM Kill 增量 {report['oom_kill_delta']}，failcnt 增量 {report['failcnt_delta']}。详细任务和吞吐收据见 `results/resource_audit.json`。")
    return 0 if report['status']=='COMPLETE' else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.parse_args()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    lock=RUNS/'.global_admission.lock'
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(run())
