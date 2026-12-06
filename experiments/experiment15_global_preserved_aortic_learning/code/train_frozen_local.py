"""Fit only new Aorta-local heads while every selected base is frozen."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import case_input, cohort, raw_pair
from frozen_local import FrozenLocal, base_reference
from prediction import amp, predict, publish, torch_runtime
from settings import (CONFIGS, FLEXICT_SHA, PREPROCESS, PROTOCOL, RESULTS, ROOT, SEEDS, atomic_json,
                      drop, digest, now, read_json, require, run_dir, sha256, verify_code_manifest)

STOP = False

def stop(*_):
    global STOP
    STOP = True

def epoch_order(n, epoch, seed, batch):
    key=seed+100003*epoch
    order=np.random.default_rng(key).permutation(n).tolist()
    order+=order[:(-len(order))%batch]
    return order,key

def save(path, payload):
    temp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        torch.save(payload,stream)
        stream.flush()
        os.fdatasync(stream.fileno())
    temp.replace(path)
    drop(path)

def train(group,seed,ppu,fold=None):
    require((CONFIGS/'protocol.sha256').read_text().split()[0]==sha256(PROTOCOL),'frozen protocol hash changed')
    code_manifest_sha256=verify_code_manifest()
    require(read_json(RESULTS/'audit.json')['status']=='PASS'
            and read_json(RESULTS/'audit.json')['protocol_sha256']==sha256(PROTOCOL),
            'upstream audit does not match the frozen protocol')
    require(read_json(RESULTS/'model_preflight.json').get('code_manifest_sha256')==code_manifest_sha256,
            'source manifest differs from the model preflight')
    require(group in ('G6A','G6B') and (group!='G6B' or fold is None),'invalid frozen-local unit')
    require((group!='G6B' and seed in SEEDS) or (group=='G6B' and seed in (503,1208,2026)),
            'seed is outside the frozen group plan')
    if group=='G6A' and fold is not None:
        require(group in read_json(CONFIGS/'oof_plan.json')['groups'],'G6-A OOF plan differs')
    if group=='G6B':
        require(fold is None,'G6-B has no matching OOF lineage')
    fit,held=cohort(fold)
    ref=base_reference(group,seed,fold)
    hp=read_json(PROTOCOL)['training']
    config={'architecture':'e15-gpal-frozen-local-v1','group':group,'seed':seed,'physical_ppu':ppu,'fold':fold,
        'scope':'Train158' if fold is None else 'outer-train fold','fit_case_ids_sha256':digest([s['case_id'] for s in fit]),
        'fit_patient_groups_sha256':digest(sorted(s['row']['patient_group'] for s in fit)),
        'held_ids_sha256':digest([s['case_id'] for s in held]),'train_n':len(fit),'held_n':len(held),
        'folds_sha256':sha256(CONFIGS/'folds.json') if fold else None,'updates':hp['full_updates'] if fold is None else hp['oof_updates'],
        'epochs':hp['epochs'],'effective_batch':hp['effective_batch'],'microbatch':hp['microbatch'],
        'head_lr':hp['head_lr'],'weight_decay':hp['weight_decay'],'gradient_clip':hp['gradient_clip'],
        'optimizer':hp['optimizer'],'scheduler':hp['scheduler'],'precision':hp['precision'],'threshold':.5,
        'backbone_sha256':FLEXICT_SHA,'protocol_sha256':sha256(PROTOCOL),
        'preprocess':PREPROCESS,
        'code_manifest_sha256':code_manifest_sha256,
        'cache_lineage_sha256':read_json(RESULTS/'audit.json')['cache_lineage_sha256'],
        'token_sha256':read_json(RESULTS/'audit.json')['token_cache']['sha256'],
        'frozen_base':ref,'trained_parameter_scope':'new Aorta local head only',
        'ensemble':'mean of sigmoid(global) and sigmoid(local), equal 0.5 weights'}
    out=run_dir(group,seed,fold);out.mkdir(parents=True,exist_ok=True)
    config_path,best,recovery=out/'config.json',out/'best.pt',out/'recovery.pt'
    if config_path.exists(): require(read_json(config_path)==config,'frozen-base config differs')
    else: atomic_json(config_path,config)
    torch_runtime(); device=torch.device('cuda:0')
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'one BF16 PPU required')
    torch.manual_seed(seed);torch.cuda.manual_seed(seed)
    model=FrozenLocal(ref).to(device)
    require(model.verify_frozen()==model.base_initial_sha256,'frozen base did not initialize immutably')
    optimizer=torch.optim.AdamW(model.local.parameters(),lr=config['head_lr'],weight_decay=config['weight_decay'])
    stage={'status':'RUNNING','step':0,'epoch':0,'sample_presentations':0,'backbone_calls':0,
        'backbone_sample_forwards':0,'updated_parameter_count':sum(p.numel() for p in model.local.parameters()),
        'peak_allocated':0,'peak_reserved':0,'peak_cgroup_bytes':0,'epochs':[],'epoch_totals':[0.,0.],
        'started':now(),'prior_seconds':0.,'resumes':[],'base_initial_sha256':model.base_initial_sha256}
    begin=time.monotonic()
    if recovery.exists():
        payload=torch.load(recovery,map_location='cpu',weights_only=True,mmap=True)
        require(payload['config']==config,'frozen recovery config differs')
        model.local.load_state_dict(payload['local'],strict=True);optimizer.load_state_dict(payload['optimizer'])
        stage=payload['stage'];stage['prior_seconds']=stage.get('seconds',0.)
        stage['resumes']=[*stage.get('resumes',[]),{'step':stage['step'],'at':now()}]
        torch.set_rng_state(payload['cpu_rng']);torch.cuda.set_rng_state(payload['device_rng'],device)
        del payload;drop(recovery)
    batch,micro=hp['effective_batch'],hp['microbatch'];steps_per_epoch=math.ceil(len(fit)/batch);total=config['updates']
    def memory():
        from pathlib import Path
        p=Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
        if not p.is_file():p=Path('/sys/fs/cgroup/memory.current')
        return int(p.read_text())
    def progress(status='RUNNING'):
        stage['seconds']=stage.get('prior_seconds',0.)+time.monotonic()-begin
        stage['peak_cgroup_bytes']=max(stage['peak_cgroup_bytes'],memory())
        atomic_json(out/'progress.json',{'status':status,'step':stage['step'],'epoch':stage['epoch'],'budget':total,
            'group':group,'seed':seed,'fold':fold,'ppu':ppu,'seconds':stage['seconds'],'at':now()})
    def recovery_save():
        progress('PARTIAL')
        save(recovery,{'config':config,'local':model.local.state_dict(),'optimizer':optimizer.state_dict(),
            'stage':stage,'cpu_rng':torch.get_rng_state(),'device_rng':torch.cuda.get_rng_state(device)})
    progress()
    # Retain a fixed global logit probe from the first outer-train member.
    probe_sample=fit[0]
    probe_raw=raw_pair(probe_sample,release=memory()>=105*2**30)
    probe_input,probe_weights=case_input(probe_sample,device,flips=(),raw=probe_raw)
    with torch.no_grad(),amp(device):
        probe_before=model.components(*[x[None] for x in probe_input],probe_weights[None])[0].detach().cpu()
    for epoch in range(stage['step']//steps_per_epoch+1,hp['epochs']+1):
        model.train()
        order,key=epoch_order(len(fit),epoch,seed,batch)
        begin_pos=(stage['step']%steps_per_epoch)*batch
        for position in range(begin_pos,len(order),batch):
            if STOP:recovery_save();return 75
            ids=order[position:position+batch];optimizer.zero_grad(set_to_none=True)
            parts=torch.zeros(2,device=device)
            for offset in range(0,batch,micro):
                ix=ids[offset:offset+micro]; seeds=[key+i for i in ix]
                raw=[raw_pair(fit[i],release=memory()>=105*2**30) for i in ix]
                inputs=[case_input(fit[i],device,seed=a,raw=r) for i,a,r in zip(ix,seeds,raw)]
                images,weights=(torch.stack(values) for values in zip(*inputs))
                labels=torch.tensor([fit[i]['row']['label'] for i in ix],dtype=torch.float32,device=device)
                with amp(device):
                    _,local=model.components(*images.unbind(1),weights,local_seed=seed+(stage['step']+1)*29+offset)
                loss=F.binary_cross_entropy_with_logits(local,labels,reduction='sum')/batch
                loss.backward();parts+=torch.stack((loss.detach(),loss.detach()))
                stage['backbone_calls']+=2;stage['backbone_sample_forwards']+=2*len(ix)
            grad=torch.nn.utils.clip_grad_norm_(model.local.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();values=parts.detach().cpu().numpy().astype(np.float64)
            require(np.isfinite(values).all(),'nonfinite local-head loss')
            stage['step']+=1;stage['epoch']=epoch;stage['sample_presentations']+=batch
            stage['epoch_totals']=(np.asarray(stage['epoch_totals'])+values).tolist()
            stage['last_gradient_norm']=float(grad)
            stage['peak_allocated']=max(stage['peak_allocated'],torch.cuda.max_memory_allocated(device))
            stage['peak_reserved']=max(stage['peak_reserved'],torch.cuda.max_memory_reserved(device))
            if stage['step']%20==0:progress()
            if stage['step'] in (200,400) and stage['step']<total:recovery_save()
            if position+batch==len(order):
                avg=np.asarray(stage['epoch_totals'])/steps_per_epoch
                stage['epochs'].append({'epoch':epoch,'step':stage['step'],'presentations':len(order),'loss':float(avg[0])})
                stage['epoch_totals']=[0.,0.]
        if STOP:recovery_save();return 75
    require(stage['step']==total and stage['sample_presentations']==total*batch,'fixed local budget incomplete')
    frozen_sha=model.verify_frozen()
    with torch.no_grad(),amp(device):
        probe_after=model.components(*[x[None] for x in probe_input],probe_weights[None])[0].detach().cpu()
    require(torch.equal(probe_before,probe_after),'frozen global reference logit changed')
    model.eval()
    rows_before= predict(model,held,device,spatial=fold is None,release=memory()>=105*2**30)
    save(best,{'model':model.local.state_dict(),'config':config,'step':total})
    weight_sha=sha256(best);(out/'best.sha256').write_text(f'{weight_sha}  best.pt\n',encoding='utf-8')
    del model,optimizer
    torch.cuda.empty_cache()
    from prediction import load_model
    loaded,_=load_model(group,seed,device,fold,expected_sha=weight_sha)
    rows=predict(loaded,held,device,spatial=fold is None,release=memory()>=105*2**30)
    require(rows_before==rows,'frozen-base member replay differs after reload')
    split='val' if fold is None else 'held'
    metrics=publish(out,split,rows,source='frozen global plus independent local head',fixed_step=total,
        weight_sha256=weight_sha,frozen_base_sha256=frozen_sha)
    verification={'status':'PASS','weight_sha256':weight_sha,'config_sha256':sha256(config_path),'strict_load':True,
        'step':total,'reloaded_n':len(rows),'frozen_base_state_sha256':frozen_sha,
        'global_probe_max_abs_difference':0.,'predictions_sha256':sha256(out/f'{split}_predictions.csv')}
    atomic_json(out/'checkpoint_verification.json',verification)
    stage.update(status='COMPLETE',completed=now(),weight_sha256=weight_sha,training_config_sha256=sha256(config_path),
        fixed_metrics=metrics,n_unique_train=len(fit),held_n=len(held),frozen_base_state_sha256=frozen_sha,
        global_probe_max_abs_difference=0.)
    atomic_json(out/'training.json',stage);atomic_json(out/'epoch_metrics.json',{'train_epochs':stage['epochs']})
    recovery.unlink(missing_ok=True);progress('COMPLETE')
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('group',choices=('G6A','G6B'))
    parser.add_argument('--seed',type=int,choices=(503,1208,2026),required=True)
    parser.add_argument('--ppu',type=int,choices=(0,1),required=True)
    parser.add_argument('--fold',type=int,choices=range(1,6))
    args=parser.parse_args();signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    raise SystemExit(train(args.group,args.seed,args.ppu,args.fold))
