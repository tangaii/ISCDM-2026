"""Fixed-budget GPAL student fitting for one scheduler-assigned PPU."""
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

from data import case_input, cohort, flip_axes, raw_pair
from model import RDeltaFusion
from prediction import amp, load_model, predict, publish, torch_runtime
from settings import (CONFIGS, E14, FLEXICT, FLEXICT_SHA, PROTOCOL, RESULTS, ROOT, SEEDS, atomic_json,
                      drop, digest, now, read_json, require, run_dir, sha256, verify_code_manifest)
from teacher import FLIPS, read_targets

STOP = False

def stop(*_):
    global STOP
    STOP = True

def epoch_order(n, epoch, seed, batch):
    order_seed = seed + 100003 * epoch
    order = np.random.default_rng(order_seed).permutation(n).tolist()
    order += order[:(-len(order)) % batch]
    return order, order_seed

def config_for(group, seed, ppu, fold, fit, held, teacher_manifest):
    code_manifest_sha256 = verify_code_manifest()
    protocol = read_json(PROTOCOL)
    hp = protocol['training']
    return {
        'architecture': 'e15-gpal-global-preserved-aortic-learning-v1',
        'group': group, 'seed': seed, 'physical_ppu': ppu, 'fold': fold,
        'scope': 'Train158' if fold is None else 'outer-train fold',
        'features': ['aorta'], 'teacher_enabled': group in ('G2','G4','G5'),
        'global_supervision': group in ('G3','G4','G5'), 'bounded_residual': group == 'G5',
        'bounded_tau': protocol['loss']['bounded_tau'], 'lambda_global': protocol['loss']['lambda_global'],
        'lambda_kd': protocol['loss']['lambda_kd'], 'train_n': len(fit), 'held_n': len(held),
        'fit_case_ids_sha256': digest([s['case_id'] for s in fit]),
        'fit_patient_groups_sha256': digest(sorted(s['row']['patient_group'] for s in fit)),
        'held_ids_sha256': digest([s['case_id'] for s in held]),
        'folds_sha256': sha256(CONFIGS/'folds.json') if fold else None,
        'preprocess': 'e14-e10-hu-delta-full-grid-xy-v1',
        'input_dhw': [224,160,160], 'patch_grid': [14,10,10], 'patch_size': 16,
        'protocol_sha256': sha256(PROTOCOL), 'code_manifest_sha256': code_manifest_sha256,
        'e14_data_audit_sha256': sha256(E14/'results/audit.json'),
        'cache_lineage_sha256': read_json(E14/'results/audit.json')['cache_lineage_sha256'],
        'token_sha256': read_json(E14/'results/audit.json')['token_weights']['sha256'],
        'backbone_sha256': FLEXICT_SHA, 'backbone_path': str(FLEXICT),
        'updates': hp['full_updates'] if fold is None else hp['oof_updates'],
        'step_rule': 'fixed_final_epoch', 'epochs': hp['epochs'], 'effective_batch': hp['effective_batch'],
        'microbatch': hp['microbatch'], 'optimizer': hp['optimizer'], 'backbone_lr': hp['backbone_lr'],
        'head_lr': hp['head_lr'], 'weight_decay': hp['weight_decay'], 'gradient_clip': hp['gradient_clip'],
        'scheduler': hp['scheduler'], 'precision': hp['precision'], 'threshold': 0.5,
        'teacher_targets': teacher_manifest,
    }

def save_payload(path, payload):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fdatasync(stream.fileno())
    temp.replace(path)
    drop(path)

def read_protocol_lock():
    lock=(CONFIGS/'protocol.sha256').read_text().split()[0]
    require(lock==sha256(PROTOCOL),'frozen protocol file hash changed')

def current_memory():
    from pathlib import Path
    path = Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
    if not path.is_file():
        path = Path('/sys/fs/cgroup/memory.current')
    return int(path.read_text())

def gradient_diagnostics(model, losses):
    parameter = dict(model.named_parameters())['backbone.norm.weight']
    gradients = {name:torch.autograd.grad(loss,parameter,retain_graph=True)[0].detach().float()
                 for name,loss in losses.items() if loss is not None}
    norms = {name:float(grad.norm()) for name,grad in gradients.items()}
    cosines = {f'{left}/{right}':float(F.cosine_similarity(a.reshape(1,-1),b.reshape(1,-1)).item())
               for i,(left,a) in enumerate(gradients.items()) for right,b in list(gradients.items())[i+1:]}
    return {'parameter':'backbone.norm.weight','norms':norms,'cosines':cosines,
            'not_applicable':[name for name,value in losses.items() if value is None]}

def fit_model(group, seed, ppu, fold=None):
    read_protocol_lock()
    code_manifest_sha256 = verify_code_manifest()
    require(read_json(RESULTS/'audit.json')['status']=='PASS'
            and read_json(RESULTS/'audit.json')['protocol_sha256']==sha256(PROTOCOL),
            'E15 upstream audit does not match the frozen protocol')
    require(group in ('G2','G3','G4','G5') or (group == 'G1' and fold is not None),
            'G1 full is the audited E14 G2 reuse')
    if fold is not None:
        require(group in read_json(CONFIGS/'oof_plan.json')['groups'], 'group outside frozen OOF plan')
    fit, held = cohort(fold)
    kd = group in ('G2','G4','G5')
    target_cache, teacher_manifest = read_targets(seed, fit, fold) if kd else (None, None)
    config = config_for(group, seed, ppu, fold, fit, held, teacher_manifest)
    out = run_dir(group, seed, fold)
    out.mkdir(parents=True, exist_ok=True)
    config_path, best, recovery = out/'config.json', out/'best.pt', out/'recovery.pt'
    if config_path.exists():
        require(read_json(config_path) == config, 'resume configuration differs')
    else:
        atomic_json(config_path, config)
    device = torch.device('cuda:0')
    torch_runtime()
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'one BF16 PPU required')
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = RDeltaFusion(['aorta'], pretrained=True).to(device)
    preflight = read_json(RESULTS/'model_preflight.json')
    initial_global = hashlib_global(model)
    require(preflight['status'] == 'PASS' and preflight['code_manifest_sha256'] == code_manifest_sha256
            and initial_global == preflight['initialization'][str(seed)]['global_sha256'],
            'same-seed global initialization differs')
    optimizer = torch.optim.AdamW([
        {'params':model.backbone.parameters(),'lr':config['backbone_lr']},
        {'params':[p for n,p in model.named_parameters() if not n.startswith('backbone.')],'lr':config['head_lr']}],
        weight_decay=config['weight_decay'])
    stage = {'status':'RUNNING','step':0,'epoch':0,'sample_presentations':0,'backbone_calls':0,
             'backbone_sample_forwards':0,'initial_global_sha256':initial_global,
             'peak_allocated':0,'peak_reserved':0,'peak_cgroup_bytes':0,
             'loss_sum':0.,'final_bce_sum':0.,'global_bce_sum':0.,'kd_sum':0.,'grad_max':0.,
             'epochs':[],'epoch_totals':[0.,0.,0.,0.],'started':now(),'prior_seconds':0.,'resumes':[],
             'gradient_diagnostics':{}}
    begin = time.monotonic()
    if recovery.exists():
        payload = torch.load(recovery,map_location='cpu',weights_only=True,mmap=True)
        require(payload['config'] == config, 'recovery payload config differs')
        model.load_state_dict(payload['model'],strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        stage = payload['stage']
        stage['prior_seconds'] = stage.get('seconds',0.)
        stage['resumes'] = [*stage.get('resumes',[]), {'step':stage['step'],'at':now()}]
        torch.set_rng_state(payload['cpu_rng'])
        torch.cuda.set_rng_state(payload['device_rng'],device)
        del payload
        drop(recovery)
    hp = read_json(PROTOCOL)['training']
    batch, micro = hp['effective_batch'], hp['microbatch']
    updates_per_epoch = math.ceil(len(fit)/batch)
    total_steps = config['updates']

    def progress(status='RUNNING'):
        stage['seconds'] = stage.get('prior_seconds',0.) + time.monotonic() - begin
        stage['peak_cgroup_bytes'] = max(stage['peak_cgroup_bytes'],current_memory())
        atomic_json(out/'progress.json',{'status':status,'step':stage['step'],'epoch':stage['epoch'],
            'budget':total_steps,'group':group,'seed':seed,'fold':fold,'ppu':ppu,'seconds':stage['seconds'],'at':now()})

    def checkpoint_partial(status='PARTIAL'):
        progress(status)
        save_payload(recovery,{'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'stage':stage,'cpu_rng':torch.get_rng_state(),'device_rng':torch.cuda.get_rng_state(device)})

    progress()
    for epoch in range(stage['step']//updates_per_epoch + 1,hp['epochs']+1):
        model.train()
        order, order_seed = epoch_order(len(fit),epoch,seed,batch)
        begin_pos = (stage['step'] % updates_per_epoch)*batch
        for position in range(begin_pos,len(order),batch):
            if STOP:
                checkpoint_partial(); return 75
            ids = order[position:position+batch]
            optimizer.zero_grad(set_to_none=True)
            parts = torch.zeros(4,device=device)
            for offset in range(0,batch,micro):
                ix = ids[offset:offset+micro]
                seeds = [order_seed+i for i in ix]
                axes = [flip_axes(a) for a in seeds]
                release = current_memory() >= 105*2**30
                raw = [raw_pair(fit[i],release=release) for i in ix]
                first = [case_input(fit[i],device,seed=a,flips=f,raw=r) for i,a,f,r in zip(ix,seeds,axes,raw)]
                images, weights = (torch.stack(vals) for vals in zip(*first))
                labels = torch.tensor([fit[i]['row']['label'] for i in ix],dtype=torch.float32,device=device)
                truth = target_cache[torch.as_tensor(ix),torch.as_tensor([FLIPS.index(f) for f in axes])].to(device) if kd else None
                with amp(device):
                    evidence = model.evidence(*images.unbind(1),weights)
                    final, global_logit, _, _ = model.logits(evidence,bounded=config['bounded_residual'],
                        tau=config['bounded_tau'],local_seed=seed+(stage['step']+1)*29+offset)
                final_bce = F.binary_cross_entropy_with_logits(final,labels,reduction='sum')/batch
                global_bce = F.binary_cross_entropy_with_logits(global_logit,labels,reduction='sum')/batch
                cls = ((final_bce+config['lambda_global']*global_bce)/1.5
                       if config['global_supervision'] else final_bce)
                kd_loss = ((1.-F.cosine_similarity(evidence.scta_roi.float(),truth.detach().float(),dim=-1)).sum()/batch
                           if kd else None)
                loss = cls + config['lambda_kd']*kd_loss if kd_loss is not None else cls
                if fold is None and seed == 503 and stage['step']+1 in (100,400) and offset == 0:
                    stage['gradient_diagnostics'][str(stage['step']+1)] = gradient_diagnostics(
                        model,{'final_bce':final_bce,'global_bce':global_bce if config['global_supervision'] else None,
                               'teacher_kd':kd_loss})
                loss.backward()
                parts += torch.stack((loss.detach(),final_bce.detach(),global_bce.detach(),
                                      kd_loss.detach() if kd_loss is not None else loss.new_zeros(())))
                stage['backbone_calls'] += 2
                stage['backbone_sample_forwards'] += 2*len(ix)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            values = parts.detach().cpu().numpy().astype(np.float64)
            require(np.isfinite(values).all(),'nonfinite training values')
            stage['step'] += 1
            stage['epoch'] = epoch
            stage['sample_presentations'] += batch
            stage['epoch_totals'] = (np.asarray(stage['epoch_totals'])+values).tolist()
            stage['grad_max'] = max(stage['grad_max'],float(grad))
            stage['peak_allocated'] = max(stage['peak_allocated'],torch.cuda.max_memory_allocated(device))
            stage['peak_reserved'] = max(stage['peak_reserved'],torch.cuda.max_memory_reserved(device))
            if stage['step'] % 20 == 0:
                progress()
            if stage['step'] in (200,400) and stage['step'] < total_steps:
                checkpoint_partial('RECOVERY_CHECKPOINT')
            if position+batch == len(order):
                means = np.asarray(stage['epoch_totals'])/updates_per_epoch
                stage['epochs'].append({'epoch':epoch,'step':stage['step'],'presentations':len(order),
                    'loss':float(means[0]),'bce_final':float(means[1]),'bce_global':float(means[2]),'kd':float(means[3])})
                stage['epoch_totals'] = [0.,0.,0.,0.]
        if STOP:
            checkpoint_partial(); return 75
    require(stage['step'] == total_steps and stage['sample_presentations'] == total_steps*batch,
            'fixed training budget incomplete')
    require(all(value.dtype == torch.float32 for slots in optimizer.state.values() for value in slots.values()
                if isinstance(value,torch.Tensor)),'optimizer moments are not FP32')
    require(float(model.backbone.cls_token.grad.norm()) > 0.,'shared backbone did not receive a gradient')
    model.eval()
    before_save_rows = predict(model,held,device,bounded=config['bounded_residual'],spatial=fold is None,
                               release=current_memory() >= 105*2**30)
    payload = {'model':model.state_dict(),'config':config,'step':total_steps}
    save_payload(best,payload)
    weight_sha = sha256(best)
    (out/'best.sha256').write_text(f'{weight_sha}  best.pt\n',encoding='utf-8')
    del payload, model, optimizer
    torch.cuda.empty_cache()
    final_model, _ = load_model(group,seed,device,fold,expected_sha=weight_sha)
    rows = predict(final_model,held,device,bounded=config['bounded_residual'],
                   spatial=fold is None,release=current_memory() >= 105*2**30)
    require(before_save_rows == rows,'fixed-checkpoint fresh replay differs from in-memory evaluation')
    split = 'val' if fold is None else 'held'
    metrics = publish(out,split,rows,source='E15 fixed final checkpoint',fixed_step=total_steps,weight_sha256=weight_sha)
    verification = {'status':'PASS','weight_sha256':weight_sha,'config_sha256':sha256(config_path),
        'strict_load':True,'step':total_steps,'reloaded_n':len(rows),'max_abs_logit_difference':0.,
        'predictions_sha256':sha256(out/f'{split}_predictions.csv')}
    atomic_json(out/'checkpoint_verification.json',verification)
    stage.update(status='COMPLETE',completed=now(),weight_sha256=weight_sha,
        training_config_sha256=sha256(config_path),fixed_metrics=metrics,n_unique_train=len(fit),held_n=len(held))
    atomic_json(out/'training.json',stage)
    atomic_json(out/'epoch_metrics.json',{'train_epochs':stage['epochs'],'gradient_diagnostics':stage['gradient_diagnostics']})
    recovery.unlink(missing_ok=True)
    progress('COMPLETE')
    return 0

def hashlib_global(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith(('backbone.','delta_projection.','delta_gate.','head.')):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=('G1','G2','G3','G4','G5'))
    parser.add_argument('--seed',type=int,choices=SEEDS,required=True)
    parser.add_argument('--ppu',type=int,choices=(0,1),required=True)
    parser.add_argument('--fold',type=int,choices=range(1,6))
    args=parser.parse_args()
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    raise SystemExit(fit_model(args.group,args.seed,args.ppu,args.fold))
