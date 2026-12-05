"""Formal fixed-budget fit and strict final checkpoint replay on one assigned PPU."""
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

from audit import DEV, FOLDS
from data import case_input, cohort, crop_ctas, flip_axes, prepare_teacher, raw_pair
from metrics import measure_rows
from model import RDeltaFusion, Teacher
from prediction import amp, checkpoint, predict, publish, torch_runtime
from preflight import global_sha
from settings import (ARCHITECTURE, CONFIGS, DHW, E13, FLEXICT, FLEXICT_SHA, GIB, GRID, GROUPS, PATCH,
                      PREPROCESS, PROTOCOL, RESULTS, ROOT, SEEDS, atomic_json, deadline, digest,
                      drop, now, read_json, require, run_dir, save_text, sha256, upstream)
from teacher import FLIPS, publish_targets, read_targets

resources = upstream(E13 / 'code/resources.py', 'e13_resources')
STOP = False


def stop(*_):
    global STOP
    STOP = True


def save(path, payload):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fdatasync(stream.fileno())
    temp.replace(path)
    drop(path)


def epoch_order(fit_n, epoch, seed, batch):
    order_seed = seed + 100003 * epoch
    order = np.random.default_rng(order_seed).permutation(fit_n).tolist()
    order += order[:(-len(order)) % batch]
    return order, order_seed


def signature(group, seed, ppu, fold, fit, held, teacher):
    protocol = read_json(PROTOCOL)
    hp = protocol['training']
    n = len(fit)
    epochs, batch = hp['epochs'], hp['effective_batch']
    updates = epochs * math.ceil(n / batch)
    orders = [epoch_order(n, epoch, seed, batch) for epoch in range(1, epochs+1)]
    study = read_json(DEV)
    code = {name: sha256(ROOT / 'code' / name) for name in (
        'settings.py', 'audit.py', 'data.py', 'model.py', 'metrics.py', 'prediction.py',
        'train.py', 'teacher.py', 'preflight.py')}
    return {'architecture': ARCHITECTURE, 'group': group, 'seed': seed, 'physical_ppu': ppu, 'fold': fold,
            'scope': 'Train158' if fold is None else protocol['oof']['scope'],
            'features': protocol['groups'].get(group, []), 'train_n': n,
            'held_n': len(held), 'fit_case_ids_sha256': digest([s['case_id'] for s in fit]),
            'fit_patient_groups_sha256': digest(sorted(s['row']['patient_group'] for s in fit)),
            'held_ids_sha256': digest([s['case_id'] for s in held]), 'folds_sha256': sha256(FOLDS) if fold else None,
            'sample_augmentation_stream_sha256': digest([[(fit[i]['case_id'], key+i) for i in order] for order, key in orders]),
            'preprocess': PREPROCESS, 'input_dhw': list(DHW), 'patch_grid': list(GRID), 'patch_size': PATCH,
            'protocol_sha256': sha256(PROTOCOL), 'e14_data_audit_sha256': sha256(DEV),
            'cache_lineage_sha256': study['cache_lineage_sha256'], 'token_sha256': study['token_weights']['sha256'],
            'backbone_sha256': FLEXICT_SHA, 'backbone_path': str(FLEXICT), 'code_sha256': code,
            'teacher_targets': teacher, 'cta_audit_sha256': study['teacher']['audited_cta']['sha256'] if group == 'Teacher' else None,
            'updates': updates, 'step_rule': 'fixed_final_epoch', 'epochs': epochs, 'effective_batch': batch,
            'microbatch': hp['microbatch'], 'monitor_at': hp['monitor_at'] if fold is None else [],
            'optimizer': hp['optimizer'], 'backbone_lr': hp['backbone_lr'], 'head_lr': hp['head_lr'],
            'weight_decay': hp['weight_decay'], 'gradient_clip': hp['clip_grad_norm'], 'scheduler': hp['scheduler'],
            'precision': hp['precision'], 'threshold': .5}


def tensors_digest(tensors):
    out = hashlib.sha256()
    for tensor in tensors:
        cpu = tensor.detach().cpu().contiguous().reshape(-1)
        out.update(cpu.view(torch.uint8).numpy().tobytes())
    return out.hexdigest()


def recovery_fingerprints(model, opt, device):
    def take(value):
        x = value.detach().flatten()
        stride = max(1, x.numel() // 64)
        return x[::stride][:64]
    state = opt.state_dict()['state']
    return {'model_all_tensor_probes': tensors_digest(take(p) for p in model.state_dict().values()),
            'optimizer_tensor_probes': tensors_digest(take(t) for slots in state.values() for t in slots.values()
                                                     if isinstance(t, torch.Tensor)),
            'optimizer_slots': len(state),
            'cpu_rng': tensors_digest([torch.get_rng_state()]),
            'ppu_rng': tensors_digest([torch.cuda.get_rng_state(device)])}


def js(left, right):
    a = F.logsigmoid(torch.stack((left, -left), dim=-1).float())
    b = F.logsigmoid(torch.stack((right, -right), dim=-1).float())
    mix = torch.logaddexp(a, b) - math.log(2)
    return (.5 * ((a.exp() * (a-mix)).sum(-1) + (b.exp() * (b-mix)).sum(-1))).clamp_min(0)


def cosine_loss(evidence, target, batch):
    return (1 - F.cosine_similarity(evidence.scta_roi.float(), target.detach().float(), dim=-1)).sum() / batch


def student_loss(model, views, alt, target, truth, local_seed, batch, device):
    inp, w = views
    if alt is not None:
        gpu_rng = torch.cuda.get_rng_state(device)
        cpu_rng = torch.get_rng_state()
    with amp(device):
        e1 = model.evidence(*inp.unbind(1), w)
        z1, _, _ = model.logits(e1, local_seed=local_seed)
        if alt is not None:
            inp_alt, w_alt = alt
            z1_det, _, _ = model.logits(e1, dropout=False)
            # Replay official backbone randomness only, then use an independent BCE head draw.
            with torch.random.fork_rng(devices=[device.index]):
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng, device)
                e2 = model.evidence(*inp_alt.unbind(1), w_alt)
                torch.cuda.manual_seed(local_seed + 20_000_033)
                z2, _, _ = model.logits(e2, local_seed=local_seed + 30_000_037)
                z2_det, _, _ = model.logits(e2, dropout=False)
    bce = F.binary_cross_entropy_with_logits(z1, target, reduction='sum') / batch
    kc = cosine_loss(e1, truth, batch) if truth is not None else bce.new_zeros(())
    jc = bce.new_zeros(())
    if alt is not None:
        bce = .5 * (bce + F.binary_cross_entropy_with_logits(z2, target, reduction='sum') / batch)
        jc = js(z1_det, z2_det).sum() / batch
        if truth is not None:
            kc = .5 * (kc + cosine_loss(e2, truth, batch))
    return bce, kc, jc


def tracked_parameters(model, teacher):
    keys = {'backbone.cls_token', 'backbone.blocks.0.attn.qkv.weight'}
    if teacher:
        keys.add('project.0.weight')
    else:
        keys.update(('delta_projection.0.weight', 'delta_gate.0.weight', 'head.1.weight'))
        if model.has_roi:
            keys.update(('local_head.4.weight', 'ncct_roi.0.weight', 'scta_roi.0.weight'))
        if model.has_absolute:
            keys.add('absolute_roi.0.weight')
    named = dict(model.named_parameters())
    require(keys <= set(named), 'missing monitored parameter')
    return {name: named[name] for name in sorted(keys)}


def parameter_probes(tracked):
    return {name: p.detach().reshape(-1)[::max(1, p.numel()//128)].float().cpu().tolist()
            for name, p in tracked.items()}


def fit_model(group, seed, ppu, fold):
    begin = time.monotonic()
    is_teacher = group == 'Teacher'
    preflight = read_json(RESULTS / 'model_preflight.json')
    require(preflight['status'] == 'PASS' and preflight['protocol_sha256'] == sha256(PROTOCOL)
            and preflight['official_weight_sha256'] == FLEXICT_SHA
            and sha256(FLEXICT) == FLEXICT_SHA, 'formal fit is authorized only after G0 numerical acceptance')
    if fold is not None:
        frozen = read_json(CONFIGS / 'candidate_freeze.json')
        require(frozen['protocol_sha256'] == sha256(PROTOCOL) and frozen['folds_sha256'] == sha256(FOLDS)
                and (group in frozen['candidates'] or
                     (is_teacher and frozen['fold_teacher_required'])), 'OOF group is outside the frozen plan')
    require(not is_teacher or fold is not None, 'full Teachers are the audited E13 frozen models')
    protocol = read_json(PROTOCOL)
    hp = protocol['training']
    features = protocol['groups'].get(group, [])
    robust = 'consistency' in features
    kd = 'teacher' in features
    torch_runtime()
    device = torch.device('cuda:0')
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'exactly one assigned BF16 PPU required')
    fit, held = cohort(fold)
    if is_teacher:
        held = []
    target_cache, target_manifest = read_targets(seed, fit, fold) if kd else (None, None)
    config = signature(group, seed, ppu, fold, fit, held, target_manifest)
    output = run_dir(group, seed, fold)
    output.mkdir(parents=True, exist_ok=True)
    best, latest = (output / x for x in ('best.pt', 'recovery.pt'))
    if (output / 'training.json').exists():
        require(read_json(output / 'training.json')['status'] != 'COMPLETE', 'formal job is already complete')
    config_path = output / 'config.json'
    if config_path.exists():
        require(read_json(config_path) == config, 'resume training configuration changed')
    else:
        atomic_json(config_path, config)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = Teacher(pretrained=True) if is_teacher else RDeltaFusion(features, pretrained=True)
    initial_sha = None if is_teacher else global_sha(model)
    if not is_teacher:
        want = preflight['model']['common_global_initialization'][str(seed)]['official_e10_global_sha256']
        require(initial_sha == want, 'same-seed E10 global initialization differs')
    model.to(device)
    require(all(p.dtype == torch.float32 for p in model.parameters()), 'parameters must stay FP32')
    tracked = tracked_parameters(model, is_teacher)
    optimizer = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': config['backbone_lr']},
                                 {'params': [p for n, p in model.named_parameters()
                                             if not n.startswith('backbone.')], 'lr': config['head_lr']}],
                                  weight_decay=config['weight_decay'])
    step = 0
    timing = {'setup_seconds': 0., 'prior_seconds': 0., 'steps100': {}}
    stage = {'step': 0, 'epoch': 0, 'sample_presentations': 0, 'backbone_calls': 0,
             'backbone_sample_forwards': 0, 'epoch_totals': [0.]*4, 'epochs': [], 'validation': {},
             'initial_global_sha256': initial_sha, 'initial_params': parameter_probes(tracked),
             'gradient_probe_max': {n: 0. for n in tracked}, 'resumes': [], 'peak_cgroup_bytes': 0,
             'peak_device_allocated': 0, 'peak_device_reserved': 0}
    if latest.exists():
        recovered = torch.load(latest, map_location='cpu', weights_only=True, mmap=True)
        require(recovered['config'] == config, 'checkpoint resume config differs')
        model.load_state_dict(recovered['model'], strict=True)
        optimizer.load_state_dict(recovered['optimizer'])
        stage, timing = recovered['stage'], recovered['timing']
        torch.set_rng_state(recovered['cpu_rng'])
        torch.cuda.set_rng_state(recovered['device_rng'], device)
        seen = recovery_fingerprints(model, optimizer, device)
        require(seen == recovered['fingerprints'], 'resume model, optimizer or random states differ')
        stage['resumes'].append({'status': 'PASS', 'step': stage['step'], 'restored_at': now(), **seen})
        del recovered
        drop(latest)
        step = stage['step']
    past = timing['prior_seconds']
    raw_cta = crop_ctas(fit) if is_teacher else None
    timing['setup_seconds'] += time.monotonic() - begin
    marks = time.monotonic()
    interval_begin = marks
    finish_by = deadline('freeze') - 90
    n_updates = math.ceil(len(fit) / config['effective_batch'])
    total_steps = config['updates']

    def progress(status):
        mem = resources.memory()
        stage['peak_cgroup_bytes'] = max(stage['peak_cgroup_bytes'], mem['current'])
        stage['peak_device_allocated'] = max(stage['peak_device_allocated'], torch.cuda.max_memory_allocated(device))
        stage['peak_device_reserved'] = max(stage['peak_device_reserved'], torch.cuda.max_memory_reserved(device))
        atomic_json(output / 'progress.json', {'status': status, 'step': stage['step'], 'budget': total_steps,
                    'epoch': stage['epoch'], 'group': group, 'seed': seed, 'fold': fold, 'ppu': ppu,
                    'seconds': past + time.monotonic()-begin, 'last_loss': stage.get('last_loss'), 'at': now()})
        print(f'{group} fold={fold} seed={seed} PPU{ppu} {status} {stage["step"]}/{total_steps}', flush=True)

    def recover():
        timing['prior_seconds'] = past + time.monotonic() - begin
        save(latest, {'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'stage': stage, 'timing': timing, 'cpu_rng': torch.get_rng_state(),
                      'device_rng': torch.cuda.get_rng_state(device),
                      'fingerprints': recovery_fingerprints(model, optimizer, device)})

    progress('RUNNING')
    batch = config['effective_batch']
    micro = config['microbatch']
    for epoch in range(step // n_updates + 1, config['epochs'] + 1):
        model.train()
        order, order_seed = epoch_order(len(fit), epoch, seed, batch)
        begin_pos = (step % n_updates) * batch
        for position in range(begin_pos, len(order), batch):
            if STOP or time.time() >= finish_by:
                recover()
                progress('PARTIAL')
                return 75
            ids = order[position:position+batch]
            current = stage['step'] + 1
            release = resources.memory()['current'] >= 105 * GIB
            optimizer.zero_grad(set_to_none=True)
            parts = torch.zeros(4, device=device)
            for off in range(0, batch, micro):
                ix = ids[off:off+micro]
                seeds = [order_seed+i for i in ix]
                axes = [flip_axes(a) for a in seeds]
                y = torch.tensor([fit[i]['row']['label'] for i in ix], dtype=torch.float32, device=device)
                if is_teacher:
                    first = [prepare_teacher(fit[i], raw_cta[i], device, seed=a, flips=f)
                             for i, a, f in zip(ix, seeds, axes)]
                    inputs, w = (torch.stack(list(vals)) for vals in zip(*first))
                    with amp(device):
                        logits = model(inputs[:, 0], w).float()
                    bce = F.binary_cross_entropy_with_logits(logits, y, reduction='sum') / batch
                    kd_loss, js_loss = bce.new_zeros(()), bce.new_zeros(())
                    forward_count = 1
                else:
                    raw = [raw_pair(fit[i], release=release) for i in ix]
                    first = [case_input(fit[i], device, seed=a, flips=f, raw=r)
                             for i, a, f, r in zip(ix, seeds, axes, raw)]
                    views = tuple(torch.stack(vals) for vals in zip(*first))
                    alt = None
                    if robust:
                        second = [case_input(fit[i], device, seed=a+9000013, flips=f, raw=r)
                                  for i, a, f, r in zip(ix, seeds, axes, raw)]
                        alt = tuple(torch.stack(vals) for vals in zip(*second))
                    truth = target_cache[ix, [FLIPS.index(f) for f in axes]].to(device) if kd else None
                    bce, kd_loss, js_loss = student_loss(model, views, alt, y, truth,
                                                          seed + current*29 + off, batch, device)
                    forward_count = 4 if robust else 2
                loss = bce + hp['kd_weight']*kd_loss + hp['js_weight']*js_loss
                loss.backward()
                parts += torch.stack((loss.detach(), bce.detach(), kd_loss.detach(), js_loss.detach()))
                stage['backbone_calls'] += forward_count
                stage['backbone_sample_forwards'] += forward_count * len(ix)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            if current in (2, 100, total_steps):
                for name, p in tracked.items():
                    if p.grad is not None:
                        stage['gradient_probe_max'][name] = max(stage['gradient_probe_max'][name],
                                                                 float(p.grad.norm().item()))
            optimizer.step()
            values = parts.cpu().numpy().astype(np.float64)
            require(np.isfinite(values).all(), f'nonfinite loss at step {current}')
            stage.update(step=current, epoch=epoch, last_loss=float(values[0]), last_gradient_norm=float(grad))
            stage['epoch_totals'] = (np.asarray(stage['epoch_totals']) + values).tolist()
            stage['sample_presentations'] += batch
            if current % 100 == 0:
                timing['steps100'][str(current)] = time.monotonic()-interval_begin
                interval_begin = time.monotonic()
            if current % 20 == 0:
                progress('RUNNING')
            if position+batch == len(order):
                parts_name = ('loss', 'bce', 'kd', 'js')
                stage['epochs'].append({'epoch': epoch, 'step': current, 'presentations': len(order),
                                        **{k: v/n_updates for k, v in zip(parts_name, stage['epoch_totals'])}})
                stage['epoch_totals'] = [0.] * 4
            if current in config['monitor_at'] and current != total_steps:
                stage['validation'][str(current)] = measure_rows(predict(model, held, device, release=release))
                model.train()
            if current in (200, 400) and current < total_steps:
                recover()
                if fold is None and seed == 503 and group == 'G1' and current == 200 and not stage['resumes']:
                    progress('PLANNED_RESUME_VERIFICATION')
                    return 75
        step = 0

    require(stage['step'] == total_steps and stage['epoch'] == config['epochs']
            and stage['sample_presentations'] == total_steps*batch, 'formal fit did not finish expected budget')
    finish_params = parameter_probes(tracked)
    change = {n: float(np.linalg.norm(np.array(v) - stage['initial_params'][n])) for n, v in finish_params.items()}
    require(all(np.isfinite(v) and v > 0 for v in change.values())
            and all(np.isfinite(v) and v > 0 for v in stage['gradient_probe_max'].values()),
            f'expected model branches did not update: {change}, {stage["gradient_probe_max"]}')
    require(all(all(t.dtype == torch.float32 for t in slot.values() if isinstance(t, torch.Tensor))
                for slot in optimizer.state.values()), 'AdamW moments must be FP32')
    # All formal outputs are produced from exactly the final weights.
    prior_rows = [] if is_teacher else predict(model, held, device)
    if prior_rows:
        stage['validation'][str(total_steps)] = measure_rows(prior_rows)
    if fold is None:
        require(set(stage['validation']) == {'200', '400', '600'}, 'missing full monitoring step')
    atomic_json(output / 'epoch_metrics.json', {'train_epochs': stage['epochs'], 'fixed_validation': stage['validation']})
    save(best, {'model': model.state_dict(), 'config': config, 'step': total_steps})
    checkpoint_sha = sha256(best)
    save_text(output / 'best.sha256', f'{checkpoint_sha}  best.pt\n')
    del model, optimizer, tracked
    torch.cuda.empty_cache()
    reloaded, _ = checkpoint(best, device)
    final_rows = [] if is_teacher else predict(reloaded, held, device)
    difference = max((abs(a['logit']-b['logit']) for a, b in zip(prior_rows, final_rows, strict=True)), default=0.)
    require(difference == 0., f'fresh fixed checkpoint logits differ {difference}')
    split = 'val' if fold is None else 'held'
    verification = {'status': 'PASS', 'weight_sha256': checkpoint_sha,
                    'config_sha256': sha256(config_path), 'strict_load': True, 'step': total_steps,
                    'max_absolute_reloaded_logit_difference': difference,
                    'reloaded_n': len(final_rows), 'resume_verifications': stage['resumes']}
    if final_rows:
        published = publish(output, split, final_rows, fixed_step=total_steps, weight_sha256=checkpoint_sha)
        verification['predictions_sha256'] = sha256(output / f'{split}_predictions.csv')
    else:
        published = None
    atomic_json(output / 'checkpoint_verification.json', verification)
    progress('COMPLETE')
    total_record = {k: v for k, v in stage.items() if k not in ('initial_params', 'epoch_totals', 'epochs')}
    total_record.update(status='COMPLETE', completed=now(), group=group, seed=seed, fold=fold, physical_ppu=ppu,
                        training_config_sha256=sha256(config_path), weight_sha256=checkpoint_sha,
                        seconds=past + time.monotonic() - begin, seconds_after_setup=time.monotonic()-marks,
                        timing=timing, parameter_probe_change_l2=change, n_unique_train=len(fit),
                        fixed_metrics=published, n_eval=len(held), teacher_has_gradients=False if kd else None)
    atomic_json(output / 'training.json', total_record)
    if is_teacher:
        reloaded.requires_grad_(False)
        publish_targets(reloaded, fit, raw_cta, seed, fold, device)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=(*GROUPS, 'Teacher'))
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--ppu', type=int, choices=(0, 1), required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    raise SystemExit(fit_model(args.group, args.seed, args.ppu, args.fold))
