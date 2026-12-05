"""Run a formal 15-epoch, 600-update AAER or frozen-Teacher fit on one PPU."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import (TEACHER_AUDIT, case_input, flips_from_seed, raw_pair, raw_teacher,
                  release_caches, samples)
from model import AAER, ARCHITECTURE, Teacher
from prediction import amp, checkpoint_model, measure, predict, publish, torch_runtime
from resources import memory
from settings import (DHW, FLEXICT, FLEXICT_SHA, FREEZE, GIB, GRID, PATCH, PROTOCOL, ROOT,
                      atomic_json, drop, now, read_json, sha256)

VALIDATIONS = (200, 400, 600)
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def save(path, payload):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fdatasync(stream.fileno())
    temporary.replace(path)
    drop(path)


def js(left, right):
    left, right = left.float(), right.float()
    a = torch.stack((F.logsigmoid(left), F.logsigmoid(-left)), dim=-1)
    b = torch.stack((F.logsigmoid(right), F.logsigmoid(-right)), dim=-1)
    m = torch.logaddexp(a, b) - np.log(2.)
    return .5 * ((a.exp() * (a - m)).sum(-1) + (b.exp() * (b - m)).sum(-1))


def tracked_backbone(model):
    values = {}
    for name, parameter in model.backbone.named_parameters():
        if name in ('cls_token', 'patch_embed_3D.proj.weight') or name in ('blocks.0.attn.qkv.weight', 'norm.weight'):
            flat = parameter.detach().flatten()
            indices = torch.linspace(0, flat.numel() - 1, steps=min(128, flat.numel()), device=flat.device).long()
            values[name] = flat[indices].float().cpu().tolist()
    if len(values) < 2:
        raise RuntimeError('backbone update probes not found')
    return values


def head_sha(model):
    check = hashlib.sha256()
    for name, param in model.named_parameters():
        if not name.startswith('backbone.'):
            check.update(name.encode())
            check.update(param.detach().numpy().tobytes())
    return check.hexdigest()


@torch.inference_mode()
def teacher_targets(train, raw, path, device):
    target, _ = checkpoint_model(path, device, path.with_suffix('.sha256').read_text().split()[0])
    for param in target.parameters():
        param.requires_grad_(False)
    features = {}
    flips = [tuple(axis for axis, chosen in zip((-1, -2), flags) if chosen)
             for flags in product((False, True), repeat=2)]
    for i, (sample, cta) in enumerate(zip(train, raw)):
        for axes in flips:
            images, weights = case_input(sample, device, flips=axes, raw=cta)
            with amp(device):
                _, region = target.roi(images, weights[None])
            features[i, axes] = region.squeeze(0).float().cpu()
    return features


def make_config(group, seed, gpu, fit, validation):
    protocol = read_json(PROTOCOL)
    frozen = read_json(ROOT / 'results/audit.json')
    student = group != 'Teacher'
    features = protocol['groups'][group] if student else []
    wants_teacher = group in ('G5', 'G6', 'Teacher')
    sig = {
        'architecture': ARCHITECTURE, 'group': group, 'features': features, 'seed': seed, 'physical_ppu': gpu,
        'source_protocol_sha256': sha256(PROTOCOL), 'cohort': 'Train158', 'train_n': len(fit),
        'val_cohort': 'Val40' if validation else None, 'val_n': len(validation), 'threshold': .5,
        'input_dhw': list(DHW), 'patch_size': PATCH, 'expected_grid_dhw': list(GRID), 'precision': 'BF16',
        'backbone': 'Official FlexiCT-3D', 'backbone_path': str(FLEXICT), 'backbone_sha256': FLEXICT_SHA,
        'optimizer': 'AdamW', 'backbone_lr': protocol['backbone_lr'], 'head_lr': protocol['head_lr'],
        'weight_decay': protocol['weight_decay'], 'gradient_clip': protocol['gradient_clip'], 'scheduler': 'constant',
        'epochs': protocol['epochs'], 'updates': protocol['updates'], 'effective_batch': protocol['effective_batch'],
        'microbatch': protocol['microbatch'], 'validation_updates': list(VALIDATIONS) if validation else [],
        'epoch_tail': protocol['epoch_tail'], 'training_augmentation': protocol['fusion']['augmentation'],
        'cache_lineage_sha256': frozen['cache_lineage_sha256'], 'token_cache_sha256': frozen['token_weights']['sha256'],
        'lambda_distill': .05 if 'teacher' in features else 0., 'lambda_cons': .05 if 'consistency' in features else 0.,
        'distill_from': None, 'teacher_cta_lineage_sha256': None, 'code_sha256': {
            name: sha256(ROOT / 'code' / name) for name in
            ('settings.py', 'geometry.py', 'model.py', 'data.py', 'prediction.py', 'train.py')},
    }
    if wants_teacher:
        proof = read_json(TEACHER_AUDIT)
        if proof['status'] != 'PASS':
            raise ValueError('Teacher training/distillation is gated on original Train158 CTA PASS')
        sig['teacher_cta_lineage_sha256'] = sha256(TEACHER_AUDIT)
        if student:
            path = ROOT / f'runs/Teacher/seed{seed}/best.pt'
            digest = path.with_suffix('.sha256').read_text().split()[0]
            if digest != sha256(path):
                raise ValueError('frozen Teacher SHA256 differs')
            sig['distill_from'] = {'path': str(path), 'sha256': digest}
    return sig


def fit_group(group, seed, physical_gpu):
    start_time = time.monotonic()
    is_teacher = group == 'Teacher'
    output = ROOT / 'runs' / group / f'seed{seed}'
    output.mkdir(parents=True, exist_ok=True)
    latest, best = (output / name for name in ('latest.pt', 'best.pt'))
    if (output / 'training.json').is_file() and read_json(output / 'training.json')['status'] == 'COMPLETE':
        raise FileExistsError(f'formal run already finished: {output}')
    device = torch.device('cuda:0')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1:
        raise RuntimeError('exactly one assigned BF16 PPU must be visible')
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch_runtime()
    fit = samples('train')
    val = [] if is_teacher else samples('val')
    config = make_config(group, seed, physical_gpu, fit, val)
    if sha256(FLEXICT) != FLEXICT_SHA:
        raise ValueError('official FlexiCT-3D file changed')
    if (output / 'config.json').is_file() and read_json(output / 'config.json') != config:
        raise ValueError('formal run configuration changed')
    atomic_json(output / 'config.json', config)
    model = Teacher(not latest.is_file()) if is_teacher else AAER(config['features'], not latest.is_file())
    start_head = head_sha(model)
    model.to(device)
    ppu_initial = tracked_backbone(model)
    opt = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': config['backbone_lr']},
        {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')],
         'lr': config['head_lr']},
    ], weight_decay=config['weight_decay'])
    stage = {'step': 0, 'epoch': 0, 'seconds': 0., 'samples_seen': 0, 'epoch_totals': [0.] * 4,
             'history': [], 'validation': {}, 'initial_head_sha256': start_head,
             'initial_backbone_probes': ppu_initial, 'peak_cgroup_bytes': 0, 'peak_ppu_allocated_bytes': 0,
             'peak_ppu_reserved_bytes': 0, 'last_update_loss': None, 'last_grad_norm': None, 'resumes': 0,
             'hundred_step_seconds': {}, 'feature_layout': None}
    resumed_state = None
    if latest.is_file():
        resumed_state = torch.load(latest, map_location='cpu', weights_only=True)
        if resumed_state['config'] != config:
            raise ValueError('incompatible recovery checkpoint')
        model.load_state_dict(resumed_state['model'], strict=True)
        opt.load_state_dict(resumed_state['optimizer'])
        stage = resumed_state['stage']
        stage['resumes'] += 1
        cpu_rng, ppu_rng = resumed_state['cpu_rng'], resumed_state['ppu_rng']
        del resumed_state
        drop(latest)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(ppu_rng, device)
    past = stage['seconds']
    clock_100 = time.monotonic()
    is_distilled = config['lambda_distill'] != 0
    consistent = config['lambda_cons'] != 0
    raw = targets = None
    if is_teacher or is_distilled:
        state_cpu, state_ppu = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        print(f'{group} seed{seed} reading audited Train158 real CTA in RAM', flush=True)
        raw = raw_teacher(fit)
        if is_distilled:
            targets = teacher_targets(fit, raw, Path(config['distill_from']['path']), device)
            del raw
            raw = None
        torch.set_rng_state(state_cpu)
        torch.cuda.set_rng_state(state_ppu, device)

    def update_status():
        stage['seconds'] = past + time.monotonic() - start_time
        stage['peak_cgroup_bytes'] = max(stage['peak_cgroup_bytes'], memory()['current'])
        stage['peak_ppu_allocated_bytes'] = max(stage['peak_ppu_allocated_bytes'],
                                                torch.cuda.max_memory_allocated(device))
        stage['peak_ppu_reserved_bytes'] = max(stage['peak_ppu_reserved_bytes'],
                                               torch.cuda.max_memory_reserved(device))
        stage['feature_layout'] = model.observed

    def progress(status):
        update_status()
        record = {'status': status, 'group': group, 'seed': seed, 'ppu': physical_gpu,
                  **{k: stage[k] for k in ('step', 'epoch', 'seconds', 'samples_seen', 'last_update_loss',
                                            'last_grad_norm', 'peak_cgroup_bytes', 'peak_ppu_allocated_bytes',
                                            'peak_ppu_reserved_bytes', 'hundred_step_seconds', 'feature_layout')},
                  'updated_at': now()}
        atomic_json(output / 'progress.json', record)
        print(f'{group} seed{seed} ppu{physical_gpu} {status} {stage["step"]}/600 '
              f'{stage["seconds"]:.1f}s loss={stage["last_update_loss"]}', flush=True)

    def save_recovery():
        update_status()
        save(latest, {'config': config, 'model': model.state_dict(), 'optimizer': opt.state_dict(), 'stage': stage,
                      'cpu_rng': torch.get_rng_state(), 'ppu_rng': torch.cuda.get_rng_state(device)})

    progress('RUNNING')
    n_updates = (len(fit) + 3) // 4
    for epoch in range(stage['step'] // n_updates + 1, config['epochs'] + 1):
        model.train()
        order_seed = seed + 100003 * epoch
        order = np.random.default_rng(order_seed).permutation(len(fit))
        order = np.concatenate((order, order[:(-len(order)) % 4]))
        pos = (stage['step'] % n_updates) * 4
        release = memory()['current'] >= 105 * GIB
        for start in range(pos, len(order), config['effective_batch']):
            if STOP or time.time() >= FREEZE - 90:
                save_recovery()
                progress('PARTIAL')
                return 75
            current_step = stage['step'] + 1
            batch = [int(i) for i in order[start:start+4]]
            opt.zero_grad(set_to_none=True)
            parts = torch.zeros(4, device=device)
            release = memory()['current'] >= 105 * GIB if start % 8 == 0 else release
            for first in range(0, len(batch), config['microbatch']):
                ix = batch[first:first + config['microbatch']]
                augment_seeds = [order_seed + i for i in ix]
                data = [raw[i] if is_teacher else raw_pair(fit[i], release) for i in ix]
                tensors = [case_input(fit[i], device, seed=aug, raw=volume)
                           for i, aug, volume in zip(ix, augment_seeds, data)]
                views, weights = (torch.stack(values) for values in zip(*tensors))
                target = torch.tensor([fit[i]['row']['label'] for i in ix], dtype=torch.float32, device=device)
                with amp(device):
                    if is_teacher:
                        logits = model(views[:, 0], weights)
                    else:
                        logits, roi = model(views[:, 0], views[:, 1], weights)
                bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='sum') / 4.
                distill, consistency = bce.new_zeros(()), bce.new_zeros(())
                if is_distilled:
                    truth = torch.stack([targets[i, flips_from_seed(aug)] for i, aug in zip(ix, augment_seeds)]).to(device)
                    distill = (1. - F.cosine_similarity(roi.float(), truth)).sum() / 4.
                if consistent:
                    bumped = [case_input(fit[i], device, seed=aug + 9000013, flips=flips_from_seed(aug), raw=volume)
                              for i, aug, volume in zip(ix, augment_seeds, data)]
                    alt, alt_weights = (torch.stack(values) for values in zip(*bumped))
                    with amp(device):
                        logits_alt, _ = model(alt[:, 0], alt[:, 1], alt_weights)
                    consistency = js(logits, logits_alt).sum() / 4.
                loss = bce + config['lambda_distill'] * distill + config['lambda_cons'] * consistency
                loss.backward()
                parts += torch.stack((loss.detach(), bce.detach(), distill.detach(), consistency.detach()))
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            values = parts.cpu().numpy().astype(float)
            if not np.isfinite(values).all():
                raise RuntimeError(f'nonfinite loss at step {current_step}')
            opt.step()
            stage['step'] = current_step
            stage['epoch'] = epoch
            stage['samples_seen'] += len(batch)
            stage['last_update_loss'] = float(values[0])
            stage['last_grad_norm'] = float(grad)
            stage['epoch_totals'] = (np.asarray(stage['epoch_totals']) + values).tolist()
            if current_step % 100 == 0:
                stage['hundred_step_seconds'][str(current_step)] = time.monotonic() - clock_100
                clock_100 = time.monotonic()
            if current_step % 20 == 0:
                progress('RUNNING')
            if current_step % n_updates == 0:
                names = ('loss', 'bce', 'cosine_loss', 'consistency_js')
                stage['history'].append({'epoch': epoch, 'step': current_step, 'presentations': len(order),
                                         **{key: v / n_updates for key, v in zip(names, stage['epoch_totals'])}})
                stage['epoch_totals'] = [0.] * 4
            if current_step in VALIDATIONS:
                if val:
                    rows = predict(model, val, device)['full']
                    stage['validation'][str(current_step)] = measure(rows)
                    if current_step == 600:
                        publish(output, 'val', rows, step=600, checkpoint=str(best))
                    model.train()
                atomic_json(output / 'epoch_metrics.json', {'train_epochs': stage['history'],
                                                              'val_at_updates': stage['validation']})
                if current_step != 600:
                    save_recovery()
    if (stage['step'], stage['epoch'], stage['samples_seen']) != (600, 15, 2400):
        raise RuntimeError('formal update, epoch or presentation count differs')
    backbone_final = tracked_backbone(model)
    change = {name: float(np.linalg.norm(np.array(backbone_final[name]) - initial))
              for name, initial in stage['initial_backbone_probes'].items()}
    if not all(np.isfinite(list(change.values()))) or max(change.values()) == 0:
        raise RuntimeError('backbone parameter probes did not update')
    save(best, {'model': model.state_dict(), 'config': config, 'step': 600})
    digest = sha256(best)
    shafile = best.with_suffix('.sha256')
    tmp = shafile.with_suffix('.tmp')
    tmp.write_text(f'{digest}  best.pt\n')
    tmp.replace(shafile)
    update_status()
    report = {k: v for k, v in stage.items() if k not in ('initial_backbone_probes', 'epoch_totals')}
    report.update(status='COMPLETE', finished=now(), n_unique_train=len(fit), seed=seed, physical_ppu=physical_gpu,
                  backbone_parameter_probe_l2=change, weight_sha256=digest, weights=str(best),
                  cache_lineage_sha256=config['cache_lineage_sha256'], val40=stage['validation'].get('600'))
    atomic_json(output / 'training.json', report)
    progress('COMPLETE')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=(*[f'G{i}' for i in range(1, 7)], 'Teacher'))
    parser.add_argument('--seed', type=int, choices=(503, 1208), required=True)
    parser.add_argument('--ppu', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    return fit_group(args.group, args.seed, args.ppu)


if __name__ == '__main__':
    raise SystemExit(main())

