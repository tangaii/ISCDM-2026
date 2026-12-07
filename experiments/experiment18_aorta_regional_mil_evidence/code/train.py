"""Fit one frozen ARME++ formal task from the official E10 initialization."""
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

from e18_data import case_input, cohort, flip_axes, raw_pair
from e18_prediction import amp, load_model, predict, torch_runtime
from e18_settings import (E14, E15, GROUPS, GIB, RESULTS, SEEDS, atomic_json, digest,
                          now, read_json, require, run_dir, sha256, verify_protocol)
from arme_model import ARME, global_state_sha256

STOP = False


def stop(*_):
    global STOP
    STOP = True


def epoch_order(n, epoch, seed, batch):
    order_seed = seed + 100003 * epoch
    order = np.random.default_rng(order_seed).permutation(n).tolist()
    order += order[:(-len(order)) % batch]
    return order, order_seed


def cgroup_memory():
    root = __import__('pathlib').Path('/sys/fs/cgroup/memory')
    current = int((root / 'memory.usage_in_bytes').read_text())
    stat = {key: int(value) for key, value in
            (line.split()[:2] for line in (root / 'memory.stat').read_text().splitlines())}
    return {'current': current, 'anon': stat.get('rss', stat.get('anon', 0)),
            'file': stat.get('cache', stat.get('file', 0))}


def config_for(group, seed, ppu, fold, fit, held):
    protocol = verify_protocol()
    training = protocol['training']
    audit = read_json(E15 / 'results/audit.json')
    require(audit['status'] == 'PASS', 'E15 source audit is not passing')
    return {
        'architecture': 'armepp-flexict3d-region-and-patch-gated-mil-v1',
        'group': group, 'seed': seed, 'physical_ppu': ppu, 'fold': fold,
        'scope': 'Train158' if fold is None else 'outer-train fold',
        'global_supervision': group in ('G4', 'G6', 'G9'),
        'lambda_global': 0.5, 'train_n': len(fit), 'held_n': len(held),
        'fit_case_ids_sha256': digest([sample['case_id'] for sample in fit]),
        'fit_patient_groups_sha256': digest(sorted(sample['row']['patient_group'] for sample in fit)),
        'held_ids_sha256': digest([sample['case_id'] for sample in held]),
        'folds_sha256': sha256(protocol_path_folds()) if fold else None,
        'preprocess': 'E15 audited E14/E10 fixed V5 1.5mm full-grid HU delta and synchronized XY flip',
        'input_dhw': [224, 160, 160], 'patch_grid': [14, 10, 10], 'patch_size': 16,
        'protocol_sha256': sha256(E15 / 'configs/protocol.json'),
        'e18_protocol_sha256': sha256(protocol_path()),
        'e15_audit_sha256': sha256(E15 / 'results/audit.json'),
        'e15_code_manifest_sha256': sha256(E15 / 'configs/code_manifest.json'),
        'roi_token_cache_sha256': protocol['input']['roi_cache_sha256'],
        'backbone_sha256': protocol['input']['backbone_sha256'] if 'backbone_sha256' in protocol['input'] else
                           read_json(E14 / 'results/audit.json')['upstream']['weights']['flexict']['sha256'],
        'backbone_path': str(protocol_backbone()),
        'updates': training['full_updates'] if fold is None else training['oof_updates'],
        'epochs': training['epochs'], 'effective_batch': training['effective_batch'],
        'microbatch': training['microbatch'], 'optimizer': training['optimizer'],
        'backbone_lr': training['backbone_lr'], 'head_lr': training['head_lr'],
        'weight_decay': training['weight_decay'], 'gradient_clip': training['gradient_clip'],
        'scheduler': training['scheduler'], 'precision': training['precision'], 'threshold': 0.5,
        'group_design': protocol['groups'][group],
    }


def protocol_path():
    from e18_settings import PROTOCOL
    return PROTOCOL


def protocol_path_folds():
    return __import__('pathlib').Path(verify_protocol()['oof']['fold_source'])


def protocol_backbone():
    from e18_settings import FLEXICT
    return FLEXICT


def save_payload(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fdatasync(stream.fileno())
    temporary.replace(path)


def verify_source_lock():
    manifest = read_json(RESULTS / 'source_manifest.json')
    require(manifest['status'] == 'FROZEN', 'E18 source manifest is not frozen')
    for record in manifest['files']:
        path = __import__('pathlib').Path(record['path'])
        require(sha256(path) == record['sha256'], f'E18 source changed after freeze: {path}')
    return sha256(RESULTS / 'source_manifest.json')


def fit_model(group, seed, ppu, fold=None):
    verify_protocol()
    source_manifest_sha = verify_source_lock()
    require(group in GROUPS and seed in SEEDS and ppu in (0, 1), 'task is outside the frozen plan')
    fit, held = cohort(fold)
    config = config_for(group, seed, ppu, fold, fit, held)
    output = run_dir(group, seed, fold)
    output.mkdir(parents=True, exist_ok=True)
    config_path, best, recovery = output / 'config.json', output / 'best.pt', output / 'recovery.pt'
    if config_path.exists():
        require(read_json(config_path) == config, 'formal resume configuration differs')
    else:
        atomic_json(config_path, config)

    torch_runtime()
    device = torch.device('cuda:0')
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'one BF16 PPU is required')
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = ARME(group, pretrained=True).to(device)
    init_hash = global_state_sha256(model)
    preflight = read_json(RESULTS / 'model_preflight.json')
    expected_init = preflight['initialization'][str(seed)]['global_sha256']
    require(preflight.get('source_manifest_sha256') == source_manifest_sha,
            'model preflight and formal training source manifests differ')
    require(init_hash == expected_init, 'same-seed E10 global initialization differs from preflight')
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': config['backbone_lr']},
        {'params': [parameter for name, parameter in model.named_parameters()
                    if not name.startswith('backbone.')], 'lr': config['head_lr']},
    ], weight_decay=config['weight_decay'])
    stage = {
        'status': 'RUNNING', 'step': 0, 'epoch': 0, 'sample_presentations': 0,
        'initial_global_sha256': init_hash, 'source_manifest_sha256': source_manifest_sha,
        'peak_allocated': 0, 'peak_reserved': 0, 'peak_cgroup_bytes': 0,
        'loss_sum': 0.0, 'final_bce_sum': 0.0, 'global_bce_sum': 0.0,
        'grad_max': 0.0, 'epochs': [], 'epoch_loss_sum': 0.0,
        'started': now(), 'prior_seconds': 0.0, 'resumes': [],
        'attention_gradient_norms': {},
    }
    start = time.monotonic()
    if recovery.exists():
        payload = torch.load(recovery, map_location='cpu', weights_only=True, mmap=True)
        require(payload['config'] == config, 'recovery payload configuration differs')
        model.load_state_dict(payload['model'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        stage = payload['stage']
        stage['prior_seconds'] = stage.get('seconds', 0.0)
        stage['resumes'] = [*stage.get('resumes', []), {'step': stage['step'], 'at': now()}]
        torch.set_rng_state(payload['cpu_rng'])
        torch.cuda.set_rng_state(payload['device_rng'], device)
        del payload

    training = verify_protocol()['training']
    batch, micro = training['effective_batch'], training['microbatch']
    updates_per_epoch = math.ceil(len(fit) / batch)
    total_steps = config['updates']

    def progress(status='RUNNING'):
        stage['seconds'] = stage.get('prior_seconds', 0.0) + time.monotonic() - start
        memory = cgroup_memory()
        stage['peak_cgroup_bytes'] = max(stage['peak_cgroup_bytes'], memory['current'])
        atomic_json(output / 'progress.json', {
            'status': status, 'step': stage['step'], 'epoch': stage['epoch'], 'budget': total_steps,
            'group': group, 'seed': seed, 'fold': fold, 'ppu': ppu,
            'seconds': stage['seconds'], 'at': now(), 'cgroup_memory': memory,
        })

    def recovery_save():
        progress('PARTIAL')
        save_payload(recovery, {
            'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'stage': stage, 'cpu_rng': torch.get_rng_state(),
            'device_rng': torch.cuda.get_rng_state(device),
        })

    progress()
    for epoch in range(stage['step'] // updates_per_epoch + 1, training['epochs'] + 1):
        model.train()
        order, order_seed = epoch_order(len(fit), epoch, seed, batch)
        start_position = (stage['step'] % updates_per_epoch) * batch
        for position in range(start_position, len(order), batch):
            if STOP:
                recovery_save()
                return 75
            indices = order[position:position + batch]
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            final_loss_value = 0.0
            global_loss_value = 0.0
            for offset in range(0, batch, micro):
                selected = indices[offset:offset + micro]
                augmentation_seeds = [order_seed + index for index in selected]
                flips = [flip_axes(value) for value in augmentation_seeds]
                release = cgroup_memory()['current'] >= 105 * GIB
                raw = [raw_pair(fit[index], release=release) for index in selected]
                prepared = [case_input(fit[index], device, seed=aug_seed, flips=axis,
                                       raw=raw_pair_value)
                            for index, aug_seed, axis, raw_pair_value
                            in zip(selected, augmentation_seeds, flips, raw, strict=True)]
                images, weights = (torch.stack(values) for values in zip(*prepared, strict=True))
                labels = torch.tensor([fit[index]['row']['label'] for index in selected],
                                      dtype=torch.float32, device=device)
                with amp(device):
                    pair = model.encode_pair(images[:, 0], images[:, 1], images[:, 2])
                    final, global_logit, _, _ = model.logits(
                        pair, weights, local_seed=seed + (stage['step'] + 1) * 29 + offset,
                        return_details=True)
                final_loss = F.binary_cross_entropy_with_logits(final, labels, reduction='sum') / batch
                global_loss = F.binary_cross_entropy_with_logits(global_logit, labels, reduction='sum') / batch
                if config['global_supervision']:
                    loss = (final_loss + config['lambda_global'] * global_loss) / (1 + config['lambda_global'])
                else:
                    loss = final_loss
                if stage['step'] >= 1 and stage['step'] < 5 and offset == 0:
                    attention_parameters = [
                        (name, parameter) for name, parameter in model.named_parameters()
                        if any(token in name for token in ('attention_v.0.weight', 'attention_weights.weight'))
                    ]
                    if attention_parameters:
                        gradients = torch.autograd.grad(loss, [p for _, p in attention_parameters],
                                                        retain_graph=True, allow_unused=True)
                        stage['attention_gradient_norms'][f'step{stage["step"] + 1}'] = {
                            name: (float(gradient.float().norm()) if gradient is not None else None)
                            for (name, _), gradient in zip(attention_parameters, gradients, strict=True)
                        }
                loss.backward()
                total_loss += float(loss.detach())
                final_loss_value += float(final_loss.detach())
                global_loss_value += float(global_loss.detach())

            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            require(np.isfinite([total_loss, final_loss_value, global_loss_value, float(gradient)]).all(),
                    'nonfinite formal training metric')
            stage['step'] += 1
            stage['epoch'] = epoch
            stage['sample_presentations'] += batch
            stage['loss_sum'] += total_loss
            stage['final_bce_sum'] += final_loss_value
            stage['global_bce_sum'] += global_loss_value
            stage['epoch_loss_sum'] += total_loss
            stage['grad_max'] = max(stage['grad_max'], float(gradient))
            stage['peak_allocated'] = max(stage['peak_allocated'], torch.cuda.max_memory_allocated(device))
            stage['peak_reserved'] = max(stage['peak_reserved'], torch.cuda.max_memory_reserved(device))
            if stage['step'] % 20 == 0:
                progress()
            if stage['step'] in (200, 400) and stage['step'] < total_steps:
                recovery_save()
            if position + batch == len(order):
                stage['epochs'].append({
                    'epoch': epoch, 'step': stage['step'], 'presentations': len(order),
                    'mean_loss': stage['epoch_loss_sum'] / updates_per_epoch,
                })
                stage['epoch_loss_sum'] = 0.0
        if STOP:
            recovery_save()
            return 75

    require(stage['step'] == total_steps and stage['sample_presentations'] == total_steps * batch,
            'fixed formal update budget was not completed')
    require(all(value.dtype == torch.float32 for slots in optimizer.state.values()
                for value in slots.values() if isinstance(value, torch.Tensor)),
            'optimizer state is not FP32')
    require(model.backbone.cls_token.grad is not None
            and torch.isfinite(model.backbone.cls_token.grad).all()
            and float(model.backbone.cls_token.grad.norm()) > 0,
            'shared official backbone did not receive a finite gradient')
    model.eval()
    held_rows_before = predict(model, held, device, release=cgroup_memory()['current'] >= 105 * GIB)
    save_payload(best, {'model': model.state_dict(), 'config': config, 'step': total_steps})
    weight_sha = sha256(best)
    (output / 'best.sha256').write_text(f'{weight_sha}  best.pt\n', encoding='utf-8')
    del optimizer, model
    torch.cuda.empty_cache()
    reloaded, _ = load_model(group, seed, device, fold, expected_sha=weight_sha)
    replay_rows = predict(reloaded, held, device, release=cgroup_memory()['current'] >= 105 * GIB)
    require(held_rows_before == replay_rows, 'strict post-save replay differs from in-memory output')
    split = 'val' if fold is None else 'held'
    from e18_settings import atomic_json as write_json
    import csv
    prediction_path = output / f'{split}_predictions.csv'
    with prediction_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(replay_rows[0]))
        writer.writeheader()
        writer.writerows(replay_rows)
    from sklearn.metrics import roc_auc_score
    labels = np.asarray([row['label'] for row in replay_rows])
    probabilities = np.asarray([row['probability'] for row in replay_rows], dtype=np.float64)
    predictions = probabilities >= 0.5
    positives, negatives = labels == 1, labels == 0
    tp = int(np.sum(predictions & positives)); tn = int(np.sum(~predictions & negatives))
    fp = int(np.sum(predictions & negatives)); fn = int(np.sum(~predictions & positives))
    p_clip = np.clip(probabilities, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    metric = {
        'n': len(labels), 'auroc': float(roc_auc_score(labels, probabilities)),
        'acc': float((tp + tn) / len(labels)), 'sen': float(tp / positives.sum()),
        'spe': float(tn / negatives.sum()),
        'ba': float((tp / positives.sum() + tn / negatives.sum()) / 2),
        'f1': float(2 * tp / max(2 * tp + fp + fn, 1)),
        'brier': float(np.mean(np.square(probabilities - labels))),
        'logloss': float(-np.mean(labels * np.log(p_clip) + (1-labels) * np.log1p(-p_clip))),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'threshold': 0.5,
    }
    write_json(output / f'{split}_metrics.json', {'status': 'COMPLETE', 'metrics': metric,
        'fixed_final_step': total_steps, 'weight_sha256': weight_sha,
        'predictions_sha256': sha256(prediction_path)})
    verification = {
        'status': 'PASS', 'weight_sha256': weight_sha,
        'config_sha256': sha256(config_path), 'strict_load': True,
        'step': total_steps, 'reloaded_n': len(replay_rows),
        'max_abs_logit_difference': 0.0, 'predictions_sha256': sha256(prediction_path),
    }
    write_json(output / 'checkpoint_verification.json', verification)
    stage.update(status='COMPLETE', completed=now(), seconds=stage.get('prior_seconds', 0.0) + time.monotonic() - start,
                 weight_sha256=weight_sha, training_config_sha256=sha256(config_path),
                 fixed_metrics=metric, n_unique_train=len(fit), held_n=len(held),
                 source_manifest_sha256=source_manifest_sha)
    write_json(output / 'training.json', stage)
    recovery.unlink(missing_ok=True)
    progress('COMPLETE')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--ppu', type=int, choices=(0, 1), required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    arguments = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    raise SystemExit(fit_model(arguments.group, arguments.seed, arguments.ppu, arguments.fold))

