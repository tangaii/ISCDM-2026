"""Shared, checksum-bound four-flip targets from audited real-CTA Teachers."""
from __future__ import annotations

import argparse
from itertools import product

import torch

from audit import DEV
from data import cohort, crop_ctas, prepare_teacher
from model import Teacher
from prediction import amp, checkpoint, torch_runtime
from settings import (CACHE, PROTOCOL, SEEDS, atomic_json, check_ref, digest, drop,
                      now, read_json, require, run_dir, sha256)

FLIPS = tuple(tuple(axis for axis, active in zip((-1, -2), bits) if active)
              for bits in product((False, True), repeat=2))


def target_paths(seed, fold):
    base = CACHE / 'teacher_targets' / ('full' if fold is None else f'fold{fold}')
    return base / f'seed{seed}.pt', base / f'seed{seed}.json'


def source_identity(seed, fit, fold):
    audited = read_json(DEV)
    if fold is None:
        teacher = audited['teacher']['full_teachers'][str(seed)]
        weight = check_ref(teacher['weight'])
        config = check_ref(teacher['config'])
        return {'path': str(weight), 'sha256': teacher['weight']['sha256'],
                'config_sha256': teacher['config']['sha256'], 'step': 600, 'source': 'E13 Train158'}
    output = run_dir('Teacher', seed, fold)
    verification = read_json(output / 'checkpoint_verification.json')
    training = read_json(output / 'training.json')
    config = read_json(output / 'config.json')
    require(training['status'] == 'COMPLETE' and verification['status'] == 'PASS'
            and config['fold'] == fold and config['seed'] == seed and config['group'] == 'Teacher'
            and config['fit_case_ids_sha256'] == digest([s['case_id'] for s in fit]),
            'strict fold Teacher lineage differs')
    return {'path': str(output / 'best.pt'), 'sha256': training['weight_sha256'],
            'config_sha256': sha256(output / 'config.json'), 'step': config['updates'],
            'source': 'E14 official initialization outer-train only'}


def read_targets(seed, fit, fold):
    path, side = target_paths(seed, fold)
    manifest = read_json(side)
    require(manifest['status'] == 'COMPLETE' and manifest['seed'] == seed and manifest['fold'] == fold
            and manifest['ordered_fit_ids_sha256'] == digest([s['case_id'] for s in fit])
            and manifest['protocol_sha256'] == sha256(PROTOCOL)
            and manifest['teacher'] == source_identity(seed, fit, fold)
            and sha256(path) == manifest['sha256'], 'teacher target identity differs')
    packed = torch.load(path, map_location='cpu', weights_only=True)
    require(packed.shape == (len(fit), 4, 864) and packed.dtype == torch.float32
            and torch.isfinite(packed).all().item(), 'malformed Teacher targets')
    return packed, manifest


@torch.inference_mode()
def publish_targets(model, fit, raw, seed, fold, device):
    path, side = target_paths(seed, fold)
    teacher_source = source_identity(seed, fit, fold)
    if side.exists():
        return read_targets(seed, fit, fold)[1]
    require(model.training is False and not any(p.requires_grad for p in model.parameters()),
            'Teacher targets require frozen eval-mode weights')
    all_values = []
    for index, (sample, view) in enumerate(zip(fit, raw, strict=True)):
        prepared = [prepare_teacher(sample, view, device, flips=axes) for axes in FLIPS]
        a, w = (torch.stack(tensors) for tensors in zip(*prepared))
        with amp(device):
            _, roi = model.roi(a[:, 0], w)
        all_values.append(roi.float().cpu())
        if (index + 1) % 40 == 0:
            print(f'Teacher targets seed {seed} fold {fold} {index+1}/{len(fit)}', flush=True)
    packed = torch.stack(all_values)
    require(packed.shape == (len(fit), 4, 864) and torch.isfinite(packed).all().item()
            and all(p.grad is None for p in model.parameters()), 'Teacher target computation invalid')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.pt')
    torch.save(packed, temp)
    temp.replace(path)
    drop(path)
    result = {'status': 'COMPLETE', 'seed': seed, 'fold': fold, 'created': now(),
              'ordered_fit_ids_sha256': digest([s['case_id'] for s in fit]), 'n_unique': len(fit),
              'protocol_sha256': sha256(PROTOCOL), 'teacher': teacher_source,
              'sha256': sha256(path), 'flip_axes': FLIPS, 'target_shape': list(packed.shape),
              'teacher_eval_mode': True, 'teacher_parameters_frozen': True, 'teacher_has_gradients': False}
    atomic_json(side, result)
    return result


def full_targets(seed, device):
    fit, _ = cohort()
    path, side = target_paths(seed, None)
    if side.exists():
        read_targets(seed, fit, None)
        return
    audited = read_json(DEV)['teacher']['full_teachers'][str(seed)]
    checkpoint_path = check_ref(audited['weight'])
    settings = read_json(check_ref(audited['config']))
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    require(state['step'] == 600 and state['config'] == settings
            and settings['cohort'] == 'Train158' and settings['seed'] == seed,
            'E13 published Teacher payload differs')
    target = Teacher()
    target.load_state_dict(state['model'], strict=True)
    del state
    drop(checkpoint_path)
    target = target.to(device).eval().requires_grad_(False)
    # Process each original CTA at most once for the frozen full Teacher targets.
    from data import cta_proofs, read_cta
    proofs = cta_proofs()
    publish_targets(target, fit, (read_cta(s, proofs) for s in fit), seed, None, device)


def fold_targets(seed, fold, device):
    fit, _ = cohort(fold)
    path, side = target_paths(seed, fold)
    if side.exists():
        read_targets(seed, fit, fold)
        return
    target, _ = checkpoint(run_dir('Teacher', seed, fold) / 'best.pt', device)
    target.requires_grad_(False)
    publish_targets(target, fit, crop_ctas(fit), seed, fold, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', choices=SEEDS, type=int, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    args = parser.parse_args()
    torch_runtime()
    device = torch.device('cuda:0')
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'one scheduler-assigned BF16 PPU required')
    if args.fold is None:
        full_targets(args.seed, device)
    else:
        fold_targets(args.seed, args.fold, device)
