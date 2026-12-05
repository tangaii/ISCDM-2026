"""Verify the completed seed1208 training and strictly restore its checkpoints."""
from __future__ import annotations

import csv
import hashlib
import io
import os

import numpy as np
import torch

from common import E11, ROOT, atomic_json, read_json, torch_runtime
from diagnosis import build_model, calculate, load_model, load_samples, predict
from runtime import identity, sha256


RUN = ROOT / 'runs/G2-E/seed1208'


def verify_resume(config, training, device):
    checkpoint = RUN / 'latest.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if (state['signature'] != config or state['stage']['step'] != 800
            or state['stage']['epoch'] != 21 or state['stage']['position'] != 0
            or state['stage']['history'] != training['history'] or state['stage']['best'] != training['best']):
        raise ValueError('latest.pt does not contain the completed 800-update training state')
    model = build_model('G2-E', False)
    model.load_state_dict(state['model'], strict=True, assign=True)
    optimizer = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': 8e-6},
                                   {'params': model.head.parameters(), 'lr': 2e-4}], weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    if scheduler.last_epoch != 800 or len(optimizer.state) == 0:
        raise ValueError('resume failed to restore the optimizer and scheduler')
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['device_rng'], device)
    numpy_state = state['numpy_rng']
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    return {**identity(checkpoint, sha256(checkpoint)), 'step': 800, 'scheduler_epoch': scheduler.last_epoch,
            'optimizer_state_entries': len(optimizer.state), 'rng_restored': True}


def verify_best(config, training, device):
    path = RUN / 'best.pt'
    checkpoint = identity(path, sha256(path))
    test_metrics = read_json(RUN / 'test_metrics.json')
    if checkpoint != test_metrics['checkpoint']:
        raise ValueError('best.pt differs from the checkpoint used for the complete test predictions')
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if saved['best'] != training['best']:
        raise ValueError('best.pt metadata differs from training selection')
    del saved
    model, _ = load_model(path, device, expected=config)
    rows = predict(model, load_samples('val', ()), (), device)['NCCT']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    digest = hashlib.sha256(stream.getvalue().encode('utf-8')).hexdigest()
    val = RUN / 'val_NCCT.csv'
    if len(rows) != 40 or digest != sha256(val) or calculate(rows) != training['best']['metrics']['NCCT']:
        raise ValueError('restored best.pt did not reproduce the formal Val40 predictions')
    test = RUN / 'test_NCCT.csv'
    test_restore = read_json(RUN / 'restore_consistency.json')
    if (not test_restore['byte_identical'] or test_restore['n_rows'] != 200
            or test_restore['before_sha256'] != test_restore['after_sha256']
            or test_restore['after_sha256'] != sha256(test)):
        raise ValueError('stored Test200 restore evidence does not match the retained predictions')
    return {'checkpoint': checkpoint, 'best_step': training['best']['steps'],
            'val': {**identity(val, digest), 'n': len(rows), 'byte_identical': True},
            'old_test': {**identity(test, test_restore['after_sha256']), 'n': 200, 'byte_identical': True}}


def main():
    torch_runtime()
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    config = read_json(RUN / 'config.json')
    seed503 = read_json(E11 / 'runs/G2-E/seed503/config.json')
    if config != {**seed503, 'seed': 1208}:
        raise ValueError('G2-E training settings differ between seeds')
    training = read_json(RUN / 'training.json')
    if (training['status'] != 'COMPLETE' or training['step'] != 800 or training['fit_n'] != 158
            or [row['step'] for row in training['history'] if 'validation' in row] != [200, 400, 600, 800]):
        raise ValueError('training or validation budgets were incomplete')
    resume = verify_resume(config, training, device)
    restored = verify_best(config, training, device)
    atomic_json(RUN / 'training_verification.json', {
        'status': 'COMPLETE', 'physical_ppu': os.environ['PPU_DEVICE'], 'device': str(device),
        'matches_seed503_except_seed': True, 'epochs': 20, 'steps': 800, 'resume': resume, 'best': restored,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
    })
    print(f'Verified full resume state and exact Val40/Test200 best checkpoint predictions ({restored["best_step"]}).')


if __name__ == '__main__':
    main()
