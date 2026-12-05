"""Independently reload every 600-step seed and evaluate the authorized cohorts."""
from __future__ import annotations

import argparse
import csv
import signal

import numpy as np
import torch
from torch.nn import functional as F

from audit import OLD_EVAL
from data import case_input, raw_teacher, release_caches, samples
from prediction import amp, checkpoint_model, measure, predict, torch_runtime
from settings import PROTOCOL, ROOT, atomic_csv, atomic_json, drop, read_json, sha256

STRESSES = ('thickness', 'blur', 'noise_gain')
GROUPS = tuple(f'G{i}' for i in range(1, 7))
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def ready(group, seed):
    folder = ROOT / f'runs/{group}/seed{seed}'
    file = folder / 'training.json'
    return folder if file.is_file() and read_json(file)['status'] == 'COMPLETE' else None


def load_seed(group, seed, device):
    folder = ready(group, seed)
    if folder is None:
        raise ValueError(f'formal {group}/{seed} unavailable')
    state = read_json(folder / 'training.json')
    model, config = checkpoint_model(folder / 'best.pt', device, state['weight_sha256'])
    if (state['step'], state['epoch'], state['n_unique_train']) != (600, 15, 158):
        raise ValueError('checkpoint used outside the protocol training budget')
    if (config != read_json(folder / 'config.json') or config['group'] != group
            or config['seed'] != seed or config['source_protocol_sha256'] != sha256(PROTOCOL)
            or (folder / 'best.sha256').read_text().split()[0] != state['weight_sha256']):
        raise ValueError(f'checkpoint and independently verified training config differ for {group}/{seed}')
    return folder, model, state


def check_recovery(folder, model, device, config):
    recovery = folder / 'latest.pt'
    if not recovery.is_file():
        existing = folder / 'checkpoint_verification.json'
        if existing.is_file():
            return read_json(existing)['recovery_checkpoint']
        raise ValueError(f'missing unverified recovery checkpoint for {folder}')
    state = torch.load(recovery, map_location='cpu', mmap=True, weights_only=True)
    step = state['stage']['step']
    if state['config'] != config or step != 400 or state['stage']['epoch'] != 10:
        raise ValueError('recovery checkpoint metadata is inconsistent')
    saved = state['optimizer']
    adam = torch.optim.AdamW([
        {'params': model.backbone.parameters()},
        {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')]},
    ])
    adam.load_state_dict(saved)
    restored = adam.state_dict()
    if (restored['param_groups'] != saved['param_groups'] or set(restored['state']) != set(saved['state'])
            or not all(int(v['step']) == step for v in restored['state'].values())):
        raise ValueError('AdamW step or parameter grouping was not restored')
    for key, value in restored['state'].items():
        for field in ('exp_avg', 'exp_avg_sq'):
            before = saved['state'][key][field].flatten()
            after = value[field].flatten()
            selection = slice(None, None, max(1, before.numel() // 16))
            if not torch.equal(before[selection], after[selection].cpu()):
                raise ValueError('sampled AdamW moments did not round-trip exactly')
    cpu_rng = torch.get_rng_state()
    ppu_rng = torch.cuda.get_rng_state(device)
    torch.set_rng_state(state['cpu_rng'])
    torch.cuda.set_rng_state(state['ppu_rng'], device)
    if (not torch.equal(torch.get_rng_state(), state['cpu_rng'])
            or not torch.equal(torch.cuda.get_rng_state(device), state['ppu_rng'])):
        raise ValueError('recovery RNG round-trip differs')
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(ppu_rng, device)
    result = {'status': 'PASS', 'step': step, 'epoch': state['stage']['epoch'],
              'optimizer_slots_verified': len(restored['state']),
              'sampled_moments_bitwise_equal': True, 'cpu_and_ppu_rng_exact_roundtrip': True}
    del state, saved, restored, value, before, after, adam
    drop(recovery)
    return result


def val_check(folder, model, state, dataset, device):
    predictions = predict(model, dataset, device, masks=True)
    clean = predictions.pop('full')
    with (folder / 'val_predictions.csv').open(newline='') as stream:
        original = list(csv.DictReader(stream))
    if len(original) != len(clean) or any((a['case_id'], int(a['label'])) !=
                                          (b['case_id'], b['label']) for a, b in zip(original, clean)):
        raise ValueError('independent validation case identity differs')
    logit_error = max(abs(float(a['logit']) - b['logit']) for a, b in zip(original, clean))
    max_error = max(abs(float(a['probability']) - b['probability']) for a, b in zip(original, clean))
    if logit_error > 1e-5 or max_error > 1e-6:
        raise ValueError(f'independent checkpoint probabilities differ: {max_error:g}')
    outcomes = {f'mask_{k}': v for k, v in predictions.items()}
    for stress in STRESSES:
        if STOP:
            return
        outcomes[f'stress_{stress}'] = predict(model, dataset, device, stress=stress)['full']
    supports = []
    for i, row in enumerate(clean):
        supports.append({**row, **{name: values[i]['probability'] for name, values in outcomes.items()}})
    atomic_csv(folder / 'val_mechanism_predictions.csv', supports)
    recovery = check_recovery(folder, model, device, read_json(folder / 'config.json'))
    atomic_json(folder / 'checkpoint_verification.json', {'status': 'PASS', 'strict_state_load': True,
                'checkpoint_sha256': state['weight_sha256'], 'n_val_reproduced': len(clean),
                'max_probability_error': max_error, 'max_logit_error': logit_error,
                'bitwise_probabilities': max_error == 0.,
                'actual_layout': model.observed, 'checkpoint': str(folder / 'best.pt'),
                'recovery_checkpoint': recovery})


@torch.inference_mode()
def teacher_mechanism(seed, device):
    if ready('Teacher', seed) is None:
        return
    folder, teacher, state = load_seed('Teacher', seed, device)
    recovery = check_recovery(folder, teacher, device, read_json(folder / 'config.json'))
    atomic_json(folder / 'checkpoint_verification.json', {'status': 'PASS', 'strict_state_load': True,
                'checkpoint_sha256': state['weight_sha256'], 'scope': 'Train158',
                'recovery_checkpoint': recovery})
    if ready('G5', seed) is None or ready('G4', seed) is None:
        return
    groups = {g: load_seed(g, seed, device)[1] for g in ('G4', 'G5', 'G6') if ready(g, seed)}
    dataset = samples('train')
    real = raw_teacher(dataset)
    sums = {g: np.empty(len(dataset), dtype=np.float64) for g in groups}
    for i, (sample, cta) in enumerate(zip(dataset, real)):
        if STOP:
            return
        cta_tensor, weights = case_input(sample, device, raw=cta)
        inputs, _ = case_input(sample, device)
        with amp(device):
            _, teacher_roi = teacher.roi(cta_tensor, weights[None])
            for group, model in groups.items():
                evidence = model.encode_pair(inputs[0:1], inputs[1:2], weights[None])
                sums[group][i] = F.cosine_similarity(evidence[2].float(), teacher_roi.float()).item()
    report = {}
    for key, values in sums.items():
        delta = values - sums['G4']
        report[key] = {'mean_cosine': float(values.mean()), 'median_cosine': float(np.median(values)),
                       'mean_cosine_gain_vs_G4': float(delta.mean()),
                       'fraction_increased_vs_G4': float((delta > 0).mean())}
    atomic_json(ROOT / f'results/teacher_mechanism_seed{seed}.json', {
        'status': 'COMPLETE', 'split': 'Train158', 'n': len(dataset), 'seed': seed,
        'definition': 'cosine between student clean V5 sCTA aorta pooled token and matched frozen teacher real CTA aorta token',
        'interpretation': 'training-cohort mechanism measurement', 'groups': report})
    release_caches(dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('val', 'historical'))
    parser.add_argument('--seed', type=int, required=True, choices=(503, 1208))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch_runtime()
    device = torch.device('cuda:0')
    historical = args.stage == 'historical'
    sealed = read_json(OLD_EVAL) if historical else None
    if historical and sealed['protocol_sha256'] != sha256(PROTOCOL):
        raise ValueError('historical protocol was changed after selection freeze')
    dataset = samples('test' if historical else 'val')
    for group in GROUPS:
        if STOP:
            return 75
        if ready(group, args.seed) is None:
            continue
        folder, model, state = load_seed(group, args.seed, device)
        if historical:
            tag = f'{group}/seed{args.seed}'
            if sealed['evaluable_seeds'].get(tag) != state['weight_sha256']:
                raise ValueError(f'checkpoint changed since historical freeze for {tag}')
            if (folder / 'old_test_metrics.json').is_file():
                published = read_json(folder / 'old_test_metrics.json')
                if (published['weight_sha256'] != state['weight_sha256'] or
                        published['historical_freeze_sha256'] != sha256(OLD_EVAL) or
                        published['predictions_sha256'] != sha256(folder / 'old_test_predictions.csv')):
                    raise ValueError(f'existing historical evaluation differs for {tag}')
            else:
                rows = predict(model, dataset, device)['full']
                result_file = folder / 'old_test_predictions.csv'
                atomic_csv(result_file, rows)
                atomic_json(folder / 'old_test_metrics.json', {'status': 'COMPLETE', 'metrics': measure(rows),
                            'step': 600, 'weight_sha256': state['weight_sha256'],
                            'predictions_sha256': sha256(result_file), 'historical_freeze_sha256': sha256(OLD_EVAL)})
        else:
            val_check(folder, model, state, dataset, device)
        print(args.stage, group, args.seed, 'finished' if not STOP else 'stopped', flush=True)
        del model
    release_caches(dataset)
    if not historical and not STOP:
        teacher_mechanism(args.seed, device)
    return 75 if STOP else 0


if __name__ == '__main__':
    raise SystemExit(main())
