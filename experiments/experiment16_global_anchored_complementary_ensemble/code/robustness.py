"""Run the frozen E14 acquisition perturbations on every matched OOF member."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
E10 = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E14 = ROOT / 'experiments/experiment14_residual_aorta_deltafusion'
E15 = ROOT / 'experiments/experiment15_global_preserved_aortic_learning'
STRESSORS = ('clean', 'thickness', 'blur', 'noise_gain')
SEEDS = (503, 1208, 2026)


def image_effects(pair, rng, source_spacing_z, stress=None):
    """Exact E13/E14 fixed physical perturbations, kept inline for E10 inputs."""
    thickness_selected = stress == 'thickness'
    if thickness_selected and pair.shape[2] > 2:
        spacing_mm = max(3.5, float(source_spacing_z) * 1.2)
        depth = max(2, round(pair.shape[2] * 1.5 / spacing_mm))
        original = pair.shape[2:]
        pair = F.avg_pool3d(F.pad(pair, (0, 0, 0, 0, 1, 1), mode='replicate'), (3, 1, 1), stride=1)
        pair = F.interpolate(pair, size=(depth, *original[1:]), mode='trilinear', align_corners=False)
        pair = F.interpolate(pair, size=original, mode='trilinear', align_corners=False)
    if stress == 'blur' and min(pair.shape[2:]) > 2:
        blurred = F.avg_pool3d(F.pad(pair, (1, 1, 1, 1, 1, 1), mode='replicate'), 3, stride=1)
        pair = torch.lerp(pair, blurred, .35)
    if stress == 'noise_gain':
        pair = pair * 1.07 + 45.
        generator = torch.Generator(device=pair.device).manual_seed(int(rng.integers(2**31)))
        correlated = torch.randn(pair[:, :1].shape, device=pair.device, generator=generator)
        independent = torch.randn(pair.shape, device=pair.device, generator=generator)
        pair = pair + 22. * (.8 * correlated + .6 * independent)
    return pair


def e10_stress_input(n, s, bounds, device, spacing_z, stress, index):
    selected = tuple(slice(int(a), int(b)) for a, b in bounds)
    valid = np.stack((np.asarray(n[selected]), np.asarray(s[selected])))
    pair = torch.from_numpy(valid).unsqueeze(0).to(device=device, dtype=torch.float32)
    if stress != 'clean':
        rng = np.random.default_rng(942801 + index)
        rng.random(2)
        pair = image_effects(pair, rng, spacing_z, stress)
    ncct, scta = pair[0].unbind(0)
    delta = ((scta - ncct) / 2000.).clamp(-2., 2.)
    padded = []
    for hu, high in ((ncct, 1000.), (scta, 3000.)):
        clipped = hu.clamp(-1000., high)
        std, mean = torch.std_mean(clipped, correction=0)
        normal = (clipped - mean) / std.clamp_min(1e-6)
        normal = F.pad(normal, tuple(v for (start, end), size in reversed(list(zip(bounds, (224, 160, 160))))
                       for v in (int(start), int(size - end))), value=float(normal.amin().detach()))
        padded.append(normal)
    delta = F.pad(delta, tuple(v for (start, end), size in reversed(list(zip(bounds, (224, 160, 160))))
                    for v in (int(start), int(size - end))), value=0.)
    return torch.stack((*padded, delta)).unsqueeze(1)


def write(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def load_e10_modules():
    sys.path[:0] = [str(E10 / 'code/classifier'), str(ROOT / 'experiments/experiment07_safe_recovery_innovation/code'), str(ROOT / 'experiments/experiment07_safe_recovery_innovation/vendor/flexict')]
    import train_classifier as trainer
    return trainer


def run_system_c():
    trainer = load_e10_modules()
    folds = json.loads((E16 / 'configs/folds.json').read_text())['folds']
    signature = trainer.lineage('V5', trainer.sha256(trainer.G1), trainer.sha256(trainer.REFINERS['V5']))
    device = torch.device('cuda:0'); trainer.torch_runtime()
    records = []
    for fold_spec in folds:
        fold = fold_spec['fold']; held_ids = fold_spec['held_ids']
        all_samples = trainer.samples('train', 'V5', signature)
        lookup = {sample[0]['id']: sample for sample in all_samples}
        held = [lookup[case] for case in held_ids]
        for seed in SEEDS:
            path = E16 / 'runs/G1/OOF' / f'fold{fold}' / f'seed{seed}' / 'best.pt'
            model, _ = trainer.load_local(path, device, signature)
            model.eval()
            with torch.inference_mode():
                for stress in STRESSORS:
                    for index, sample in enumerate(held):
                        _, n_path, s_path, bounds, spacing_z = sample
                        n = np.load(n_path, mmap_mode='r', allow_pickle=False)
                        s = np.load(s_path, mmap_mode='r', allow_pickle=False)
                        inp = e10_stress_input(n, s, bounds, device, spacing_z,
                                                None if stress == 'clean' else stress, index)
                        with trainer.amp(device):
                            logit = model(*(value[None] for value in inp)).float().item()
                        p = float(1. / (1. + np.exp(-np.float64(logit))))
                        row = sample[0]
                        records.append({'source':'system_c','group':'G1','fold':fold,'seed':seed,'stress':stress,
                                        'case_id':row['id'],'label':int(row['label']),'probability':p})
                        del n, s, inp
            del model; torch.cuda.empty_cache()
    write(E16 / 'runs/ensembles/stress_system_c.csv', records)
    return records


def import_stack(root: Path):
    # E14/E15 modules use short absolute imports.  Each mode runs in its own process,
    # so the corresponding code directory can safely be first on sys.path.
    sys.path.insert(0, str(root / 'code'))
    data = __import__('data'); prediction = __import__('prediction')
    return data, prediction


def run_local(mode):
    root = E15 if mode == 'e15' else E14
    data, prediction = import_stack(root)
    device = torch.device('cuda:0'); prediction.torch_runtime()
    groups = ('G1', 'G3') if mode == 'e15' else ('G4',)
    records = []
    for fold in range(1, 6):
        _, held = data.cohort(fold)
        for group in groups:
            for seed in (503, 1208):
                path = root / 'runs/OOF' / f'fold{fold}' / group / f'seed{seed}' / 'best.pt'
                if mode == 'e15':
                    model, _ = prediction.load_model(group, seed, device, fold=fold)
                else:
                    model, _ = prediction.checkpoint(path, device)
                with torch.inference_mode():
                    for stress in STRESSORS:
                        if mode == 'e15':
                            rows = []
                            for index, sample in enumerate(held):
                                inp, weights = data.case_input(sample, device,
                                    seed=None if stress == 'clean' else 942801 + index,
                                    flips=(), stress=None if stress == 'clean' else stress, release=True)
                                with prediction.amp(device):
                                    encoded = model.encode_pair(*[value[None] for value in inp])
                                    evidence = model.pool_evidence(encoded, weights[None])
                                    logit = model.logits(evidence, dropout=False)[0].float().item()
                                rows.append({'case_id':sample['case_id'],'label':sample['row']['label'],
                                             'probability':float(1/(1+np.exp(-np.float64(logit))))})
                        else:
                            rows = prediction.predict(model, held, device,
                                stress=None if stress == 'clean' else stress, detail=False, release=True)
                        for row in rows:
                            records.append({'source':mode,'group':group,'fold':fold,'seed':seed,'stress':stress,
                                            'case_id':row['case_id'],'label':int(row['label']),'probability':float(row['probability'])})
                del model; torch.cuda.empty_cache()
    write(E16 / f'runs/ensembles/stress_{mode}.csv', records)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=('system_c','e15','e14'), required=True)
    args = parser.parse_args()
    records = run_system_c() if args.source == 'system_c' else run_local(args.source)
    print(json.dumps({'status':'COMPLETE','source':args.source,'records':len(records),
                      'path':str((E16/f'runs/ensembles/stress_{args.source}.csv').resolve())},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
