"""Train one fixed-budget, fold-matched System C reconstruction member."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

import torch


ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
E10 = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E14 = ROOT / 'experiments/experiment14_residual_aorta_deltafusion'
sys.path[:0] = [str(E10 / 'code/classifier'), str(ROOT / 'experiments/experiment07_safe_recovery_innovation/code'),
                str(ROOT / 'experiments/experiment07_safe_recovery_innovation/vendor/flexict')]

trainer = importlib.import_module('train_classifier')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows_by_id(rows):
    result = {row['id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate patient in audited Train158 cohort')
    return result


def execute(fold_number: int, seed: int) -> None:
    folds_path = E16 / 'configs/folds.json'
    folds_spec = read_json(folds_path)
    fold = folds_spec['folds'][fold_number - 1]
    if fold['fold'] != fold_number:
        raise ValueError('fold order differs from frozen source')
    all_rows = trainer.cases('train')
    lookup = rows_by_id(all_rows)
    fit_ids, held_ids = fold['train_ids'], fold['held_ids']
    if set(fit_ids) & set(held_ids) or set(fit_ids) | set(held_ids) != set(lookup):
        raise ValueError('fold patient IDs do not exactly partition Train158')

    original_samples = trainer.samples

    def fold_samples(split, variant, signature):
        if split != 'train':
            return []
        selected = set(fit_ids)
        result = [sample for sample in original_samples(split, variant, signature)
                  if sample[0]['id'] in selected]
        if {sample[0]['id'] for sample in result} != selected:
            raise ValueError(f'not all frozen fold cache pairs exist for fold {fold_number}')
        return result

    trainer.samples = fold_samples
    trainer.VALIDATE = ()
    trainer.STOP_TRAIN_AT = float('inf')

    epochs = {503: 15, 1208: 20, 2026: 10}[seed]
    expected_steps = epochs * math.ceil(len(fit_ids) / 4)
    output = E16 / 'runs/G1/OOF' / f'fold{fold_number}' / f'seed{seed}'
    output.mkdir(parents=True, exist_ok=True)
    complete_path = output / 'training.json'
    weight_path = output / 'best.pt'
    held_path = output / 'held_predictions.csv'

    if complete_path.is_file() and weight_path.is_file() and held_path.is_file():
        existing = read_json(complete_path)
        if (existing.get('status') == 'COMPLETE' and existing.get('steps') == expected_steps
                and existing.get('weight_sha256') == digest(weight_path)
                and existing.get('held_predictions_sha256') == digest(held_path)):
            return

    signature = trainer.lineage(
        'V5', trainer.sha256(trainer.G1), trainer.sha256(trainer.REFINERS['V5']))
    signature_digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    fit_hash = hashlib.sha256(json.dumps(fit_ids, separators=(',', ':')).encode()).hexdigest()
    held_hash = hashlib.sha256(json.dumps(held_ids, separators=(',', ':')).encode()).hexdigest()
    saved_atomic_json = trainer.atomic_json

    def write_fold_configuration(path, config):
        if path.name == 'config.json':
            config['training_cohort'] = f'Train158_outer_train_fold{fold_number}'
            config['fold'] = fold_number
            config['folds_sha256'] = digest(folds_path)
            config['fit_case_ids_sha256'] = fit_hash
            config['held_case_ids_sha256'] = held_hash
            config['step_rule'] = 'fixed_final_epoch_no_outer_held_selection'
            config['actual_tail_batch'] = 'variable_actual_size_no_padding_or_repeated_patients'
        saved_atomic_json(path, config)

    trainer.atomic_json = write_fold_configuration
    try:
        device = torch.device('cuda:0')
        trainer.torch_runtime()
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('task must see one BF16-capable PPU')
        args = argparse.Namespace(variant='V5', refiner=trainer.REFINERS['V5'], output_dir=output,
                                  device=str(device), microbatch=4, epochs=epochs,
                                  # The legacy trainer always evaluates its final epoch.  Passing
                                  # the existing Dev198 switch suppresses that validation branch
                                  # while the monkey-patched sample list still contains only the
                                  # outer-train patients.  The frozen fold signature is written
                                  # onto the resulting checkpoint below.
                                  dev198=True, checkpoint_steps=[], seed=seed)
        trainer.train(args, output, device, trainer.REFINERS['V5'], signature)
    finally:
        trainer.atomic_json = saved_atomic_json

    latest_path = output / 'latest.pt'
    if not latest_path.is_file():
        raise FileNotFoundError(f'missing fixed-final recovery checkpoint {latest_path}')
    latest = torch.load(latest_path, map_location='cpu', weights_only=False)
    config = read_json(output / 'config.json')
    latest['signature'] = config
    if latest['steps'] != expected_steps or config['fold'] != fold_number:
        raise ValueError(f'fixed final update count or fold signature differs: {latest["steps"]}')
    best = {'epoch': epochs, 'steps': expected_steps, 'fixed_final': True,
            'selection_source': 'none'}
    trainer.save_checkpoint(weight_path, {'signature': config, 'model': latest['model'], 'best': best})
    del latest
    (output / 'best.sha256').write_text(digest(weight_path) + '  best.pt\n', encoding='ascii')

    model, loaded_signature = trainer.load_local(weight_path, device, signature)
    held_samples = [sample for sample in original_samples('train', 'V5', signature)
                    if sample[0]['id'] in set(held_ids)]
    held_samples.sort(key=lambda sample: sample[0]['id'])
    if [sample[0]['id'] for sample in held_samples] != held_ids:
        raise ValueError('held-out patient order does not match frozen fold order')
    predictions = trainer.predict(model, held_samples, device)
    for row in predictions:
        row['fold'] = fold_number
        row['seed'] = seed
        row['member_scope'] = 'SYSTEM_C_RECIPE_MATCHED_OOF_RECONSTRUCTION'
    trainer.write_csv(held_path, predictions)
    metrics = trainer.calculate(predictions)
    weight_sha = digest(weight_path)
    held_sha = digest(held_path)
    training = read_json(complete_path)
    training.update({'status': 'COMPLETE', 'steps': expected_steps, 'epochs': epochs,
                     'best': best, 'weight_sha256': weight_sha,
                     'held_predictions_sha256': held_sha,
                     'held_metrics': metrics, 'fixed_final_checkpoint': True,
                     'validation_checkpoint_selection': False,
                     'outer_held_labels_used_for_training_or_selection': False,
                     'signature_sha256': signature_digest,
                     'finished': __import__('datetime').datetime.now().astimezone().isoformat()})
    atomic_json(complete_path, training)
    atomic_json(output / 'held_metrics.json', {'status': 'COMPLETE', 'metrics': metrics,
                'fold': fold_number, 'seed': seed, 'n': len(predictions),
                'held_case_ids_sha256': held_hash, 'weight_sha256': weight_sha,
                'predictions_sha256': held_sha, 'scope': 'classifier-level OOF with fixed V5 generator'})
    atomic_json(output / 'checkpoint_verification.json', {'status': 'PASS',
                'mode': 'independent strict reload followed by fold-held inference',
                'weight_path': str(weight_path.resolve()), 'weight_sha256': weight_sha,
                'config_sha256': digest(output / 'config.json'), 'signature_sha256': signature_digest,
                'loaded_lineage_matches': loaded_signature['lineage'] == signature,
                'step': expected_steps, 'fold': fold_number, 'seed': seed,
                'held_n': len(predictions), 'held_ids_sha256': held_hash,
                'held_predictions_sha256': held_sha})

    latest_path.unlink()
    torch.cuda.empty_cache()
    print(json.dumps({'event': 'COMPLETE', 'fold': fold_number, 'seed': seed,
                      'steps': expected_steps, 'weight_sha256': weight_sha,
                      'elapsed_seconds': training.get('seconds')}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--seed', type=int, choices=(503, 1208, 2026), required=True)
    args = parser.parse_args()
    execute(args.fold, args.seed)


if __name__ == '__main__':
    main()
