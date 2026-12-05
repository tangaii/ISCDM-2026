"""Exercise the frozen E11 inference and merge entry on two audited, cached cases."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

from scipy.special import expit
import torch


ROOT = Path(__file__).resolve().parents[1]
E11 = ROOT.parent / 'experiment11_v5_refinement_domain_robust_diagnosis'
E10 = ROOT.parent / 'experiment10_v5_cross_generator_joint_optimization'
sys.path.insert(0, str(E11 / 'code'))
import final_inference as entry
from runtime import atomic_json, identity, json_digest, read_json, sha256


def link(source, destination):
    if destination.is_symlink() and destination.resolve(strict=True) == source:
        return
    destination.symlink_to(source)


def prohibit_regeneration(*args, **kwargs):
    raise RuntimeError('cached acceptance requires the verified V5 artifact for every case')


def main():
    started = time.monotonic()
    directory = ROOT / 'runs/acceptance'
    cache = directory / 'verified_cache/images'
    inputs = directory / 'input'
    output = directory / 'output'
    for path in (cache, inputs):
        path.mkdir(parents=True, exist_ok=True)
    config = ROOT / 'configs/final_system.json'
    frozen = read_json(config)
    source_config = E11 / 'final_selection/system_C_v5_three_seed.json'
    if sha256(config) != sha256(source_config) or frozen['generator']['domain'] != 'V5':
        raise ValueError('acceptance was specified for the frozen System C configuration')
    generator = entry.Generator(frozen, frozen['weights'], torch.device('cuda:0'), cache.parent)
    descriptor = generator.descriptor('V5')
    probe = E11 / 'runs/G5/recommended'
    expected = {}
    for split, case in (('val', 'CT201707310619'), ('test', 'REPLACE_WITH_LOCAL_CASE_ID')):
        record = read_json(probe / 'case' / f'{case}.json')
        generation = record['generation']['V5']
        source = Path(record['source']['path'])
        image = Path(record['output'])
        if source.parent.parts[-2:] != (split, 'plain'):
            raise ValueError(f'acceptance case is outside the authorized cohort: {case}')
        if (record['config_sha256'] != sha256(config)
                or generation['generation'] != descriptor
                or generation['source'] != identity(source, sha256(source))
                or generation['output_sha256'] != sha256(image)):
            raise ValueError(f'frozen generation record changed: {case}')
        key = json_digest({'case_id': case, 'source': record['source'], 'generation': descriptor})
        target = cache / f'{key}.nii.gz'
        link(image, target)
        atomic_json(target.with_name(target.name + '.json'), generation)
        link(source, inputs / source.name)
        expected_csv = E10 / 'results/G2_V5_ensemble' / f'{split}_predictions.csv'
        with expected_csv.open(newline='', encoding='utf-8-sig') as stream:
            row = next(row for row in csv.DictReader(stream) if row['case_id'] == case)
        expected[case] = (split, record, row, expected_csv)

    # Guard the production cache-miss path during this acceptance invocation.
    entry.V5Pipeline = prohibit_regeneration
    sys.argv = [str(Path(entry.__file__)), '--input-dir', str(inputs), '--config', str(config),
                '--output-dir', str(output), '--generation-cache', str(cache.parent), '--device', 'cuda:0']
    entry.main()
    sys.argv.append('--merge')
    entry.main()

    inference = output / 'inference_record.json'
    outcome = read_json(inference)
    if (outcome['status'] != 'COMPLETE' or set(outcome['case_ids']) != set(expected)
            or outcome['config_sha256'] != sha256(config)):
        raise ValueError('acceptance did not produce a complete, frozen merged queue')
    cases = {}
    for case, (split, original, row, predictions) in expected.items():
        new = read_json(output / 'case' / f'{case}.json')
        classification = new['classification']
        logits = classification['member_logits']
        expected_logits = {f'E10-{seed}': float(row[f'seed{seed}_logit']) for seed in (503, 1208, 2026)}
        probability = classification['probability']
        if (logits != expected_logits or abs(probability - float(row['probability'])) > 1e-12
                or abs(probability - expit(list(logits.values())).mean()) > 1e-12
                or classification['threshold'] != .5 or classification['prediction'] != int(probability >= .5)
                or new['output_sha256'] != original['output_sha256']
                or new['generation']['V5'] != original['generation']['V5']):
            raise ValueError(f'formal historical prediction or native image mismatch: {case}')
        cases[case] = {'split': split, 'source': new['source'],
                       'reference_prediction': identity(predictions, sha256(predictions)),
                       'generation_sha256': new['output_sha256'],
                       'native_hu_sha256': new['generation']['V5']['native_hu_sha256'],
                       'native_shape_affine_qform_sform_hu_dtype_and_scaling': 'PASS',
                       'classification': classification}
    atomic_json(ROOT / 'results/inference_acceptance.json', {
        'status': 'COMPLETE', 'mode': 'formal NCCT entry, verified V5 cache, live classifier forward and merge',
        'n': len(cases), 'cases': cases, 'engine': identity(Path(entry.__file__), sha256(Path(entry.__file__))),
        'fresh_generation_exercised': False, 'new_test80_accessed': False,
        'inference_record': identity(inference, sha256(inference)),
        'configuration': identity(config, sha256(config)), 'seconds': time.monotonic() - started,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
    })


if __name__ == '__main__':
    main()
