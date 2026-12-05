"""AAER inference from NCCT and the matching V5 output and NCCT-derived prior."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from data import physical_view, prepare
from geometry import (REGION_PROTOCOL, VIEW_PROTOCOL, canonical_geometry, image_forms_match,
                      project_prior, region_weights, same_native, slices)
from model import ARCHITECTURE
from prediction import amp, checkpoint_model, torch_runtime
from settings import ROOT, atomic_csv, atomic_json, drop, identity, read_json, sha256, validate_identity


def validate_config(config):
    if config['schema'] != 'e13.inference.v1' or config['threshold'] != .5:
        raise ValueError('unsupported final inference config')
    fallback = config['system_c']
    if sha256(fallback['config']) != fallback['config_sha256']:
        raise ValueError('frozen System C config was changed')
    if config['system'] == 'System C':
        return
    if (config['architecture'] != ARCHITECTURE or config['preprocess'] != VIEW_PROTOCOL
            or config['region_protocol'] != REGION_PROTOCOL
            or config['generator'] != 'V5' or config['fusion'] != 'equal probabilities'
            or config['inference_inputs'] != ['NCCT', 'V5', 'NCCT-derived aortic prior']):
        raise ValueError('unsupported AAER configuration or inputs')
    for file, checksum in config['upstream_classifier_code'].items():
        if sha256(file) != checksum:
            raise ValueError(f'frozen upstream classifier code changed at {file}')
    for file, checksum in config['source_code_sha256'].items():
        if sha256(ROOT / 'code' / file) != checksum:
            raise ValueError(f'frozen deployment code changed at {file}')


def case_name(source):
    return source.name.removesuffix('.gz').removesuffix('.nii').removesuffix('_plain_0000')


def checked_input(path):
    if not path.name.endswith(('.nii', '.nii.gz')):
        raise ValueError('expected an NCCT NIfTI file')
    if any(part.casefold() == 'new_test80' for part in path.parts):
        raise ValueError('isolated test cohort is outside E13 authorization')
    return path.resolve(strict=True)


def prior_input(item, source_record, weights):
    if item['source'] != source_record or item['segmentation']['weights'] != weights:
        raise ValueError('prior derives from a different NCCT or TotalSegmentator weights')
    validate_identity(item['cache']['path'], item['cache'])
    with np.load(item['cache']['path'], allow_pickle=False) as mask_file:
        mask, affine = mask_file['mask'], mask_file['affine']
    if (mask.dtype != bool or list(mask.shape) != item['shape'] or not mask.any()
            or mask.sum() != item['mask_voxels'] or not np.array_equal(affine, item['affine'])
            or hashlib.sha256(np.ascontiguousarray(mask)).hexdigest() != item['hard_mask_sha256']):
        raise ValueError('prior mask alignment or contents could not be verified')
    return mask, affine


def resolve_artifacts(source, source_record, config, output, fixture):
    if fixture is not None:
        if fixture['source'] != source_record:
            raise ValueError('fixture applies to a different original NCCT')
        path = Path(fixture['native_v5']['path'])
        validate_identity(path, fixture['native_v5'])
        info = read_json(fixture['native_v5_sidecar']['path'])
        validate_identity(fixture['native_v5_sidecar']['path'], fixture['native_v5_sidecar'])
        if (info['source'] != {k: v for k, v in source_record.items() if k != 'sha256'}
                or info['output_sha256'] != fixture['native_v5']['sha256']
                or info['weights_sha256'] != config['v5_weights_sha256']
                or info['recipe'] != 'aorta-v5-residual-3d-2mm-v1' or info['status'] != 'COMPLETE'):
            raise ValueError('fixture does not contain verified matched V5 generation')
        p_manifest = fixture['prior_manifest']
        validate_identity(p_manifest['path'], p_manifest)
        return path, read_json(p_manifest['path']), 'verified native V5 reuse'
    destination = output / 'scta' / f'{case_name(source)}_enhance.nii.gz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-B', str(ROOT / 'code/v5_bridge.py'), 'generate', str(source),
                    str(destination), config['system_c']['config']], check=True)
    result = read_json(destination.with_suffix('.e13_generation.json'))
    if result['source'] != source_record or result['output_sha256'] != sha256(destination):
        raise ValueError('new V5 output did not bind to the submitted NCCT')
    return destination, result['prior'], 'frozen V5 generation'


@torch.inference_mode()
def classify(source, config, members, device, output, fixture=None):
    source_record = identity(source, sha256(source))
    path, prior, generation = resolve_artifacts(source, source_record, config, output, fixture)
    n, s = nib.load(source, mmap=True), nib.load(path, mmap=True)
    if (not same_native(n, s) or not image_forms_match(n, s) or s.get_data_dtype() != np.int16
            or (s.dataobj.slope, s.dataobj.inter) != (1, 0)):
        raise ValueError('V5 failed native HU, shape, affine or NIfTI form acceptance')
    native_hu = {}
    volumes = []
    bounds = []
    for key, image in (('ncct', n), ('v5', s)):
        orient = nib.as_closest_canonical(image)
        all_hu = np.asarray(orient.dataobj)
        if not np.isfinite(all_hu).all():
            raise ValueError(f'{key} has nonfinite native HU')
        native_hu[key] = {'shape': list(image.shape), 'affine': image.affine.tolist(),
                          'qform': int(image.header['qform_code']), 'sform': int(image.header['sform_code']),
                          'storage_dtype': str(image.get_data_dtype()),
                          'hu_range': [float(all_hu.min()), float(all_hu.max())]}
        view, crop = physical_view(all_hu, orient.header.get_zooms()[:3])
        volumes.append(view)
        bounds.append(crop)
        del all_hu, orient
    shape, affine, spacing = canonical_geometry(n)
    mask, mask_affine = prior_input(prior, source_record, config['prior_weights'])
    crop_mask, mask_bounds = project_prior(mask, mask_affine, shape, affine, spacing)
    physical = [list(pair) for pair in bounds[0]]
    if bounds[0] != bounds[1] or mask_bounds != physical:
        raise ValueError('NCCT, V5 and prior physical classifier crops disagree')
    regions, counts = region_weights(crop_mask, physical)
    inputs, weights = prepare(np.stack([v[slices(physical)] for v in volumes]), physical,
                              regions, device, spacing[2])
    scores = {}
    for seed, model in members:
        model.eval()
        with amp(device):
            z, _ = model(inputs[0:1], inputs[1:2], weights[None])
        scores[str(seed)] = float(z.float().item())
    probability = float(expit(list(scores.values())).mean())
    if not np.isfinite(probability):
        raise ValueError('nonfinite case probability')
    result = {'case_id': case_name(source), 'status': 'COMPLETE', 'source': source_record,
              'synthetic_v5': identity(path, sha256(path)), 'generation_method': generation,
              'native_hu': native_hu, 'crop_bounds_dhw': physical, 'input_dhw': list(volumes[0].shape),
              'view_hu_sha256': {key: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
                                 for key, a in zip(('ncct', 'v5'), volumes)},
              'roi_source_ncct_sha256': prior['source']['sha256'],
              'source_aorta_mask_sha256': prior['hard_mask_sha256'],
              'roi_voxels': counts, 'region_weights_sha256': hashlib.sha256(regions.tobytes()).hexdigest(),
              'patch_geometry': members[0][1].observed, 'logits': scores, 'probability': probability,
              'predicted_label': int(probability >= .5), 'threshold': .5}
    drop(source)
    drop(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--input', action='append', required=True, type=Path, help='NCCT NIfTI; repeat for a queue')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--verified-fixtures', type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    validate_config(config)
    sources = [checked_input(path.absolute()) for path in args.input]
    if len(sources) != len({case_name(s) for s in sources}):
        raise ValueError('duplicate NCCT case identifier')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if config['system'] == 'System C':
        if len(sources) != 1 or args.verified_fixtures:
            raise ValueError('use the frozen E11 entrypoint for a System C batch')
        fallback = config['system_c']
        os.execv(sys.executable, [sys.executable, '-B', fallback['entrypoint'], '--input', str(sources[0]),
                '--output-dir', str(output), '--config', fallback['config'], '--device', 'cuda:0'])
    fixtures = read_json(args.verified_fixtures)['cases'] if args.verified_fixtures else None
    if fixtures is not None and set(fixtures) != {case_name(s) for s in sources}:
        raise ValueError('verified fixtures differ from the requested fixed NCCT cohort')
    torch_runtime()
    device = torch.device('cuda:0')
    if not torch.cuda.is_bf16_supported():
        raise ValueError('AAER requires BF16-capable PPU')
    members = []
    for ref in config['members']:
        model, spec = checkpoint_model(ref['path'], device, ref['sha256'])
        if spec['group'] != config['system'] or spec['seed'] != ref['seed'] or not hasattr(model, 'active'):
            raise ValueError('inference members do not match the frozen AAER group')
        members.append((ref['seed'], model))
    results = [classify(s, config, members, device, output, None if fixtures is None else fixtures[case_name(s)])
               for s in sources]
    rows = [{k: r[k] for k in ('case_id', 'probability', 'predicted_label')} for r in results]
    atomic_csv(output / 'diagnosis_predictions.csv', rows)
    atomic_json(output / 'inference_record.json', {
        'status': 'COMPLETE', 'case_count': len(results), 'selected_inference_group': config['system'],
        'inference_inputs': config['inference_inputs'], 'weights': config['members'],
        'config_sha256': sha256(args.config), 'cases': results})


if __name__ == '__main__':
    main()

