"""Use the original frozen E11 generation/merge code with E13-owned output paths."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from settings import E11, SYSTEM_C, atomic_json, identity, read_json, sha256

sys.path.insert(0, str(E11 / 'code'))
import final_inference as entry
import generation_v5
import runtime


def no_regeneration(*_args, **_kwargs):
    raise RuntimeError('fixed inference acceptance must reuse the verified native V5 output')


def private_runtime(work):
    work.mkdir(parents=True, exist_ok=True)
    runtime.G0 = work
    generation_v5.G0 = work


def run_fallback(manifest, output):
    private_runtime(output / 'runtime')
    directory = output / 'inputs'
    cache = output / 'verified_v5'
    images = cache / 'images'
    for path in (directory, images):
        path.mkdir(parents=True, exist_ok=True)
    def link_readonly(source, target):
        if source == target:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.resolve(strict=True) == source.resolve(strict=True):
            return
        if target.exists() or target.is_symlink():
            raise ValueError(f'wrong fixed-fixture link {target}')
        target.symlink_to(source.resolve(strict=True))

    entry.link_artifact = link_readonly
    cfg, weights = entry.verify_config(SYSTEM_C)
    descriptor = entry.Generator(cfg, weights, entry.torch.device('cuda:0'), cache).descriptor('V5')
    for case, item in read_json(manifest)['cases'].items():
        source = Path(item['source']['path'])
        native = Path(item['native_v5']['path'])
        if (identity(source, sha256(source)) != item['source']
                or identity(native, sha256(native)) != item['native_v5']):
            raise ValueError('fixture source or previously verified V5 output identity changed')
        key = runtime.json_digest({'case_id': case, 'source': item['source'], 'generation': descriptor})
        entry.link_artifact(source, directory / source.name)
        # Symlinks reference existing E10/E11 NIfTIs and keep all large files read-only.
        target = images / f'{key}.nii.gz'
        if not target.exists():
            target.symlink_to(native)
        elif target.resolve(strict=True) != native.resolve(strict=True):
            raise ValueError('wrong target in verified acceptance cache')
        side = {**{'case_id': case, 'source': item['source'], 'generation': descriptor},
                'output_sha256': item['native_v5']['sha256']}
        atomic_json(target.with_name(target.name + '.json'), side)
    entry.V5Pipeline = no_regeneration
    arguments = ['--input-dir', str(directory), '--config', str(SYSTEM_C),
                 '--output-dir', str(output / 'inference'),
                 '--generation-cache', str(cache), '--device', 'cuda:0']
    sys.argv = ['final_inference.py', *arguments]
    entry.main()
    sys.argv = ['final_inference.py', *arguments, '--merge']
    entry.main()


def generate(source, destination, system):
    private_runtime(destination.parent / 'runtime')
    cfg, weights = entry.verify_config(system)
    generator = entry.Generator(cfg, weights, entry.torch.device('cuda:0'), None)
    source_id = identity(source, sha256(source))
    result = generator.get('V5', entry.source_case(source), source, source_id, destination)
    prior = result.get('prior')
    if prior is None or not prior.get('cache'):
        raise ValueError('V5 generator did not return the NCCT-derived segmentation prior')
    atomic_json(destination.with_suffix('.e13_generation.json'), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    test = modes.add_parser('fallback-probe')
    test.add_argument('fixtures', type=Path)
    test.add_argument('output', type=Path)
    fresh = modes.add_parser('generate')
    fresh.add_argument('source', type=Path)
    fresh.add_argument('destination', type=Path)
    fresh.add_argument('system', type=Path)
    args = parser.parse_args()
    if args.command == 'fallback-probe':
        run_fallback(args.fixtures, args.output)
    else:
        generate(args.source.resolve(strict=True), args.destination, args.system)


if __name__ == '__main__':
    main()

