"""Experiment-10 V5 lineage and cache locations for the E09 classifier."""
from __future__ import annotations
import hashlib
from pathlib import Path
from common import CACHE, ROOT, REFINERS
from views import VERSION
VENDOR=ROOT/'vendor/ISICDM-2026-Challenge-4'
V2=VENDOR/'runs/cta_improved_v2/generator_best.pt'
V4=VENDOR/'runs/cta_structure_v4/generator_blend.pt'
V5=VENDOR/'runs/cta_aorta_v5/refiner_best.pt'
def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()
def v5_generator_sha():
    payload=':'.join(sha256(path) for path in (V2,V4,V5)).encode()
    return hashlib.sha256(payload).hexdigest()
def cache_path(split,variant,case_id):
    return CACHE/split/variant/f'{case_id}.npy'
def lineage(variant,generator_sha,refiner_sha):
    if variant=='V5':
        generator_sha=v5_generator_sha()
        refiner_sha=sha256(V5)
    return {'protocol':VERSION,'generator_sha256':generator_sha,'refiner_sha256':refiner_sha,
            'inference_batch_size':96,'restoration':'full'}
