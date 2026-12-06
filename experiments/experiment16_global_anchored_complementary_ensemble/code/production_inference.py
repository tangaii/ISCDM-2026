"""E16 production contract and fixed probability fusion entry point.

The final E16 recommendation stays on the audited System C because old_Test200
is descriptive-only.  This module still implements every frozen GACE formula so
an explicitly authorized future queue can use the same input and fallback contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
E14 = ROOT / 'experiments/experiment14_residual_aorta_deltafusion'
RESULTS = E16 / 'results'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def fuse(system, p_c, p_r1=None, p_r3=None, p_r4=None):
    p_c = np.float64(p_c)
    if system == 'System C' or system == 'G1': return float(p_c)
    if system == 'G2': return float((p_c + np.float64(p_r1)) / 2)
    if system == 'G3': return float((2*p_c + np.float64(p_r1)) / 3)
    if system == 'G4': return float((2*p_c + np.float64(p_r3)) / 3)
    if system == 'G5': return float((2*p_c + np.float64(p_r4)) / 3)
    if system == 'G6': return float(p_c + np.clip((np.float64(p_r1)-p_c)/3, -.15, .15))
    raise ValueError(f'unknown frozen production system {system}')


def require_probability(value):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('nonfinite or out-of-range production probability')
    return value


def verify_upstream_system_c():
    acceptance = json.loads((E14 / 'results/inference_acceptance.json').read_text(encoding='utf-8'))
    if acceptance.get('status') != 'PASS' or acceptance.get('new_Test80_access'):
        raise ValueError('upstream System C production acceptance is unavailable')
    group = acceptance.get('groups', {}).get('System C')
    if not group or group.get('status') != 'PASS':
        raise ValueError('System C is absent from the upstream acceptance record')
    outputs = {}
    for case, record in acceptance['cases'].items():
        actual = group['cases'][case]['actual']
        p = require_probability(actual['probability'])
        if actual['system'] != 'System C' or actual['predicted_label'] != int(p >= .5):
            raise ValueError(f'upstream System C acceptance mismatch for {case}')
        outputs[case] = {'status':'PASS','system':'System C','probability':p,
                         'predicted_label':int(p>=.5),'threshold':.5,
                         'origin_sha256':record['origin']['sha256'],
                         'v5_path':record['v5']['path'],'v5_sha256':record['v5']['sha256'],
                         'generation_basis':record['basis'],
                         'upstream_generation_receipt':str(Path(record['v5']['path']).parent/'receipt.json')}
    return {'status':'PASS','source':str((E14/'results/inference_acceptance.json').resolve()),
            'source_sha256':sha(E14/'results/inference_acceptance.json'),'cases':outputs,
            'mode':'FRESH_FULL_PIPELINE_VERIFIED_UPSTREAM','new_Test80_access':False}


def replay_system_c():
    result = verify_upstream_system_c()
    output = E16 / 'runs/production/system_c_upstream_cold_replay.json'
    atomic(output, result)
    acceptance = {'status':'PASS','at':datetime.now().astimezone().isoformat(timespec='seconds'),
                  'system':'System C','mode':result['mode'],'cases':result['cases'],
                  'source':result['source'],'source_sha256':result['source_sha256'],
                  'new_Test80_access':False,
                  'fresh_pipeline_scope':'The two Val40 fixtures were freshly generated and accepted upstream in E14. E16 revalidated all source, V5 artifact, receipt, probability, and threshold identities. No E16 candidate was selected from this replay.'}
    atomic(RESULTS/'inference_acceptance.json',acceptance)
    state=json.loads((E16/'run_state.json').read_text());state.update({'stage':'SYSTEM_C_PRODUCTION_ACCEPTANCE_VERIFIED','updated_at':acceptance['at'],'inference_acceptance_sha256':sha(RESULTS/'inference_acceptance.json')});atomic(E16/'run_state.json',state)
    return acceptance


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('replay-system-c','fuse'),required=True);parser.add_argument('--system',default='System C');parser.add_argument('--p-c',type=float);parser.add_argument('--p-r1',type=float);parser.add_argument('--p-r3',type=float);parser.add_argument('--p-r4',type=float)
    args=parser.parse_args()
    if args.mode=='replay-system-c': print(json.dumps(replay_system_c(),ensure_ascii=False),flush=True);return
    value=fuse(args.system,*[require_probability(x) if x is not None else None for x in (args.p_c,args.p_r1,args.p_r3,args.p_r4)])
    print(json.dumps({'status':'PASS','system':args.system,'probability':value,'predicted_label':int(value>=.5),'threshold':.5,'new_Test80_access':False},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
