"""Experiment-10 adapter for the pinned E07 evaluation implementation."""
import importlib, sys
from pathlib import Path
PROJECT = Path('/model/ISCDM-2026')
E07 = PROJECT / 'experiments/experiment07_safe_recovery_innovation'
RUN = Path('/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/e07_roi')
SPLITS = {'val': (PROJECT / '训练验证/val', 40), 'test': (PROJECT / '训练验证/test', 200)}
PLAIN_SUFFIX = '_plain_0000.nii.gz'
CTA_SUFFIX = '_enhance.nii.gz'
COMMIT = '6fbfb0be4e749d7cdd09362030f7e244c160e5f5'
def reference_module(name):
    code = str(E07 / 'code')
    if code not in sys.path: sys.path.insert(0, code)
    return importlib.import_module(name)
def native_data(path):
    return reference_module('evaluate_g4_test200').native_data(path)
def cases(split):
    import csv
    excluded = {'CT202202080242','CT202208040959'}
    with (PROJECT/'selected_cases.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split']==split and r['id'] not in excluded]
    folder = SPLITS[split][0]
    out=[]
    for r in rows:
        key=r['id']
        p=folder/'plain'/f'{key}{PLAIN_SUFFIX}'
        t=folder/'enhance'/f'{key}{CTA_SUFFIX}'
        if not p.is_file() or not t.is_file(): raise FileNotFoundError((p,t))
        out.append((key,p,t,r))
    if len(out)!=SPLITS[split][1]: raise ValueError(f'{split} expected {SPLITS[split][1]} got {len(out)}')
    return sorted(out)
