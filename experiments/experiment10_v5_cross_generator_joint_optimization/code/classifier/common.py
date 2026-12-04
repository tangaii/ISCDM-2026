"""Experiment-10 classifier paths and runtime settings."""
from __future__ import annotations
import csv, json, os, signal, sys, time
from datetime import datetime
from pathlib import Path
ROOT = Path('/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization')
PROJECT = Path('/model/ISCDM-2026')
E07 = PROJECT / 'experiments/experiment07_safe_recovery_innovation'
E08 = PROJECT / 'experiments/experiment08_aorta_fidelity_robust_diagnosis'
E09 = PROJECT / 'experiments/experiment09_aorta_refinement_ensemble'
sys.dont_write_bytecode = True
sys.path.extend([str(E07/'code'), str(E07/'vendor/flexict'), str(E07/'envs/madunet_pkgs')])
G1 = E07 / 'runs/G1_baseline/ctagan_official_continuation/best.pt'
G4 = E07 / 'runs/G4_aorta_refinement'
V5 = ROOT / 'vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt'
REFINERS = {'V5': V5}
FLEXICT = E07 / 'recovery/official_weights/flexict/FlexiCT-3D.safetensors'
PREP = ROOT / 'runs/G0_preparation'
CACHE = PREP / 'classifier_1p5mm'
SHARED_NCCT_CACHE = E08 / 'runs/G0_preparation/classifier_1p5mm'
DATA = PROJECT / '训练验证'
ROI = E07 / 'runs/G0_recovery/aorta_roi_reference'
DEADLINE = datetime.fromisoformat('2026-12-04T21:00:00+08:00').timestamp()
STOP_TRAIN_AT = DEADLINE

def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)
def read_json(path): return json.loads(path.read_text(encoding='utf-8'))
def write_csv(path, rows):
    if not rows: raise ValueError(f'empty CSV {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    os.replace(tmp,path)
def cases(split):
    from cohort import selected_rows
    expected={'train':158,'val':40,'test':200}
    rows=sorted(selected_rows(split),key=lambda x:x['id'])
    if len(rows)!=expected[split] or len({x['id'] for x in rows})!=expected[split]:
        raise ValueError(f'unexpected {split} cohort {len(rows)}')
    return rows
def ncct_path(split,case_id): return DATA/split/'plain'/f'{case_id}_plain_0000.nii.gz'
def drop_cache(path):
    if hasattr(os,'posix_fadvise'):
        try:
            with Path(path).open('rb') as stream: os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        except OSError: pass
def torch_runtime():
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
def amp(device):
    import torch
    return torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and torch.cuda.is_bf16_supported())
class Stop:
    def __init__(self,until=DEADLINE):
        self.requested=False; self.until=until
        signal.signal(signal.SIGTERM,self._stop); signal.signal(signal.SIGINT,self._stop)
    def _stop(self,*_): self.requested=True
    def __bool__(self): return self.requested or time.time()>=self.until
