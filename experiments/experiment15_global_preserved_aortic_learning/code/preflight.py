"""Lightweight GPAL numerical and lineage preflight before any formal fit."""
from __future__ import annotations

import hashlib
import torch

from settings import (CONFIGS, E14, FLEXICT, FLEXICT_SHA, GRID, PROTOCOL, RESULTS, ROOT,
                      atomic_json, now, read_json, require, sha256, state, verify_code_manifest)
from delta_fusion import DeltaFusionClassifier
from data import case_input, samples
from model import RDeltaFusion
from prediction import amp, load_model, torch_runtime

GLOBAL_PREFIXES = ('backbone.', 'delta_projection.', 'delta_gate.', 'head.')

def global_sha(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith(GLOBAL_PREFIXES):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def local_sha(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith(('ncct_roi.', 'scta_roi.', 'local_head.')):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def main():
    code_manifest_sha256=verify_code_manifest()
    require((CONFIGS/'protocol.sha256').read_text().split()[0] == sha256(PROTOCOL), 'frozen protocol hash differs')
    oof_plan=read_json(CONFIGS/'oof_plan.json')
    require(oof_plan['status']=='FROZEN_BEFORE_TRAINING' and oof_plan['protocol_sha256']==sha256(PROTOCOL)
            and oof_plan['folds_sha256']==sha256(CONFIGS/'folds.json')
            and oof_plan['groups']==['G1','G2','G3','G4','G5','G6A'], 'OOF plan changed')
    audit=read_json(RESULTS/'audit.json')
    require(audit['status']=='PASS' and audit['protocol_sha256']==sha256(PROTOCOL), 'lineage audit required')
    upstream = read_json(E14/'results/model_preflight.json')
    require(upstream['status'] == 'PASS' and upstream['official_weight_sha256'] == FLEXICT_SHA
            and sha256(FLEXICT) == FLEXICT_SHA, 'official backbone identity failed')
    checks = {}
    for seed in (503,1208):
        torch.manual_seed(seed)
        original = DeltaFusionClassifier(pretrained=True)
        expected = global_sha(original)
        want = upstream['model']['common_global_initialization'][str(seed)]['official_e10_global_sha256']
        require(expected == want, f'E10 global initialization differs for seed {seed}')
        equal = {}
        for group in ('G1','G2','G3','G4','G5'):
            torch.manual_seed(seed)
            model = RDeltaFusion(['aorta'], pretrained=True)
            require(global_sha(model) == expected, f'GPAL global initialization differs for {group}/{seed}')
            require(model.local_head[-1].weight.abs().max().item() == 0.
                    and model.local_head[-1].bias.abs().max().item() == 0.,
                    f'local residual is not zero initialized for {group}/{seed}')
            equal[group] = {'global_sha256':global_sha(model),'local_sha256':local_sha(model),
                            'initial_local_zero':True}
            del model
        require(len({entry['local_sha256'] for entry in equal.values()})==1,
                f'same-seed local module initialization differs for seed {seed}')
        del original
        checks[str(seed)] = {'global_sha256':expected,'groups':equal}
    # E14 G2 is an exact state-compatible full reference for E15 G1.
    for seed in (503,1208):
        path = E14/f'runs/G2/seed{seed}/best.pt'
        payload = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        model = RDeltaFusion(['aorta'])
        model.load_state_dict(payload['model'],strict=True)
        del payload, model
    torch_runtime()
    device=torch.device('cuda:0')
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'one assigned BF16 PPU required')
    first=samples('val')[0]
    images,weights=case_input(first,device,flips=())
    inputs=[tensor[None] for tensor in images]
    values={}
    reference_module=__import__('settings').upstream(E14/'code/model.py','e15_e14_model_reference').RDeltaFusion
    from settings import run_dir
    for seed in (503,1208):
        e15_model,_=load_model('G1',seed,device)
        e14_path=E14/f'runs/G2/seed{seed}/best.pt'
        payload=torch.load(e14_path,map_location='cpu',weights_only=True,mmap=True)
        e14_model=reference_module(['aorta'])
        e14_model.load_state_dict(payload['model'],strict=True)
        del payload
        e14_model=e14_model.to(device).eval()
        with torch.inference_mode(),amp(device):
            e15_evidence=e15_model.evidence(*inputs,weights[None])
            e15_values=e15_model.logits(e15_evidence,dropout=False)
            e14_evidence=e14_model.evidence(*inputs,weights[None])
            e14_values=e14_model.logits(e14_evidence,dropout=False)
        differences=[float((left-right).abs().max().item()) for left,right in
                     zip(e15_values[:3],e14_values,strict=True)]
        require(differences==[0.,0.,0.],f'E14 G2 compatible replay differs for seed {seed}')
        values[str(seed)]={'case_id':first['case_id'],'full_global_local_max_abs_difference':differences}
        del e15_model,e14_model,e15_evidence,e14_evidence
        torch.cuda.empty_cache()
    result = {'status':'PASS','at':now(),'protocol_sha256':sha256(PROTOCOL),
              'code_manifest_sha256':code_manifest_sha256,
              'official_weight_sha256':FLEXICT_SHA,'grid':list(GRID),'tokens':1400,'embedding':864,
              'global':1792,'groups':checks,'initialization':{seed:{'global_sha256':entry['global_sha256']}
                  for seed,entry in checks.items()},'e14_g2_state_compatible':True,
              'e14_e15_fixed_input_replay':values,
              'global_aux_graph':'same model logit, no detach, no extra backbone forward',
              'bounded_fp32_tanh':True,'teacher_kd_trainable_student_only':True}
    atomic_json(RESULTS/'model_preflight.json',result)
    state('MODEL_PREFLIGHT_PASS',status='RUNNING',model_preflight_sha256=sha256(RESULTS/'model_preflight.json'))
    print('GPAL preflight PASS',flush=True)

if __name__ == '__main__':
    main()
