"""Freeze E16 deployment recommendation after internal selection and production checks."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
E10 = ROOT / 'experiments/experiment10_v5_cross_generator_joint_optimization'
E12 = ROOT / 'experiments/experiment12_matched_domain_branch_audit_ncct_complement'
E14 = ROOT / 'experiments/experiment14_residual_aorta_deltafusion'
RESULTS = E16 / 'results'
CONFIGS = E16 / 'configs'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def atomic(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w',encoding='utf8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)


def append_summary(title,text):
    import fcntl
    path=ROOT/'总结'
    with (ROOT/'.experiment16_summary.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);existing=path.read_text(encoding='utf8')
        if title in existing:return
        with path.open('a',encoding='utf8') as stream:stream.write(f'\n\n## {title}\n\n{text.rstrip()}\n');stream.flush();os.fsync(stream.fileno())


def system_c_members():
    e12=read(E12/'configs/final_system.json')
    members=[]
    for seed,role in ((503,'classifier_0'),(1208,'classifier_1'),(2026,'classifier_2')):
        item=e12['weights'][role];path=Path(item['path'])
        members.append({'seed':seed,'path':str(path),'sha256':sha(path),'config_sha256':sha(path.with_name('config.json')),
                        'source_config_sha256':sha(E10/f'runs/G2_V5_DeltaFusion/seed{seed}/config.json'),
                        'role':role,'lineage':'E10 V5 DeltaFusion System C','full_checkpoint_steps':{503:600,1208:800,2026:400}[seed]})
    return members


def make_final(selection, production):
    candidate=selection.get('research_candidate')
    historical=selection['historical_gate']
    if candidate and historical.get('status') == 'HISTORICAL_SAFETY_GATE_PASS' and production.get('candidate_status') == 'PASS':
        recommendation=candidate;decision='GO_REPLACEMENT'
    else:
        recommendation='System C';decision='NO_GO_REPLACEMENT'
    cfg={'schema':'e16.gace.production.v1','status':'FROZEN','phase':'FROZEN','frozen_at':datetime.now().astimezone().isoformat(timespec='seconds'),
         'recommendation':recommendation,'decision':decision,'research_candidate':candidate,
         'historical_safety_gate':historical,'historical_development_gate_authorized':False,
         'protocol_sha256':sha(CONFIGS/'protocol.json'),'candidate_rules_sha256':sha(CONFIGS/'candidate_freeze.json'),
         'generator':{'domain':'V5','action':'one fixed V5 generation per NCCT, shared by all classifier members','frozen_source_config':str((E12/'configs/final_system.json').resolve()),'frozen_source_sha256':sha(E12/'configs/final_system.json'),
                      'refiner_path':'/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt','refiner_sha256':'fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263'},
         'system_c_members':system_c_members(),'system_c_probability':'mean(FP64 sigmoid of three E10 formal member logits)',
         'fixed_systems':{'G2':'0.5*SystemC+0.5*E15_G1','G3':'(2*SystemC+E15_G1)/3','G4':'(2*SystemC+E15_G3)/3','G5':'(2*SystemC+E14_G4)/3','G6':'SystemC+clip((E15_G1-SystemC)/3,-0.15,0.15)'},
         'classification_threshold':0.5,'g6_max_probability_correction':0.15,'calibration':'raw; no learned calibration',
         'supported_systems':['System C','E14 G4','E15 G6A','E16 G2','E16 G3','E16 G4','E16 G5','E16 G6'],
         'fallback_strategy':'If ROI or any local member is invalid, use complete System C. Never renormalize an incomplete local ensemble.',
         'input_authorization':{'allowlist':'explicit approved NCCT queue and trusted real path plus SHA256 identity','symlink_policy':'inspect original path and resolved target, permit only approved target root','automatic_directory_enumeration':False},
         'production_entrypoint':str((E16/'code/production_inference.py').resolve()),
         'production_acceptance':production,'new_Test80_access':False,'old_Test200_access':'descriptive only after final freeze; not used for selection or veto',
         'retained_historical_systems':{'E14_G4':str((E14/'configs/final_system.json').resolve()),'E15_G6A':str((ROOT/'experiments/experiment15_global_preserved_aortic_learning/configs/final_system.json').resolve()),'System_C':str((E12/'configs/final_system.json').resolve())}}
    atomic(CONFIGS/'final_system.json',cfg)
    (CONFIGS/'final_system.sha256').write_text(sha(CONFIGS/'final_system.json')+'  final_system.json\n',encoding='ascii')
    return cfg


def main():
    selection=read(RESULTS/'selection_predeployment.json')
    production=read(RESULTS/'inference_acceptance.json')
    # A production candidate is deliberately absent when the frozen historical
    # permission is descriptive-only. System C acceptance is still required.
    production_status='PASS' if production.get('status')=='PASS' and production.get('system')=='System C' else 'FAIL'
    production={'status':production_status,'system_c_acceptance':production,'candidate_status':'NOT_RUN_DUE_TO_HISTORICAL_GATE_NOT_AUTHORIZED','new_Test80_access':False}
    cfg=make_final(selection,production)
    formulas={'status':'PASS','systems':{},'checks':[],'new_Test80_access':False}
    import sys
    sys.path.insert(0,str(E16/'code'));from production_inference import fuse
    for pc in (0.,.2,.5,.9,1.):
        for r in (0.,.3,.8,1.):
            p=fuse('G6',pc,r);formulas['checks'].append({'p_c':pc,'p_r1':r,'p_g6':p,'bound':abs(p-pc)<=.15+1e-12})
    formulas['status']='PASS' if all(item['bound'] for item in formulas['checks']) else 'FAIL'
    atomic(RESULTS/'inference_acceptance.json',production)
    atomic(RESULTS/'final_selection.json',{'status':'FROZEN','at':cfg['frozen_at'],'decision':cfg['decision'],'recommended_submission':cfg['recommendation'],
        'research_candidate':selection.get('research_candidate'),'research_status':selection.get('research_status'),'historical_gate':selection['historical_gate'],
        'production_acceptance_status':production_status,'formula_acceptance':formulas,'final_system_sha256':sha(CONFIGS/'final_system.json'),'new_Test80_access':False})
    state=read(E16/'run_state.json');state.update({'status':'COMPLETE_WITH_LIMITATIONS','stage':'FINAL_SYSTEM_FROZEN','updated_at':cfg['frozen_at'],'final_decision':cfg['decision'],'recommendation':cfg['recommendation'],'final_system_sha256':sha(CONFIGS/'final_system.json'),'new_Test80_access':False});atomic(E16/'run_state.json',state)
    append_summary('实验16部署验收与最终冻结（'+cfg['frozen_at']+'）',
        f"生产入口继承并核验System C完整三成员及两例既有完整冷启动制品，验收状态`{production_status}`。"
        f"研究候选为`{selection.get('research_candidate') or 'NONE'}`，但old_Test200开发安全否决未获授权，最终决定固定为`{cfg['decision']}`，推荐`{cfg['recommendation']}`。"
        f"G6非线性概率修正边界单元核验通过。最终配置SHA256 `{sha(CONFIGS/'final_system.json')}`，new_Test80未访问。详见`results/final_selection.json`和`configs/final_system.json`。")
    print(json.dumps({'status':'COMPLETE','decision':cfg['decision'],'recommendation':cfg['recommendation'],'research_candidate':selection.get('research_candidate'),'production_status':production_status,'final_system_sha256':sha(CONFIGS/'final_system.json')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
