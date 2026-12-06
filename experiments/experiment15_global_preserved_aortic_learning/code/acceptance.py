"""Build explicit development manifests and audit the isolated production entry."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from settings import (CONFIGS, E14, PROTOCOL, RESULTS, ROOT, RUNS, atomic_json, now,
                      read_json, require, sha256)

TASK='NCCT_TO_V5_AORTA_CLASSIFICATION'
ENTRY=ROOT/'code/production_inference.py'
FIXTURES=E14/'configs/cold_fixtures.json'


def cold_cases():
    fixtures=read_json(FIXTURES)['cases']
    return sorted(fixtures.items(),key=lambda item:(item[1]['label'],item[0]))


def config_path(group,override=None):
    return Path(override).resolve(strict=True) if override else CONFIGS/f'production_candidate_{group.replace(" ","")}.json'


def make_manifest(group,*,fresh=False,output=None,config_override=None):
    cfg=config_path(group,config_override)
    require(cfg.is_file(),'production candidate config is missing')
    selected=cold_cases()
    output=output or RUNS/'production'/'authorization'/group.replace(' ','')
    output.mkdir(parents=True,exist_ok=True)
    cases=[]
    for index,(case,fixture) in enumerate(selected):
        source=fixture['source']
        row={'case_id':case,'ncct_path':source['path'],'input_sha256':source['sha256'],
             'allowed_task':TASK,'development_fixture_sha256':sha256(FIXTURES)}
        previous=read_json(E14/f'runs/acceptance/inference/cases/{case}/classification.json')
        generated=previous['synthetic_nifti']
        receipt=Path(generated['path']).parent/'receipt.json'
        receipt_record=read_json(receipt)
        if fresh and index==0:
            row['verified_ncct_prior']={'upstream_experiment':'E14',
                'cache_sha256':receipt_record['prior']['cache']['sha256'],
                'receipt_sha256':sha256(receipt),
                'source_receipt_sha256':previous['generation_receipt_sha256']}
        else:
            row['verified_v5_replay']={'upstream_experiment':'E14','sha256':generated['sha256'],
                'prior_sha256':receipt_record['prior']['cache']['sha256'],
                'receipt_sha256':sha256(receipt),'source_receipt_sha256':previous['generation_receipt_sha256']}
        cases.append(row)
    record={'status':'AUTHORIZED','purpose':'E15 explicitly approved Val40 production engineering acceptance',
        'authorized_at':now(),'config_sha256':sha256(cfg),'protocol_sha256':sha256(PROTOCOL),
        'allowed_tasks':[TASK],'fixture_manifest_sha256':sha256(FIXTURES),'cases':cases,
        'new_Test80_access':False}
    manifest=output/('manifest_fresh.json' if fresh else 'manifest_replay.json')
    atomic_json(manifest,record)
    return manifest


def run_manifest(group,*,fresh=False):
    cfg=config_path(group)
    manifest=make_manifest(group,fresh=fresh)
    run_name=('final_' if fresh else 'replay_')+group.replace(' ','')
    output=RUNS/'production'/run_name
    output.mkdir(parents=True,exist_ok=True)
    shard_count=2 if fresh else 1
    common=[sys.executable,'-B',str(ENTRY),'--manifest',str(manifest),'--system-config',str(cfg),
            '--output-dir',str(output),'--device','cuda:0','--num-shards',str(shard_count)]
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    for index in range(shard_count):
        result=subprocess.run([*common,'--shard-index',str(index)],
            env={**env,'CUDA_VISIBLE_DEVICES':str(index)},cwd=ROOT,capture_output=True,text=True)
        (output/f'shard{index}.stdout.log').write_text(result.stdout,encoding='utf-8')
        (output/f'shard{index}.stderr.log').write_text(result.stderr,encoding='utf-8')
        require(result.returncode==0,f'production shard {index} failed for {group}: {result.stderr[-2000:]}')
    if shard_count>1:
        merged=subprocess.run([*common,'--merge'],env={**env,'CUDA_VISIBLE_DEVICES':'0'},cwd=ROOT,
            capture_output=True,text=True)
        (output/'merge.stdout.log').write_text(merged.stdout,encoding='utf-8')
        (output/'merge.stderr.log').write_text(merged.stderr,encoding='utf-8')
        require(merged.returncode==0,f'production shard merge failed for {group}: {merged.stderr[-2000:]}')
    record=verify_output(group,output,manifest,fresh=fresh)
    return record


def verify_output(group,output,manifest,*,fresh=False,shard_count=None,config_override=None):
    freeze=read_json(manifest)
    cfg=config_path(group,config_override)
    queue=read_json(output/'queue.json')
    inference=read_json(output/'inference_record.json')
    expected_shards=shard_count if shard_count is not None else (2 if fresh else 1)
    require(inference['status']=='COMPLETE' and queue['config_sha256']==sha256(cfg)
            and queue['num_shards']==expected_shards
            and queue['cases']==[case['case_id'] for case in freeze['cases']],
            f'production output binding differs for {group}')
    cases={}
    for entry in freeze['cases']:
        result=read_json(output/'cases'/entry['case_id']/'classification.json')
        require(result['status']==result['classification_status']=='COMPLETE'
                and result['source']['sha256']==entry['input_sha256']
                and result['config_sha256']==sha256(cfg)
                and result['synthetic_nifti']['sha256']==sha256(result['synthetic_nifti']['path'])
                and result['roi_valid'] and 0.<=result['prediction']['probability']<=1.,
                f'production case identity or prediction failed for {entry["case_id"]}')
        expected_reuse=entry.get('verified_v5_replay') is not None
        require(result['generation_reused']==expected_reuse,
                f'fresh generation/replay provenance differs for {entry["case_id"]}')
        generated_receipt=read_json(Path(result['synthetic_nifti']['path']).parent/'receipt.json')
        if fresh and not expected_reuse:
            require(generated_receipt['started_from_raw_ncct'] and generated_receipt['status']=='COMPLETE'
                    and generated_receipt['source']['sha256']==entry['input_sha256'],
                    'fresh V5 receipt does not start from the authorized raw NCCT')
        cases[entry['case_id']]={'status':'PASS','probability':result['prediction']['probability'],
            'system':result['prediction']['system'],'roi_valid':result['roi_valid'],
            'generation_reused':result['generation_reused'],
            'ncct_prior_reused_from_E14':generated_receipt.get('prior_reused_from_E14',False),
            'generation_receipt_sha256':sha256(Path(result['synthetic_nifti']['path']).parent/'receipt.json')}
    return {'status':'PASS','output':str(output),'manifest_sha256':sha256(manifest),
        'config_sha256':sha256(cfg),'queue_sha256':queue['queue_sha256'],'cases':cases,
        'mode':('fresh raw-NCCT V5 generation with audited E14 NCCT prior plus verified V5 artifact replay'
                if fresh else 'verified E14 V5 artifact replay')}


def concurrent_dual_card_replay():
    """Run the final frozen G6-A manifest on both PPUs at the same time."""
    import subprocess
    import time

    import resources

    group='G6A'
    frozen_config=CONFIGS/'final_system.json'
    output=RUNS/'production'/'parallel_shard_G6A'
    authorization=RUNS/'production'/'authorization'/'G6A_parallel'
    authorization.mkdir(parents=True,exist_ok=True)
    manifest=make_manifest(group,fresh=False,output=authorization,config_override=frozen_config)
    require(resources.memory()['current'] < 120*2**30,
            'concurrent production replay was not admitted above the E15 memory guard')
    require(all(resources.ppu()[index]['used_mib'] < 81920 for index in (0,1)),
            'concurrent production replay was not admitted above the PPU memory guard')
    output.mkdir(parents=True,exist_ok=True)
    entry=ROOT/'code/production_inference.py'
    common=[sys.executable,'-B',str(entry),'--manifest',str(manifest),
        '--system-config',str(frozen_config),'--output-dir',str(output),
        '--device','cuda:0','--num-shards','2']
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
               PYTHONDONTWRITEBYTECODE='1')
    processes=[]
    for index in (0,1):
        start=time.monotonic()
        process=subprocess.Popen([*common,'--shard-index',str(index)],
            env={**env,'CUDA_VISIBLE_DEVICES':str(index)},cwd=ROOT,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        processes.append({'index':index,'process':process,'started':start})
    shard_results=[]
    for item in processes:
        stdout,stderr=item['process'].communicate()
        finished=time.monotonic()
        (output/f"shard{item['index']}.stdout.log").write_text(stdout,encoding='utf-8')
        (output/f"shard{item['index']}.stderr.log").write_text(stderr,encoding='utf-8')
        shard_results.append({'shard_index':item['index'],'exit_code':item['process'].returncode,
            'started_monotonic':item['started'],'finished_monotonic':finished,
            'elapsed_seconds':finished-item['started'],'visible_ppu':item['index']})
    require(all(item['exit_code']==0 for item in shard_results),
            f'concurrent frozen G6-A shard failed: {shard_results}')
    merged=subprocess.run([*common,'--merge'],env={**env,'CUDA_VISIBLE_DEVICES':'0'},cwd=ROOT,
        capture_output=True,text=True)
    (output/'merge.stdout.log').write_text(merged.stdout,encoding='utf-8')
    (output/'merge.stderr.log').write_text(merged.stderr,encoding='utf-8')
    require(merged.returncode==0,f'concurrent G6-A shard merge failed: {merged.stderr[-2000:]}')
    verified=verify_output(group,output,manifest,shard_count=2,config_override=frozen_config)
    overlapped=max(item['started_monotonic'] for item in shard_results) < min(item['finished_monotonic'] for item in shard_results)
    require(overlapped,'two shard process lifetimes did not overlap')
    result={'status':'PASS','at':now(),'candidate':'G6A','final_system_sha256':sha256(frozen_config),
        'shard_count':2,'concurrent_processes':True,'overlapping_execution_verified':overlapped,
        'shards':shard_results,'merge':verified,'new_Test80_access':False}
    atomic_json(RESULTS/'parallel_shard_acceptance.json',result)
    return result


def acceptance_candidates():
    record=read_json(RESULTS/'selection_predeployment.json')
    names=record['acceptance_candidates']
    output={'status':'RUNNING','at':now(),'candidate_config_hashes':{},'candidates':{},
            'new_Test80_access':False}
    for group in names:
        cfg=config_path(group)
        output['candidate_config_hashes'][group]=sha256(cfg)
        try:
            result=run_manifest(group,fresh=False)
            output['candidates'][group]=result
        except Exception as error:
            output['candidates'][group]={'status':'FAIL','reason':f'{type(error).__name__}: {error}'}
        atomic_json(RESULTS/'inference_acceptance.json',output)
        print(group,output['candidates'][group]['status'],flush=True)
    output['status']='COMPLETE' if all(x['status'] in ('PASS','FAIL') for x in output['candidates'].values()) else 'PARTIAL'
    output['finished']=now()
    atomic_json(RESULTS/'inference_acceptance.json',output)
    return output


def fresh_final(group):
    path=RESULTS/'inference_acceptance.json'
    record=read_json(path)
    require(group in record['candidates'] and record['candidate_config_hashes'][group]==sha256(config_path(group)),
            'fresh final acceptance is not bound to the ranked candidate')
    try:
        fresh=run_manifest(group,fresh=True)
        record['candidates'][group]['fresh_end_to_end']=fresh
        record['candidates'][group]['status']='PASS'
    except Exception as error:
        record['candidates'][group]['fresh_end_to_end']={'status':'FAIL',
            'reason':f'{type(error).__name__}: {error}'}
        record['candidates'][group]['status']='FAIL'
    record['updated_at']=now()
    atomic_json(path,record)
    return record['candidates'][group]


def fault_audit(group):
    """Exercise failure paths with tiny JSON receipts and approved development artifacts."""
    import numpy as np
    import torch
    import production_inference as production

    cfg=config_path(group);manifest=make_manifest(group,fresh=False)
    cfg_record,cfg_sha=production.load_protocol_config(cfg)
    manifest_path,queue,queue_sha=production.authorized_manifest(manifest,cfg_record,cfg_sha)
    faults={}

    changed=read_json(manifest)
    changed['cases'][0]['input_sha256']='0'*64
    changed_path=manifest.parent/'input_changed.json';atomic_json(changed_path,changed)
    try:
        production.authorized_manifest(changed_path,cfg_record,cfg_sha)
        faults['input_identity_change']='FAIL_ACCEPTED'
    except (ValueError,KeyError):
        faults['input_identity_change']='PASS_REJECTED'

    conflict=RUNS/'production'/'fault_injection'/'old_config'
    conflict.mkdir(parents=True,exist_ok=True)
    atomic_json(conflict/'queue.json',{'config_sha256':'1'*64,'queue_sha256':queue_sha,
        'num_shards':1,'cases':[case for case,*_ in queue]})
    (conflict/'diagnosis_predictions.csv').write_text('stale,old\n',encoding='utf-8')
    try:
        production.bind_output(conflict,cfg_sha,queue_sha,1,queue)
        faults['old_config_mixture']='FAIL_ACCEPTED'
    except ValueError:
        faults['old_config_mixture']='PASS_REJECTED'
    faults['old_config_csv_removed']=not (conflict/'diagnosis_predictions.csv').exists()

    partial=RUNS/'production'/'fault_injection'/'incomplete_shard'
    partial.mkdir(parents=True,exist_ok=True)
    (partial/'diagnosis_predictions.csv').write_text('stale,partial\n',encoding='utf-8')
    production.bind_output(partial,cfg_sha,queue_sha,2,queue)
    atomic_json(partial/'shard0.json',{'status':'PARTIAL','config_sha256':cfg_sha,
        'queue_sha256':queue_sha,'num_shards':2,'shard_index':0,
        'case_ids':{queue[0][0]:'COMPLETE'}})
    sys.argv=[str(ENTRY),'--manifest',str(manifest_path),'--system-config',str(cfg),
        '--output-dir',str(partial),'--device','cuda:0','--num-shards','2','--merge']
    try:
        code=production.main()
    except (ValueError,FileNotFoundError):
        code=2
    partial_record=read_json(partial/'inference_record.json')
    faults['incomplete_shard_no_publish']=code==1 and partial_record['status']=='PARTIAL' \
        and not (partial/'diagnosis_predictions.csv').exists()

    case=queue[0][0]
    previous=read_json(E14/f'runs/acceptance/inference/cases/{case}/classification.json')
    generated=previous['synthetic_nifti']['path']
    receipt=read_json(Path(generated).parent/'receipt.json')
    source=Path(previous['source']['path'])
    fixtures=read_json(FIXTURES)['cases'][case]
    backend,weights=production.import_v5(cfg_record,RUNS/'production'/'fault_injection',torch.device('cuda:0'))
    images,bounds,roi,reason=production.classifier_inputs(source,Path(generated),None,backend,torch.device('cuda:0'))
    faults['invalid_roi_recognized']=roi is None and reason=='ROI_EMPTY' and len(bounds)==3
    predictor=production.Classifier(cfg_record,torch.device('cuda:0'))
    if cfg_record.get('fallback_strategy')=='same_model_global' and cfg_record['recommendation']!='System C':
        fallback_result=predictor.predict_global_only(images)
        fallback_name=cfg_record['recommendation']+' global-only'
    else:
        probability=predictor.system_c_probability(images)[0]
        fallback_result={'probability':probability,'predicted_label':int(probability>=.5)}
        fallback_name='System C'
    faults['invalid_roi_fallback_executes']=(roi is None and fallback_result['predicted_label'] in (0,1)
        and 0.<=fallback_result['probability']<=1. and fallback_name in ('System C',
            cfg_record['recommendation']+' global-only'))
    require(sha256(generated)==previous['synthetic_nifti']['sha256']
            and receipt['source']['sha256']==fixtures['source']['sha256'],
            'ROI fault audit altered the approved V5 artifact')

    if (RUNS/'production'/('final_'+group.replace(' ',''))/'inference_record.json').exists():
        final_output=RUNS/'production'/('final_'+group.replace(' ',''))
        before=read_json(final_output/'cases'/case/'classification.json')
        shard_path=final_output/'shard0.json'
        shard_path.unlink(missing_ok=True)
        final_manifest=RUNS/'production'/'authorization'/group.replace(' ','')/'manifest_fresh.json'
        result=subprocess.run([sys.executable,'-B',str(ENTRY),'--manifest',str(final_manifest),
            '--system-config',str(cfg),'--output-dir',str(final_output),'--device','cuda:0',
            '--num-shards','2','--shard-index','0','--resume'],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0',
                'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
        after=read_json(final_output/'cases'/case/'classification.json')
        faults['interrupted_recovery']=result.returncode==0 and before==after
    faults['overall']='PASS' if all(value is True or value=='PASS_REJECTED' for value in faults.values()) else 'FAIL'
    result={'status':faults['overall'],'at':now(),'candidate':group,'checks':faults,
        'scope':'JSON/shard fault injection and invalid-ROI classifier fallback path',
        'new_Test80_access':False}
    atomic_json(RESULTS/'inference_fault_audit.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','replay','fresh','faults','all_replay','parallel'))
    parser.add_argument('--group',default='')
    args=parser.parse_args()
    if args.mode=='prepare':
        for name in read_json(RESULTS/'selection_predeployment.json')['acceptance_candidates']:
            make_manifest(name)
        return 0
    if args.mode=='all_replay':
        return 0 if acceptance_candidates()['status']=='COMPLETE' else 1
    if args.mode=='parallel':
        print(json.dumps(concurrent_dual_card_replay(),ensure_ascii=False));return 0
    require(args.group!='','--group is required for this mode')
    if args.mode=='replay':
        print(json.dumps(run_manifest(args.group),ensure_ascii=False));return 0
    if args.mode=='fresh':
        print(json.dumps(fresh_final(args.group),ensure_ascii=False));return 0
    print(json.dumps(fault_audit(args.group),ensure_ascii=False));return 0


if __name__=='__main__':
    raise SystemExit(main())
