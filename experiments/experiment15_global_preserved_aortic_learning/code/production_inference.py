"""NCCT-only, manifest-authorized GPAL inference with frozen V5 and ROI logic."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from data import prepare
from frozen_local import FrozenLocal
from metrics import log_mean_probability
from model import RDeltaFusion
from prediction import amp, torch_runtime
from views import physical_view
from settings import (CONFIGS, E10, E11, E12, E13, E14, FLEXICT_SHA, PROTOCOL, RESULTS, ROOT, RUNS,
                      atomic_csv, atomic_json, geometry, read_json, require, sha256)

CASE_ID=re.compile(r'[A-Za-z0-9_-]{1,96}')
ACTIVE_CONFIG_SHA=None


def load_protocol_config(path=None):
    if path is None:
        frozen=CONFIGS/'final_system.json'
        path=frozen if frozen.is_file() else CONFIGS/'production_candidate.json'
    path=Path(path).resolve(strict=True)
    cfg=read_json(path)
    require(cfg.get('status')=='FROZEN' and cfg.get('phase') in ('CANDIDATE_FROZEN','FROZEN')
            and cfg.get('protocol_sha256')==sha256(PROTOCOL)
            and cfg.get('backbone_sha256')==FLEXICT_SHA,'E15 production system is not frozen or bound')
    require(cfg.get('recommendation') in ('G1','G2','G3','G4','G5','G6A','E14 G4','System C'),
            'unknown frozen primary system')
    for item in cfg.get('members',[]):
        weight=Path(item['path']).resolve(strict=True)
        require(str(weight)==item['path'] and sha256(weight)==item['sha256'],
                'frozen primary checkpoint identity differs')
        require(sha256(weight.with_name('config.json'))==item['config_sha256'],
                'frozen primary configuration identity differs')
    for name,item in cfg.get('fallback',{}).items():
        require(name in ('same_model_global','System C') and isinstance(item,dict),
                'unknown frozen ROI fallback')
        if name=='System C':
            for ref in item['members']:
                require(sha256(ref['path'])==ref['sha256'],'System C fallback checkpoint changed')
    return cfg,sha256(path)


def authorized_manifest(path,cfg,cfg_sha):
    manifest_path=Path(path).resolve(strict=True)
    manifest=read_json(manifest_path)
    require(manifest['status']=='AUTHORIZED' and manifest['config_sha256']==cfg_sha
            and manifest['protocol_sha256']==sha256(PROTOCOL)
            and manifest['allowed_tasks']==['NCCT_TO_V5_AORTA_CLASSIFICATION']
            and manifest['cases'] and isinstance(manifest['cases'],list),
            'manifest is not explicitly authorized for this frozen task')
    seen=set()
    queue=[]
    for row in manifest['cases']:
        case=row['case_id']
        source=Path(row['ncct_path']).resolve(strict=True)
        require(CASE_ID.fullmatch(case) and case not in seen and source.is_file()
                and source.suffix.lower() in ('.nii','.gz') and source.name.endswith(('.nii','.nii.gz')),
                'invalid or duplicate explicit NCCT manifest entry')
        require(not source.is_symlink() and sha256(source)==row['input_sha256'],
                'NCCT input identity changed since authorization')
        require(row['allowed_task']==manifest['allowed_tasks'][0],
                'case-level task authorization differs')
        seen.add(case)
        replay=row.get('verified_v5_replay')
        prior_reuse=row.get('verified_ncct_prior')
        if prior_reuse is not None:
            fixtures=read_json(E14/'configs/cold_fixtures.json')['cases']
            require(case in fixtures and fixtures[case]['source']['sha256']==row['input_sha256']
                    and prior_reuse.get('upstream_experiment')=='E14',
                    'NCCT prior replay is outside the approved E14 cold-start cases')
            previous=read_json(E14/f'runs/acceptance/inference/cases/{case}/classification.json')
            receipt_path=Path(previous['synthetic_nifti']['path']).parent/'receipt.json'
            receipt=read_json(receipt_path)
            require(previous['status']=='COMPLETE'
                    and previous['source']['sha256']==row['input_sha256']
                    and previous['generation_receipt_sha256']==prior_reuse['source_receipt_sha256']
                    and sha256(receipt_path)==prior_reuse['receipt_sha256']
                    and receipt['prior']['source']['sha256']==row['input_sha256']
                    and receipt['prior']['cache']['sha256']==prior_reuse['cache_sha256']
                    and sha256(receipt['prior']['cache']['path'])==prior_reuse['cache_sha256'],
                    'E14 NCCT prior receipt or cache changed')
        if replay is not None:
            fixtures=read_json(E14/'configs/cold_fixtures.json')['cases']
            require(case in fixtures and fixtures[case]['source']['sha256']==row['input_sha256']
                    and replay.get('upstream_experiment')=='E14',
                    'V5 replay is outside the preverified E14 cold-start cases')
            previous=read_json(E14/f'runs/acceptance/inference/cases/{case}/classification.json')
            receipt_path=Path(previous['synthetic_nifti']['path']).parent/'receipt.json'
            receipt=read_json(receipt_path)
            require(previous['status']=='COMPLETE' and receipt['started_from_raw_ncct']
                    and receipt['source']['sha256']==row['input_sha256']
                    and receipt['nifti']['sha256']==replay['sha256']
                    and previous['generation_receipt_sha256']==sha256(receipt_path)
                    and receipt['prior']['cache']['sha256']==replay['prior_sha256'],
                    'E14 V5 replay receipt or NCCT prior identity differs')
        queue.append((case,source,row['input_sha256'],replay,prior_reuse))
    body={'config_sha256':cfg_sha,'protocol_sha256':sha256(PROTOCOL),
          'cases':[{'case_id':c,'ncct_path':str(p),'input_sha256':h,'verified_v5_replay':r,
                    'verified_ncct_prior':prior}
                   for c,p,h,r,prior in queue],
          'allowed_tasks':manifest['allowed_tasks']}
    queue_sha=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return manifest_path,queue,queue_sha


def bind_output(output,config_sha,queue_sha,n_shards,queue):
    output.mkdir(parents=True,exist_ok=True)
    binding={'config_sha256':config_sha,'queue_sha256':queue_sha,'num_shards':n_shards,
             'cases':[case for case,*_ in queue]}
    path=output/'queue.json'
    with (output/'.queue.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if path.exists():
            if read_json(path)!=binding:
                (output/'diagnosis_predictions.csv').unlink(missing_ok=True)
                atomic_json(output/'inference_record.json',{'status':'PARTIAL',
                    'reason':'OUTPUT_BOUND_TO_DIFFERENT_CONFIG_OR_QUEUE',
                    'config_sha256':config_sha,'queue_sha256':queue_sha,'new_Test80_access':False})
                raise ValueError('output belongs to a different config or input queue')
        else:
            if (output/'diagnosis_predictions.csv').exists():
                (output/'diagnosis_predictions.csv').unlink()
                atomic_json(output/'inference_record.json',{'status':'PARTIAL',
                    'reason':'STALE_UNBOUND_CSV_REMOVED','config_sha256':config_sha,
                    'queue_sha256':queue_sha,'new_Test80_access':False})
            atomic_json(path,binding)


def source_record(source,source_sha):
    stat=source.stat()
    return {'path':str(source),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':source_sha}


def import_v5(cfg,output,device):
    upstream=read_json(E14/'results/audit.json')['upstream']
    expected=upstream['code_sha256']
    for source,digest in expected.items():
        if '/code/' in source and ('generation_v5.py' in source or '/v5/' in source):
            require(sha256(source)==digest,f'frozen V5 source changed: {source}')
    code=E11/'code'
    sys.path.insert(0,str(code))
    import runtime
    import generation_v5 as backend
    private=output/'runtime'
    private.mkdir(parents=True,exist_ok=True)
    runtime.G0=private
    backend.G0=private
    declared=upstream['weights']
    require(backend.PROTOCOL==cfg['generator']['protocol'],'frozen V5 protocol differs')
    return backend,declared


def classifier_inputs(source,generated,prior,backend,device):
    original=nib.load(source,mmap=True)
    synthetic=nib.load(generated,mmap=True)
    backend.verify_native(original,synthetic)
    volumes=[]
    bounds=None
    for image in (original,synthetic):
        ras=nib.as_closest_canonical(image)
        view,area=physical_view(ras.dataobj,ras.header.get_zooms()[:3])
        area=[list(x) for x in area]
        require(bounds is None or area==bounds,'NCCT and generated V5 classifier crops differ')
        bounds=area
        volumes.append(view)
    crop=geometry.slices(bounds)
    raw=np.stack([volume[crop] for volume in volumes])
    roi=None
    failure=None
    try:
        if prior is None or not prior.get('cache'):
            raise ValueError('ROI_EMPTY')
        cache=Path(prior['cache']['path'])
        require(sha256(cache)==prior['cache']['sha256'],'ROI cache checksum differs')
        with np.load(cache,allow_pickle=False) as values:
            mask,affine=values['mask'],values['affine']
        require(list(mask.shape)==prior['shape'] and int(mask.sum())==prior['mask_voxels']
                and backend.array_bytes_hash(mask)==prior['hard_mask_sha256'],
                'ROI prior content differs from frozen receipt')
        if not mask.any():
            raise ValueError('ROI_EMPTY')
        if mask.dtype!=np.bool_ or mask.ndim!=3 or affine.shape!=(4,4) or not np.isfinite(affine).all():
            raise ValueError('ROI_SPACE_MISMATCH')
        canonical=nib.as_closest_canonical(original)
        spacing=canonical.header.get_zooms()[:3]
        projected,projected_bounds=geometry.project_prior(mask,affine,canonical.shape,canonical.affine,spacing)
        if projected_bounds!=bounds:
            raise ValueError('ROI_SPACE_MISMATCH')
        weights,_=geometry.region_weights(projected,bounds)
        roi=weights[0]
        if roi.sum()<=0 or not np.isfinite(roi).all():
            raise ValueError('NO_EFFECTIVE_TOKEN_WEIGHT')
    except (ValueError,KeyError,TypeError) as error:
        failure=str(error) or 'ROI_CORRUPT_OR_MISSING'
        roi=None
    # ``prepare`` expects the audited two-channel token-weight layout.  The
    # production ROI is the first aorta channel, so retain its full 14x10x10
    # shape while providing an explicit zero second channel.
    prepare_weights=np.stack((roi,np.zeros_like(roi))) if roi is not None else None
    images,_=prepare(raw,bounds,prepare_weights,device)
    return images,bounds,roi,failure


class Classifier:
    def __init__(self,cfg,device):
        self.cfg=cfg
        self.device=device
        self.primary=cfg['recommendation']
        self.members=[]
        self.system_c=[]
        self.load_primary()

    def load_primary(self):
        if self.primary=='System C':
            return
        for item in self.cfg['members']:
            payload=torch.load(item['path'],map_location='cpu',weights_only=True,mmap=True)
            frozen=None
            if self.primary.startswith('G6'):
                base_ref=item['frozen_base']
                frozen=FrozenLocal(base_ref)
            if frozen is not None:
                frozen.local.load_state_dict(payload['model'],strict=True)
                model=frozen
            elif self.primary=='E14 G4':
                e14_model=__import__('settings').upstream(E14/'code/model.py','e15_production_e14_model')
                # E14 G4 retains the Absolute Feature Delta projection, so its
                # frozen architecture must match the checkpoint's saved feature
                # specification before strict state restoration.
                model=e14_model.RDeltaFusion(payload['config']['features'])
                model.load_state_dict(payload['model'],strict=True)
            else:
                model=RDeltaFusion(['aorta'])
                model.load_state_dict(payload['model'],strict=True)
            require(payload['step']==600 and payload['config']==read_json(Path(item['path']).with_name('config.json')),
                    'selected checkpoint payload and frozen config differ')
            self.members.append((item['seed'],model.to(self.device).eval()))
            del payload

    def load_system_c(self):
        if self.system_c:
            return
        audit=read_json(RESULTS/'audit.json')['system_c']['data']
        torch_runtime()
        from delta_fusion import DeltaFusionClassifier
        for seed in (503,1208,2026):
            ref=audit[f'classifier_{(503,1208,2026).index(seed)}']
            require(sha256(ref['path'])==ref['sha256'],'System C frozen member changed')
            payload=torch.load(ref['path'],map_location='cpu',weights_only=True,mmap=True)
            model=DeltaFusionClassifier()
            model.load_state_dict(payload['model'],strict=True)
            self.system_c.append((seed,model.to(self.device).eval()))
            del payload

    @torch.inference_mode()
    def system_c_probability(self,images):
        self.load_system_c()
        n,s,d=(x[None] for x in images)
        logits=[]
        with amp(self.device):
            for _,model in self.system_c:
                logits.append(float(model(n,s,d).float().item()))
        return float(np.mean(expit(np.asarray(logits,dtype=np.float64)))),logits

    @torch.inference_mode()
    def predict(self,images,roi_valid):
        if self.primary=='System C':
            p,z=self.system_c_probability(images)
            return {'probability':p,'predicted_label':int(p>=.5),'member_logits':z,
                    'system':'System C','threshold':.5,'fallback_reason':None}
        p_global=[]
        p_final=[]
        g_logits=[]
        with amp(self.device):
            for _,model in self.members:
                if isinstance(model,FrozenLocal):
                    global_logit,local_logit=model.components(*[x[None] for x in images],
                        torch.as_tensor(roi_valid[0],device=self.device)[None])
                    gp=float(expit(np.float64(global_logit.float().item())))
                    lp=float(expit(np.float64(local_logit.float().item())))
                    p_global.append(gp);p_final.append(.5*gp+.5*lp);g_logits.append(global_logit.float().item())
                else:
                    evidence=model.evidence(*[x[None] for x in images],
                        torch.as_tensor(roi_valid[0],device=self.device)[None])
                    if self.primary=='E14 G4':
                        full,global_logit,_=model.logits(evidence,dropout=False)
                    else:
                        full,global_logit,_,_=model.logits(evidence,bounded=(self.primary=='G5'),dropout=False)
                    p_global.append(float(expit(np.float64(global_logit.item()))))
                    p_final.append(float(expit(np.float64(full.item()))))
                    g_logits.append(float(global_logit.item()))
        return {'probability':float(np.mean(p_final,dtype=np.float64)),
            'predicted_label':int(np.mean(p_final,dtype=np.float64)>=.5),'global_probability':float(np.mean(p_global)),
            'global_member_logits':g_logits,'member_probabilities':p_final,'system':self.primary,'threshold':.5,
            'fallback_reason':None}

    @torch.inference_mode()
    def predict_global_only(self,images):
        probabilities=[];logits=[]
        with amp(self.device):
            for _,model in self.members:
                inputs=[value[None] for value in images]
                if isinstance(model,FrozenLocal):
                    encoded=model.encode_pair(*inputs)
                    evidence=model.base.pool_evidence(encoded,None)
                    logit=model.base.logits(evidence,dropout=False,global_only=True)[1]
                else:
                    evidence=model.evidence(*inputs,None)
                    logit=model.logits(evidence,dropout=False,global_only=True)[1]
                value=float(logit.float().item())
                logits.append(value);probabilities.append(float(expit(np.float64(value))))
        probability=float(np.mean(probabilities,dtype=np.float64))
        return {'probability':probability,'predicted_label':int(probability>=.5),
                'member_logits':logits,'member_probabilities':probabilities,
                'system':self.primary+' global-only','threshold':.5}


def generate_case(case,source,source_ref,case_dir,cfg,backend,weights,device,prior_reuse=None):
    target=case_dir/'generation'
    receipt_path=target/'receipt.json'
    if target.exists():
        saved=read_json(receipt_path)
        require(saved['source']==source_ref and saved['config_sha256']==ACTIVE_CONFIG_SHA
                and saved['status']=='COMPLETE' and sha256(saved['nifti']['path'])==saved['nifti']['sha256'],
                'resumed V5 artifact identity differs')
        return Path(saved['nifti']['path']),saved,True
    errors=[]
    for attempt in range(1,cfg['generation_attempts']+1):
        staging=Path(tempfile.mkdtemp(prefix='.generation-',dir=case_dir))
        try:
            prior_dir=case_dir/'priors'
            if prior_reuse is not None:
                previous=read_json(E14/f'runs/acceptance/inference/cases/{case}/classification.json')
                prior_receipt=Path(previous['synthetic_nifti']['path']).parent/'receipt.json'
                frozen_prior=read_json(prior_receipt)['prior']
                require(frozen_prior['source']==source_ref
                        and frozen_prior['cache']['sha256']==prior_reuse['cache_sha256']
                        and sha256(frozen_prior['cache']['path'])==prior_reuse['cache_sha256'],
                        'reused NCCT prior source identity differs')
                prior_dir.mkdir(parents=True,exist_ok=True)
                atomic_json(prior_dir/f'{case}.json',frozen_prior)
            pipeline=backend.V5Pipeline(device,weights,prior_dir)
            base,local,prior=pipeline.components(source,source_ref)
            image=pipeline.synthesis(base,local,gain=1.)
            staged=staging/f'{case}_enhance.nii.gz'
            pipeline.save(staged,image)
            backend.verify_native(nib.load(source,mmap=True),nib.load(staged,mmap=True))
            final=target/staged.name
            info={'status':'COMPLETE','case_id':case,'source':source_ref,
                  'config_sha256':ACTIVE_CONFIG_SHA,'protocol_sha256':sha256(PROTOCOL),
                  'weights':weights,'attempt':attempt,'started_from_raw_ncct':True,
                  'prior_reused_from_E14':prior_reuse is not None,
                  'prior':prior,'nifti':{'path':str(final),'sha256':sha256(staged),'size':staged.stat().st_size}}
            atomic_json(staging/'receipt.json',info)
            staging.replace(target)
            return final,info,False
        except Exception as error:
            errors.append(f'{type(error).__name__}: {error}')
        finally:
            if staging.exists():shutil.rmtree(staging)
    return None,{'status':'FAILED_GENERATION','errors':errors,'case_id':case},False


def trusted_replay(case,input_sha,replay):
    previous=read_json(E14/f'runs/acceptance/inference/cases/{case}/classification.json')
    generated=Path(previous['synthetic_nifti']['path']).resolve(strict=True)
    receipt_path=generated.parent/'receipt.json'
    receipt=read_json(receipt_path)
    source=Path(previous['source']['path']).resolve(strict=True)
    require(previous['status']=='COMPLETE' and previous['source']['sha256']==input_sha
            and previous['synthetic_nifti']['sha256']==replay['sha256']
            and receipt['nifti']['sha256']==replay['sha256']
            and sha256(generated)==replay['sha256']
            and receipt['prior']['cache']['sha256']==replay['prior_sha256']
            and sha256(receipt_path)==previous['generation_receipt_sha256'],
            'E14 verified V5 artifact changed')
    prior=receipt['prior']
    require(prior['source']['path']==str(source) and prior['source']['sha256']==input_sha,
            'verified E14 prior refers to another NCCT')
    return generated,receipt,True


def run_case(case,source,input_sha,replay,prior_reuse,output,cfg,cfg_sha,queue_sha,backend,weights,device):
    case_dir=output/'cases'/case
    case_dir.mkdir(parents=True,exist_ok=True)
    path=case_dir/'classification.json'
    with (case_dir/'.case.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        source_ref=source_record(source,input_sha)
        if path.exists():
            old=read_json(path)
            require(old['config_sha256']==cfg_sha and old['queue_sha256']==queue_sha
                    and old['source']==source_ref,'case restart belongs to another input or config')
            if old['status']=='COMPLETE':
                generated=old['synthetic_nifti']
                require(sha256(generated['path'])==generated['sha256'],'resumed synthetic image changed')
                return old
        for stale in case_dir.glob('.generation-*'):
            if stale.is_dir() and stale.parent==case_dir:shutil.rmtree(stale)
        alias_dir=case_dir/'source'
        alias_dir.mkdir(exist_ok=True)
        suffix='.nii.gz' if source.name.endswith('.nii.gz') else '.nii'
        alias=alias_dir/f'{case}_plain_0000{suffix}'
        if not alias.exists():alias.symlink_to(source)
        require(alias.is_symlink() and alias.resolve()==source,'internal NCCT alias identity differs')
        if replay is None:
            generated,receipt,reused=generate_case(case,alias,source_ref,case_dir,cfg,backend,weights,device,prior_reuse)
        else:
            generated,receipt,reused=trusted_replay(case,input_sha,replay)
        if generated is None:
            result={'status':'FAILED_GENERATION','case_id':case,'source':source_ref,
                'config_sha256':cfg_sha,'queue_sha256':queue_sha,'generation_errors':receipt['errors'],
                'classification_status':'NOT_RUN'}
            atomic_json(path,result)
            return result
        try:
            images,bounds,roi,reason=classifier_inputs(source,generated,receipt['prior'],backend,device)
        except Exception as error:
            reason='ROI_CORRUPT_OR_MISSING'
            images,bounds,roi,_=classifier_inputs(source,generated,None,backend,device)
        predictor=Classifier(cfg,device)
        if roi is not None:
            result=predictor.predict(images,(roi,bounds))
            fallback=None
        else:
            mode=cfg.get('fallback_strategy','System C')
            if mode=='same_model_global' and predictor.primary!='System C':
                result=predictor.predict_global_only(images)
                fallback=predictor.primary+' global-only'
            else:
                probability=predictor.system_c_probability(images)[0]
                result={'probability':probability,
                        'predicted_label':int(probability>=.5),
                        'system':'System C'}
                fallback='System C'
            result['fallback_reason']=reason
        payload={'status':'COMPLETE','classification_status':'COMPLETE','case_id':case,
            'source':source_ref,'config_sha256':cfg_sha,'queue_sha256':queue_sha,
            'synthetic_nifti':{'path':str(generated),'sha256':sha256(generated)},
            'generation_reused':reused,'roi_valid':roi is not None,'roi_failure':reason,
            'roi_weights_sha256':hashlib.sha256(np.ascontiguousarray(roi).view(np.uint8)).hexdigest() if roi is not None else None,
            'crop_bounds_dhw':bounds,'prediction':result,'fallback_system':fallback}
        atomic_json(path,payload)
        return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--system-config',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--num-shards',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--merge',action='store_true')
    args=parser.parse_args()
    system_config=Path(args.system_config).resolve() if args.system_config else (
        CONFIGS/'final_system.json' if (CONFIGS/'final_system.json').is_file()
        else CONFIGS/'production_candidate.json')
    cfg,cfg_sha=load_protocol_config(system_config)
    global ACTIVE_CONFIG_SHA
    ACTIVE_CONFIG_SHA=cfg_sha
    manifest,queue,queue_sha=authorized_manifest(args.manifest,cfg,cfg_sha)
    output=Path(args.output_dir).resolve()
    require(output.is_relative_to(RUNS/'production') and output==Path(args.output_dir).absolute(),
            'production output must be a new E15 run directory')
    require(0<=args.shard_index<args.num_shards,'invalid shard count')
    bind_output(output,cfg_sha,queue_sha,args.num_shards,queue)
    if args.merge:
        published=output/'diagnosis_predictions.csv'
        statuses={}
        for index in range(args.num_shards):
            shard_path=output/f'shard{index}.json'
            if not shard_path.is_file():
                published.unlink(missing_ok=True)
                atomic_json(output/'inference_record.json',{'status':'PARTIAL','reason':f'MISSING_SHARD_{index}',
                    'config_sha256':cfg_sha,'queue_sha256':queue_sha,'new_Test80_access':False})
                return 1
            part=read_json(shard_path)
            if not (part['queue_sha256']==queue_sha and part['config_sha256']==cfg_sha
                    and part['num_shards']==args.num_shards and part['shard_index']==index):
                published.unlink(missing_ok=True)
                atomic_json(output/'inference_record.json',{'status':'PARTIAL','reason':f'SHARD_PROVENANCE_{index}',
                    'config_sha256':cfg_sha,'queue_sha256':queue_sha,'new_Test80_access':False})
                return 1
            if not set(part['case_ids']).isdisjoint(statuses):
                published.unlink(missing_ok=True)
                atomic_json(output/'inference_record.json',{'status':'PARTIAL','reason':'OVERLAPPING_SHARDS',
                    'config_sha256':cfg_sha,'queue_sha256':queue_sha,'new_Test80_access':False})
                return 1
            statuses.update(part['case_ids'])
        if set(statuses)!={case for case,*_ in queue}:
            published.unlink(missing_ok=True)
            atomic_json(output/'inference_record.json',{'status':'PARTIAL','reason':'AUTHORIZED_CASE_COVERAGE_MISMATCH',
                'config_sha256':cfg_sha,'queue_sha256':queue_sha,'new_Test80_access':False})
            return 1
        rows=[]
        queue_by_case={case:(source,input_sha,replay,prior) for case,source,input_sha,replay,prior in queue}
        for case,*_ in queue:
            record=read_json(output/'cases'/case/'classification.json')
            require(record['status']==statuses[case],'case and shard status differ')
            source,input_sha,replay,prior_reuse=queue_by_case[case]
            require(record['config_sha256']==cfg_sha and record['queue_sha256']==queue_sha
                    and record['source']['path']==str(source) and record['source']['sha256']==input_sha
                    and sha256(source)==input_sha,
                    'case result source or frozen configuration changed before merge')
            if record['status']=='COMPLETE':
                synthetic=record['synthetic_nifti']
                require(sha256(synthetic['path'])==synthetic['sha256'],
                        'case V5 image changed before merge')
                pred=record['prediction'];rows.append({'case_id':case,'probability':pred['probability'],
                    'predicted_label':pred['predicted_label'],'system':pred.get('system'),
                    'fallback_system':record.get('fallback_system'),'roi_failure':record.get('roi_failure'),
                    'synthetic_nifti':record.get('synthetic_nifti',{}).get('path')})
        complete=len(rows)==len(queue)
        if complete:atomic_csv(published,rows)
        else:published.unlink(missing_ok=True)
        atomic_json(output/'inference_record.json',{'status':'COMPLETE' if complete else 'PARTIAL',
            'config_sha256':cfg_sha,'queue_sha256':queue_sha,'cases':[case for case,*_ in queue],
            'authorized_manifest_sha256':sha256(manifest),'new_Test80_access':False})
        return 0 if complete else 1
    backend,weights=import_v5(cfg,output,torch.device(args.device))
    torch_runtime();device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_bf16_supported():raise RuntimeError('inference requires BF16 PPU')
    subset=queue[args.shard_index::args.num_shards]
    results={}
    for case,source,source_sha,replay,prior_reuse in subset:
        result=run_case(case,source,source_sha,replay,prior_reuse,output,cfg,cfg_sha,queue_sha,backend,weights,device)
        results[case]=result['status']
        print(case,result['status'],flush=True)
    atomic_json(output/f'shard{args.shard_index}.json',{'status':'COMPLETE' if all(x=='COMPLETE' for x in results.values()) else 'PARTIAL',
        'config_sha256':cfg_sha,'queue_sha256':queue_sha,'shard_index':args.shard_index,
        'num_shards':args.num_shards,'case_ids':results,'device':str(device),'visible_device':os.environ.get('CUDA_VISIBLE_DEVICES')})
    if args.num_shards==1:
        args.merge=True
        args.manifest=manifest
        # Re-enter the merge path only after a complete, identity-bound shard is published.
        os.execv(sys.executable,[sys.executable,'-B',str(Path(__file__).resolve()),
            '--manifest',str(manifest),'--system-config',str(system_config),
            '--output-dir',str(output),'--device',str(device),
            '--num-shards','1','--merge'])
    return 0 if all(x=='COMPLETE' for x in results.values()) else 1


if __name__=='__main__':
    raise SystemExit(main())
