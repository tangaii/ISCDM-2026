"""NCCT-only inference through the frozen V5 pipeline and verified ensembles."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from audit import DEV, FIXTURES, expected_ncct
from calibration import transform
from data import prepare
from metrics import log_mean_probability
from prediction import amp, checkpoint, torch_runtime
from settings import (ARCHITECTURE, DATA, DHW, E10, E11, E13, E13_G4, FLEXICT, FLEXICT_SHA,
                      GRID, GROUPS, PREPROCESS, PROTOCOL, ROOT, RUNS, SEEDS, SYSTEM_C, V5_ROLES,
                      atomic_csv, atomic_json, check_ref, digest, drop, geometry, identity,
                      now, read_json, real_file, require, run_dir, sha256, upstream)
from views import physical_view

NAME = re.compile(r'([A-Za-z0-9-]+)_plain_0000\.nii(?:\.gz)?$')
DEPLOYMENT_UPSTREAM = tuple(E10/'code'/p for p in (
    'classifier/classification_metrics.py', 'v5/roi_e07_reference.py',
    'v5/openpyxl.py', 'v5/validate_robust_cta.py',
))


class InvalidROI(ValueError):
    pass


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def validated_config(file):
    file = Path(file).absolute()
    acceptance = ROOT/'configs/acceptance_system.json'
    final = ROOT/'configs/final_system.json'
    require(file in (acceptance, final), 'configuration is outside E14 frozen run artifacts')
    cfg = read_json(real_file(file, file))
    if file == acceptance:
        want = read_json(ROOT/'run_state.json')['deployment_probe_config_sha256']
        require(cfg['phase'] == 'ACCEPTANCE' and sha256(file) == want, 'changed deployment probe configuration')
    else:
        want = read_json(ROOT/'results/final_selection.json')['final_config_sha256']
        require(cfg['phase'] == 'FROZEN' and sha256(file) == want, 'changed formal deployment configuration')
    require(cfg['schema'] == 'e14.ncct-only.v1' and cfg['phase'] in ('ACCEPTANCE','FROZEN')
            and cfg['threshold'] == .5 and cfg['architecture'] == ARCHITECTURE
            and cfg['backbone_sha256'] == FLEXICT_SHA and cfg['preprocess'] == PREPROCESS
            and cfg['entrypoint'] == str(ROOT/'code/inference.py')
            and cfg['protocol_sha256'] == sha256(PROTOCOL) and cfg['data_audit_sha256'] == sha256(DEV),
            'unsupported or changed E14 deployment contract')
    audited = read_json(DEV)
    require(cfg['authorization'] == {'split':'val','source':audited['e13_audit'],
                                      'case_records_sha256':audited['splits']['val']['case_records_sha256']}
            and audited['cold_fixtures'] == cfg['cold_fixtures'], 'configuration is outside the research authorization')
    fixtures = read_json(check_ref(cfg['cold_fixtures'], FIXTURES))
    upstream = audited['upstream']
    require(cfg['upstream_code_sha256'] == upstream['code_sha256']
            and cfg['v5']['weights'] == upstream['weights'] and cfg['v5']['protocol'] == upstream['generator_protocol']
            and cfg['v5']['attempts'] == read_json(PROTOCOL)['deployment']['generation_attempts']
            and set(cfg['v5']['weights']) == {'flexict', *V5_ROLES}
            and cfg['system_c'] == upstream['system_c'] and cfg['e13_frozen'] == upstream['frozen_e13_g4'],
            'upstream V5, ROI, classifier or research identity differs')
    require(str(ROOT/'code/inference.py') in cfg['e14_code_sha256'], 'inference implementation is unbound')
    auxiliary = cfg['deployment_dependency_sha256']
    require(set(auxiliary)=={str(path) for path in DEPLOYMENT_UPSTREAM}, 'deployment dependency set differs')
    for path, h in (cfg['upstream_code_sha256'] | auxiliary | cfg['e14_code_sha256']).items():
        require(sha256(real_file(path,path)) == h, f'manifested source file changed {path}')
    config_c = read_json(check_ref(cfg['system_c'], SYSTEM_C))
    config_e13 = read_json(check_ref(cfg['e13_frozen'], E13_G4))
    require(cfg['v5']['weights']['flexict'] == {'path': str(FLEXICT), 'sha256': FLEXICT_SHA},
            'official backbone artifact is not the audited checkpoint')
    check_ref(cfg['v5']['weights']['flexict'], FLEXICT)
    for name, item in cfg['systems'].items():
        require(name in GROUPS and item['group'] == name and item['threshold'] == .5
                and item['combine'] == 'equal_seed_probabilities'
                and [m['seed'] for m in item['members']] == list(SEEDS)
                and all(m['group'] == name and m['fold'] is None and m['step']==600 for m in item['members']),
                'invalid E14 ensemble or checkpoint protocol')
        for member in item['members']:
            real_file(member['path'], run_dir(name,member['seed'])/'best.pt')
        scale = item['calibration']
        require(scale == {'kind':'raw'} or (scale['kind'] == 'positive_platt' and scale['status'] == 'FIT'
                and scale['slope'] > 0 and scale['threshold'] == .5 and np.isfinite([scale['slope'],scale['intercept']]).all()
                and scale['input_logit_clip'] == read_json(PROTOCOL)['calibration']['input_logit_clip']),
                'invalid frozen calibration parameters')
    if cfg['phase'] == 'FROZEN':
        require(cfg['primary'] in {*cfg['systems'], 'E13 G4'}, 'frozen primary unavailable')
        require(sha256(ROOT/'results/inference_acceptance.json')==cfg['acceptance_sha256'],
                'pipeline acceptance receipt changed after the freeze')
    require(sha256(ROOT/'results/selection_predeployment.json')==cfg['selection_sha256'],
            'deployment candidate selection record differs')
    return cfg, fixtures['cases'], config_c, config_e13


def authorized_queue(args, fixtures):
    def entry(path):
        path = path.absolute()
        match = NAME.fullmatch(path.name)
        require(match is not None and match.group(1) in fixtures, 'file is outside the frozen experiment NCCT allowlist')
        case = match.group(1)
        target = expected_ncct('val', case)
        private = RUNS/'acceptance/inputs'/target.name
        require(path in (target,private), 'NCCT input is outside the approved research locations')
        if path == private:
            require(path.is_symlink() and Path(os.readlink(path)) == target,
                    'fixture alias does not point directly to its approved NCCT')
        require(not target.is_symlink(), 'approved source path was replaced by a symlink')
        resolved = real_file(target, target)
        check_ref(fixtures[case]['source'], target)
        return case, resolved, fixtures[case]['source']

    if args.ncct is not None:
        source = [args.ncct]
    else:
        directory = args.input_dir.absolute()
        private = RUNS/'acceptance/inputs'
        require(directory in (DATA/'val/plain', private) and directory.resolve() == directory
                and directory.is_dir(), 'batch directory is outside the approved NCCT research locations')
        if directory == private:
            source = list(directory.iterdir())
            require(all(item.name in {expected_ncct('val', case).name for case in fixtures} for item in source),
                    'batch contains an unexpected or duplicate input identity')
        else:
            source = [directory/expected_ncct('val', case).name for case in fixtures]
    queue = sorted(entry(path) for path in source)
    require(queue and len({case for case, _, _ in queue}) == len(queue), 'empty or duplicate batch')
    return queue


@contextmanager
def locked(path):
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def rooted_output(path):
    path = path.absolute()
    resolved = path.resolve()
    require(path == resolved and resolved.is_relative_to(ROOT/'runs'),
            'research output must resolve inside E14 runs')
    return resolved


def bind_output(output, queue, cfg_sha, n):
    output.mkdir(parents=True, exist_ok=True)
    payload = {'config_sha256': cfg_sha, 'num_shards': n, 'case_ids': [case for case, _, _ in queue],
               'source_digests': {case: ref['sha256'] for case, _, ref in queue}}
    binding = output/'queue.json'
    with locked(output/'queue.lock'):
        if binding.exists():
            require(read_json(binding) == payload, 'batch directory belongs to a different config, inputs or sharding plan')
        else:
            atomic_json(binding, payload)
    return digest(payload)


def native_meta(image, values):
    data = image.dataobj
    return {'shape': list(image.shape), 'affine': image.affine.tolist(),
            'qform': image.get_qform().tolist(), 'qform_code': int(image.header['qform_code']),
            'sform': image.get_sform().tolist(), 'sform_code': int(image.header['sform_code']),
            'dtype': str(image.get_data_dtype()), 'hu_slope': float(getattr(data,'slope',1)),
            'hu_intercept': float(getattr(data,'inter',0)), 'finite_hu': bool(np.isfinite(values).all()),
            'hu_range': [float(values.min()), float(values.max())]}


def regional_mask(mask, affine, source):
    if mask.dtype != np.bool_ or mask.ndim != 3 or affine.shape != (4,4) or not np.isfinite(affine).all():
        raise InvalidROI('ROI_SPACE_MISMATCH')
    if not mask.any():
        raise InvalidROI('ROI_EMPTY')
    shape, canonical, spacing = geometry.canonical_geometry(source)
    spacing = np.asarray(spacing, dtype=np.float64)
    extent = (np.array(shape)-1)*spacing
    grid = np.array([max(1, round(float(e)/2.)+1) for e in extent])
    grid_spacing = np.where(grid > 1, extent/np.maximum(grid-1, 1), spacing)
    axis = canonical[:3,:3]/spacing*grid_spacing
    try:
        offset = np.linalg.solve(axis, affine[:3,3]-canonical[:3,3])
    except np.linalg.LinAlgError as err:
        raise InvalidROI('ROI_SPACE_MISMATCH') from err
    if (not np.allclose(affine[:3,:3], axis, atol=1e-4, rtol=0)
            or not np.allclose(affine[3], [0,0,0,1], atol=1e-7, rtol=0)
            or not np.allclose(offset, np.rint(offset), atol=1e-3, rtol=0)
            or np.any(np.rint(offset)<0) or np.any(np.rint(offset)+mask.shape > grid)):
        raise InvalidROI('ROI_SPACE_MISMATCH')
    projected, bounds = geometry.project_prior(mask, affine, shape, canonical, spacing)
    if not projected.any():
        raise InvalidROI('ROI_OUTSIDE_CLASSIFIER_CROP')
    return projected, bounds


def checked_weights_for_grid(mask, bounds):
    if mask.dtype != np.bool_ or mask.shape != DHW:
        raise InvalidROI('ROI_SPACE_MISMATCH')
    count = int(mask.sum())
    inside = int(mask[geometry.slices(bounds)].sum())
    if not count or inside != count:
        raise InvalidROI('ROI_OUTSIDE_CLASSIFIER_CROP' if count else 'ROI_EMPTY')
    reshaped = tuple(v for n in GRID for v in (n, 16))
    aorta = mask.reshape(reshaped).mean(axis=(1,3,5), dtype=np.float32)
    validate_token_grid(aorta)
    try:
        full, counts = geometry.region_weights(mask, bounds)
    except ValueError:
        full, counts = np.stack((aorta, np.zeros_like(aorta))), [count, 0]
    return full, counts


def validate_token_grid(aorta):
    if aorta.shape != GRID or not np.isfinite(aorta).all() or (aorta < 0).any() or aorta.sum() <= 0:
        raise InvalidROI('NO_EFFECTIVE_TOKEN_WEIGHT')


def weights_from_prior(prior, source, source_ref, expected, output, case, view_bounds):
    path = output/'priors'/f'{case}.npz'
    try:
        if (prior['source'] != source_ref or prior['segmentation']['weights'] != expected
                or prior['segmentation']['version'] != 'totalsegmentator-2.11.0-aorta-fast-on-E07-2mm-NCCT-v1'):
            raise InvalidROI('ROI_SOURCE_OR_MODEL_MISMATCH')
        with np.load(check_ref(prior['cache'], path), allow_pickle=False) as arrays:
            mask, affine = arrays['mask'], arrays['affine']
        if (list(mask.shape) != prior['shape'] or not np.array_equal(affine, prior['affine'])
                or int(np.sum(mask)) != prior['mask_voxels'] or array_sha(mask) != prior['hard_mask_sha256']):
            raise InvalidROI('ROI_SPACE_OR_CONTENT_MISMATCH')
    except InvalidROI:
        raise
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise InvalidROI('ROI_CORRUPT_OR_MISSING') from e
    projected, bounds = regional_mask(mask, affine, source)
    if bounds != view_bounds:
        raise InvalidROI('ROI_SPACE_MISMATCH')
    weights, counts = checked_weights_for_grid(projected, bounds)
    return weights, counts


def prepared_views(source, generated, backend):
    original, synthetic = nib.load(source, mmap=True), nib.load(generated, mmap=True)
    backend.verify_native(original, synthetic)
    views, metadata, bounds = {}, {}, {}
    for key, image in (('ncct',original),('v5',synthetic)):
        decoded = np.asanyarray(image.dataobj)
        metadata[key] = native_meta(image, decoded)
        require(metadata[key]['finite_hu'], f'nonfinite native {key} HU')
        ras = nib.as_closest_canonical(image)
        actual, region = physical_view(ras.dataobj, ras.header.get_zooms()[:3])
        views[key], bounds[key] = actual, [list(pair) for pair in region]
        del ras, decoded
    require(bounds['ncct'] == bounds['v5'], 'V5 differs from NCCT classifier grid')
    b = bounds['ncct']
    crop = geometry.slices(b)
    raw = np.stack([a[crop] for a in views.values()])
    return original, raw, b, metadata, {name: array_sha(view) for name,view in views.items()}


class Deployment:
    def __init__(self, config, system_c, e13, device, output):
        self.cfg = config
        self.system_c = system_c
        self.e13_config = e13
        self.device = device
        self.output = output
        self.e14_models = {}
        self.e13_models = None
        self.c_models = None
        self.v5_model = None
        sys.path.insert(0, str(E11/'code'))
        import final_inference as e11
        import generation_v5 as backend
        import runtime
        self.e11 = e11
        self.backend = backend
        private = output/'runtime'
        private.mkdir(exist_ok=True)
        runtime.G0, backend.G0 = private, private
        require(backend.PROTOCOL == config['v5']['protocol'], 'frozen backend effective V5 protocol differs')
        self.v5_weights = {k:config['v5']['weights'][k] for k in V5_ROLES}
        self.prior_weights = {k:self.v5_weights[k] for k in ('totalseg_crop','totalseg_fast')}

    def v5(self):
        if self.v5_model is None:
            self.v5_model = self.backend.V5Pipeline(self.device, self.v5_weights, self.output/'priors')
            # V5 configures its own numeric backend. Classification restores its own
            # float32 matmul setting below while leaving the V5 path unchanged.
            require(self.v5_model.gain == 1., 'frozen V5 gain differs')
        torch.set_float32_matmul_precision('high')
        return self.v5_model

    def generation(self, case, source, ref, case_dir, cfg_sha, resume):
        target = case_dir/'generation'
        body = {'source': ref, 'config_sha256': cfg_sha, 'weights': self.v5_weights,
                'protocol': self.cfg['v5']['protocol'], 'case_id': case}
        if target.exists():
            require(resume, 'reuse requires --resume')
            receipt = read_json(target/'receipt.json')
            require(all(receipt[k] == v for k,v in body.items()), 'previous generation identity differs')
            artifact = check_ref(receipt['nifti'], target/f'{case}_enhance.nii.gz')
            self.backend.verify_native(nib.load(source,mmap=True), nib.load(artifact,mmap=True))
            return artifact, receipt, True
        failures = []
        for attempt in range(1, self.cfg['v5']['attempts']+1):
            staging = Path(tempfile.mkdtemp(prefix='.generation-', dir=case_dir))
            try:
                pipeline = self.v5()
                base, local, prior = pipeline.components(source, ref)
                image = pipeline.synthesis(base, local, gain=1.)
                stage_file = staging/f'{case}_enhance.nii.gz'
                pipeline.save(stage_file, image)
                self.backend.verify_native(nib.load(source,mmap=True), nib.load(stage_file,mmap=True))
                values = np.asanyarray(image.dataobj)
                info = native_meta(image, values)
                require(info['finite_hu'], 'nonfinite generated HU')
                final = target/stage_file.name
                record = {**body, 'status':'COMPLETE','started_from_raw_ncct':True,
                          'backend_prior_built_for_ncct':True, 'nifti':{**identity(stage_file,sha256(stage_file)),'path':str(final)},
                          'native':info, 'prior':prior, 'attempt':attempt, 'earlier_attempt_errors':failures,
                          'native_hu_sha256_f_xyz': self.backend.array_bytes_hash(values, order='F'), 'finished':now()}
                atomic_json(staging/'receipt.json', record)
                staging.replace(target)
                print(case, 'V5 generated', final, flush=True)
                return final, record, False
            except Exception as failure:
                failures.append(f'{type(failure).__name__}: {failure}')
                print(case, 'V5 attempt', attempt, failures[-1], flush=True)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return None, {**body, 'status':'FAILED_GENERATION','attempt_errors':failures}, False

    def load_e14(self, group):
        if group not in self.e14_models:
            self.e14_models[group] = [(ref['seed'], checkpoint(Path(ref['path']),self.device,ref)[0])
                                      for ref in self.cfg['systems'][group]['members']]
        return self.e14_models[group]

    def load_e13(self):
        if self.e13_models is None:
            cfg = self.e13_config
            for name, sha in cfg['source_code_sha256'].items():
                source = E13/'code'/name
                require(sha256(real_file(source,source)) == sha, 'frozen E13 source differs')
            for source, sha in cfg['upstream_classifier_code'].items():
                require(sha256(real_file(source,source)) == sha, 'frozen E13 classifier source differs')
            require(sha256(E13/'configs/protocol.json') == cfg['training_protocol_sha256']
                    and cfg['system']=='G4' and cfg['threshold']==.5 and cfg['fusion']=='equal probabilities'
                    and cfg['generator']=='V5' and cfg['prior_weights']==self.prior_weights
                    and cfg['v5_weights_sha256']=={k:self.v5_weights[k]['sha256'] for k in ('v2','v4','v5_refiner')}
                    and cfg['official_flexict']['sha256']==FLEXICT_SHA, 'frozen E13 model identity differs')
            model_cls = upstream(E13/'code/model.py', 'e13_model').AAER
            self.e13_models = []
            for ref in cfg['members']:
                p = check_ref(ref)
                c = p.with_name('config.json')
                require(sha256(c)==ref['config_sha256'], 'E13 member config differs')
                record = torch.load(p,map_location='cpu',weights_only=True,mmap=True)
                spec = read_json(c)
                require(record['step']==600 and record['config']==spec and spec['group']=='G4'
                        and spec['source_protocol_sha256']==cfg['training_protocol_sha256']
                        and spec['seed']==ref['seed'] and spec['backbone_sha256']==FLEXICT_SHA,
                        'frozen E13 checkpoint signature differs')
                net = model_cls(spec['features'])
                net.load_state_dict(record['model'], strict=True)
                del record
                drop(p)
                self.e13_models.append((ref['seed'],net.to(self.device).eval()))
        return self.e13_models

    def load_system_c(self):
        if self.c_models is None:
            cfg, values = self.e11.verify_config(Path(self.cfg['system_c']['path']))
            require(cfg == self.system_c and cfg['classifier']['calibration']['kind']=='raw'
                    and cfg['classifier']['calibration']['threshold']==.5, 'System C calibration changed')
            models = self.e11.load_classifiers(cfg, values, self.device)
            self.c_models = [(member['seed'],net) for member,net in zip(cfg['classifier']['members'],models,strict=True)]
        return self.c_models

    @torch.inference_mode()
    def classify_group(self, group, images, roi, *, base_only=False):
        torch.set_float32_matmul_precision('highest')
        self_device = self.device
        config = self.cfg['systems'].get(group, {})
        calibrated = config.get('calibration', {'kind':'raw'})
        n,s,d = [x[None] for x in images]
        if group == 'System C':
            members = self.load_system_c()
            with amp(self_device):
                logits = {str(seed):float(model(n,s,d).float().item()) for seed,model in members}
        elif group == 'E13 G4':
            require(roi is not None and roi[1].sum() > 0, 'E13 prior requires usable aorta and peri-aorta weights')
            p = torch.as_tensor(roi,device=self_device,dtype=torch.float32)[None]
            with amp(self_device):
                logits = {str(seed):float(model(n,s,p)[0].float().item()) for seed,model in self.load_e13()}
        else:
            p = None if roi is None or base_only else torch.as_tensor(roi[0],device=self_device)[None]
            members = self.load_e14(group)
            with amp(self_device):
                logits = {str(seed):float(model(n,s,d,p).item()) for seed,model in members}
        member_z = list(logits.values())
        raw = float(expit(np.asarray(member_z,dtype=np.float64)).mean())
        logit = float(log_mean_probability(member_z))
        z = logit
        if not base_only and calibrated['kind'] == 'positive_platt':
            z = float(transform(z,calibrated))
        probability = raw if base_only or calibrated['kind']=='raw' else float(expit(z))
        return {'system':group, 'logits':logits, 'raw_probability':raw, 'stable_log_odds':logit,
                'probability':probability, 'final_logit':z, 'predicted_label':int(probability>=.5),
                'threshold':.5, 'calibration':'raw' if base_only else calibrated['kind'],
                'mode':'global_only' if base_only else 'full'}

    def classify(self, group, images, roi, reason, *, probe_g1=False):
        has_roi = group == 'E13 G4' or group in self.cfg['systems'] and group != 'G1'
        if group == 'E13 G4' and roi is not None and roi[1].sum() <= 0:
            roi, reason = None, 'NO_EFFECTIVE_PERI_TOKEN_WEIGHT'
        if roi is not None or not has_roi:
            return self.classify_group(group, images, roi) | {'fallback_reason':None, 'fallback_system':None}
        mode = self.cfg['systems'].get(group, {}).get('fallback') or 'System C'
        if mode == 'same_model_raw_base':
            values = self.classify_group(group, images, None, base_only=True)
            fallback = group+' raw global path'
        else:
            if mode == 'G1_if_independently_accepted_else_System_C':
                fallback = 'G1' if probe_g1 else 'System C'
            else:
                fallback = mode
            values = self.classify_group(fallback, images, None)
        return values | {'fallback_reason':reason, 'fallback_system':fallback}

    def case(self, case, source, ref, cfg_sha, queue_sha, case_dir, resume):
        check_ref(ref, source, content=False)
        destination, generated, reused = self.generation(case,source,ref,case_dir,cfg_sha,resume)
        result = {'case_id':case,'source':ref,'config_sha256':cfg_sha,'queue_sha256':queue_sha,'at':now(),
                  'generation_status':generated['status'],'generation_reused':reused,
                  'fallback_reason':None,'fallback_system':None}
        primary = self.cfg['primary']
        if destination is None:
            return result | {'classification_status':'SKIPPED_GENERATION_FAILED','status':'FAILED_GENERATION',
                             'attempt_errors':generated['attempt_errors']}
        original, raw, bounds, metadata, view_shas = prepared_views(source,destination,self.backend)
        roi = counts = reason = None
        try:
            roi, counts = weights_from_prior(generated['prior'],original,ref,self.prior_weights,self.output,case,bounds)
        except InvalidROI as e:
            reason = str(e)
        images, _ = prepare(raw,bounds,None,self.device)
        comparison = {}
        fallback_probes = {}
        g1_fallback_probes = {}
        if self.cfg['phase'] == 'ACCEPTANCE':
            for label in dict.fromkeys([*self.cfg['probe_groups'],'System C','E13 G4']):
                comparison[label] = self.classify(label,images,roi,reason)
            # The same input and loaded weights exercise the actual patient routing after prior rejection.
            for label in self.cfg['probe_groups']:
                if label != 'G1':
                    fallback_probes[label] = {failure:self.classify(label,images,None,failure)
                                              for failure in ('ROI_EMPTY','ROI_OUTSIDE_CLASSIFIER_CROP',
                                                              'NO_EFFECTIVE_TOKEN_WEIGHT','ROI_SPACE_MISMATCH')}
                    if self.cfg['systems'][label]['fallback']=='G1_if_independently_accepted_else_System_C':
                        g1_fallback_probes[label] = {failure:self.classify(label,images,None,failure,probe_g1=True)
                                                    for failure in fallback_probes[label]}
            classification = comparison[primary]
        else:
            classification = self.classify(primary,images,roi,reason)
        drop(source)
        drop(destination)
        return {**result, 'status':'COMPLETE','classification_status':'COMPLETE',
                'synthetic_nifti':generated['nifti'], 'native_ncct_and_v5':metadata,'generation_receipt_sha256':sha256(destination.parent/'receipt.json'),
                'crop_bounds_dhw':bounds,'view_hu_sha256':view_shas, 'roi_valid':roi is not None,
                'roi_source_sha256':generated['prior']['source']['sha256'],
                'source_prior_mask_sha256':generated['prior']['hard_mask_sha256'],
                'prior_model':generated['prior']['segmentation'],'roi_voxels':counts,
                'region_weights_sha256':array_sha(roi) if roi is not None else None,
                'aorta_weights_sha256':array_sha(roi[0]) if roi is not None else None,
                'fallback_reason':classification['fallback_reason'],'fallback_system':classification['fallback_system'],
                'prediction':classification,'comparisons':comparison,'fallback_probes':fallback_probes,
                'g1_fallback_probes':g1_fallback_probes}


def cached_case(path, case, config_sha, queue_sha, source):
    record = read_json(path)
    require(record['case_id']==case and record['config_sha256']==config_sha
            and record['queue_sha256']==queue_sha and record['source']==source, 'stale classification record')
    if record['status'] == 'COMPLETE':
        target = path.parent/'generation'/f'{case}_enhance.nii.gz'
        check_ref(record['synthetic_nifti'],target)
        require(record['generation_receipt_sha256']==sha256(target.parent/'receipt.json'),
                'generation receipt changed since classification')
    return record


def work(args, queue, config_sha, queue_sha, cfg, system_c, e13, output):
    shard_file = output/f'shard{args.shard_index}.json'
    device = torch.device(args.device)
    torch_runtime()
    require(device.type == 'cuda' and torch.cuda.is_bf16_supported(), 'deployment needs a BF16 PPU')
    subset = queue[args.shard_index::args.num_shards]
    job = Deployment(cfg,system_c,e13,device,output)
    results, reused = {}, []
    for case, source, ref in subset:
        case_dir = output/'cases'/case
        case_dir.mkdir(parents=True,exist_ok=True)
        with locked(case_dir/'case.lock'):
            path = case_dir/'classification.json'
            if path.exists():
                require(args.resume, 'existing case requires --resume')
                previous = cached_case(path,case,config_sha,queue_sha,ref)
                if previous['status']=='COMPLETE':
                    reused.append(case)
                    results[case]=previous['status']
                    continue
            if args.resume:
                for directory in case_dir.glob('.generation-*'):
                    if directory.is_dir() and directory.parent == case_dir and not directory.is_symlink():
                        shutil.rmtree(directory)
            record = job.case(case,source,ref,config_sha,queue_sha,case_dir,args.resume)
            atomic_json(path,record)
            results[case] = record['status']
            print(case, record['status'], flush=True)
    atomic_json(shard_file, {'config_sha256':config_sha,'queue_sha256':queue_sha,'num_shards':args.num_shards,
                             'shard':args.shard_index,'statuses':results,'reused_complete':reused,
                             'device':args.device,'visible_device':os.environ.get('CUDA_VISIBLE_DEVICES'),
                             'at':now()})
    return 0 if all(s == 'COMPLETE' for s in results.values()) else 1


def merge(args, queue, config_sha, queue_sha, output):
    completed = {}
    records = {}
    for i in range(args.num_shards):
        expected = {case:src for case,_,src in queue[i::args.num_shards]}
        saved = read_json(output/f'shard{i}.json')
        require((saved['config_sha256'],saved['queue_sha256'],saved['shard'],saved['num_shards'])
                == (config_sha,queue_sha,i,args.num_shards)
                and set(saved['statuses']) == set(expected) and set(expected).isdisjoint(records),
                'invalid or overlapping persisted shard partition')
        for case,src in expected.items():
            record = cached_case(output/'cases'/case/'classification.json',case,config_sha,queue_sha,src)
            require(record['status'] == saved['statuses'][case], 'case and shard statuses differ')
            records[case] = record
            if record['status'] == 'COMPLETE':
                prediction = record['prediction']
                completed[case] = {'case_id':case,'probability':prediction['probability'],
                                   'predicted_label':prediction['predicted_label'],
                                   'fallback_reason':record['fallback_reason'],'fallback_system':record['fallback_system'],
                                   'generation_status':record['generation_status'],
                                   'classification_status':record['classification_status'],
                                   'generation_path':record['synthetic_nifti']['path']}
    expected_ids = [case for case,_,_ in queue]
    require(set(records)==set(expected_ids), 'shard queue has omissions')
    if len(completed)==len(records):
        atomic_csv(output/'diagnosis_predictions.csv',[completed[case] for case in expected_ids])
    status = 'COMPLETE' if len(completed)==len(records) else 'PARTIAL'
    atomic_json(output/'inference_record.json', {'status':status,'cases':expected_ids,
                'config_sha256':config_sha, 'queue_sha256':queue_sha, 'num_shards':args.num_shards,
                'generation_and_classification':{case:[r['generation_status'],r['classification_status']]
                                               for case,r in records.items()}})
    print(status, len(completed), '/',len(records), flush=True)
    return 0 if status=='COMPLETE' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ncct', type=Path)
    source.add_argument('--input-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--merge', action='store_true')
    args = parser.parse_args()
    require(0 <= args.shard_index < args.num_shards, 'invalid shard index or count')
    cfg, fixtures, system_c, e13 = validated_config(args.config)
    config_sha = sha256(args.config)
    queue = authorized_queue(args, fixtures)
    output = rooted_output(args.output_dir)
    queue_sha = bind_output(output,queue,config_sha,args.num_shards)
    if args.merge:
        return merge(args,queue,config_sha,queue_sha,output)
    result = work(args,queue,config_sha,queue_sha,cfg,system_c,e13,output)
    if args.num_shards == 1:
        return merge(args,queue,config_sha,queue_sha,output)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
