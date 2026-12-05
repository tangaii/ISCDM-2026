"""Cold generation parity, prior failures, recovery and two-shard acceptance."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch

from audit import FIXTURES, expected_ncct
from calibration import apply
from data import prepare, samples
from inference import (Deployment, InvalidROI, checked_weights_for_grid, prepared_views, regional_mask,
                       validate_token_grid, validated_config, weights_from_prior)
from metrics import checked_rows, combine
from prediction import torch_runtime
from selection import ACCEPTANCE, FINAL, TRIAL
from settings import (DATA, DHW, GRID, PROTOCOL, RESULTS, ROOT, RUNS, SEEDS,
                      append_summary, atomic_json, check_ref, now, read_json,
                      require, rows, sha256)

BASE = RUNS/'acceptance'
OUT = BASE/'inference'
INPUTS = BASE/'inputs'
BEFORE = BASE/'before_resume.json'


def fixtures():
    return read_json(FIXTURES)['cases']


def file_for(case, name):
    return OUT/'cases'/case/name


def verify_raw_fixtures():
    path = DATA/'val/plain'
    require(path.resolve() == path, 'Val40 source parent is redirected')
    expected = {}
    for case, item in fixtures().items():
        from_audit = expected_ncct('val',case)
        require(not from_audit.is_symlink(), 'Val40 cold input is not the exact original file')
        expected[from_audit.name] = check_ref(item['source'],from_audit)
    return expected


def prepare_fixtures():
    out = verify_raw_fixtures()
    INPUTS.mkdir(parents=True, exist_ok=True)
    for name, path in out.items():
        alias = INPUTS/name
        if alias.is_symlink():
            require(Path(os.readlink(alias)) == path, 'cold fixture points to a different raw input')
        else:
            require(not alias.exists(), 'cold fixture location is already occupied')
            alias.symlink_to(path)
    require(set(p.name for p in INPUTS.iterdir()) == set(out), 'unexpected path in cold fixtures')
    print('cold NCCT fixtures', sorted(fixtures()), flush=True)


def cmd(shards=2):
    return [sys.executable,'-B','code/inference.py','--input-dir',str(INPUTS),
            '--output-dir',str(OUT),'--config',str(TRIAL),'--num-shards',str(shards)]


def prepare_resume():
    completed = sorted(fixtures())
    saved = {}
    for case in completed:
        source = file_for(case,'classification.json')
        value = read_json(source)
        require(value['status']=='COMPLETE' and not value['generation_reused'], 'fresh process did not generate both cold fixtures')
        generation = file_for(case,'generation/receipt.json')
        generation_out = check_ref(value['synthetic_nifti'],generation.parent/f'{case}_enhance.nii.gz')
        saved[case] = {'classification':value,'classification_sha256':sha256(source),
                       'nifti_sha256':sha256(generation_out),'receipt_sha256':sha256(generation),
                       'nifti_mtime_ns':generation_out.stat().st_mtime_ns, 'nifti_inode':generation_out.stat().st_ino}
    first = completed[0]
    atomic_json(BEFORE, {'fresh_shards':{str(i):read_json(OUT/f'shard{i}.json') for i in range(2)},
                         'cases':saved, 'replay_classification_after_generation':first})
    (OUT/'cases'/first/'classification.json').unlink()
    print('removed one E14 classification record to exercise recovery after completed generation',first,flush=True)


def verify_roi_validators():
    shape = (2,2,2)
    source = nib.Nifti1Image(np.zeros(shape,dtype=np.int16),np.eye(4))
    mask = np.zeros(DHW,dtype=bool)
    mask[0,0,0]=True
    cases = {
        'ROI_EMPTY': lambda:regional_mask(np.zeros(shape,dtype=bool),np.eye(4),source),
        'ROI_SPACE_MISMATCH': lambda:regional_mask(np.ones(shape,dtype=bool),np.eye(4)*2,source),
        'ROI_OUTSIDE_CLASSIFIER_CROP': lambda:checked_weights_for_grid(mask,[[16,208],[16,144],[16,144]]),
        'NO_EFFECTIVE_TOKEN_WEIGHT': lambda:validate_token_grid(np.zeros(GRID,dtype=np.float32)),
    }
    observed = {}
    for reason, probe in cases.items():
        try:
            probe()
        except InvalidROI as exc:
            require(str(exc)==reason, f'ROI guard used incorrect reason for {reason}')
            observed[reason]='PASS'
        else:
            raise ValueError(f'ROI guard accepted invalid geometry or weights: {reason}')
    return observed


def verify_generation_failure():
    case = sorted(fixtures())[0]
    original = expected_ncct('val',case)
    ref = fixtures()[case]['source']
    calls = []
    loader = Deployment.__new__(Deployment)
    loader.cfg = {'primary':'G4', 'v5':{'protocol':{'test':'injected provider failure'},
                        'attempts':read_json(PROTOCOL)['deployment']['generation_attempts']}}
    loader.v5_weights = {}

    def failed_provider():
        calls.append(True)
        raise RuntimeError('injected V5 provider failure')

    loader.v5 = failed_provider
    with TemporaryDirectory(prefix='.generation-failure-probe-',dir=BASE) as work:
        record = loader.case(case,original,ref,'failure-probe','failure-probe',Path(work),True)
        require(record['status']=='FAILED_GENERATION' and record['generation_status']=='FAILED_GENERATION'
                and record['classification_status']=='SKIPPED_GENERATION_FAILED'
                and record['fallback_system'] is None and 'prediction' not in record
                and len(calls)==loader.cfg['v5']['attempts'] and not any(Path(work).iterdir()),
                'failed generation produced samples or bypassed its retry rules')
    return {'status':'PASS','injected_failure':True,'attempts':len(calls),
            'classification_status':record['classification_status'],'fabricated_prediction':False}


def verified_split_replay(config):
    prior=read_json(BEFORE)
    replaced=prior['replay_classification_after_generation']
    proofs={}
    for card,saved in prior['fresh_shards'].items():
        require(saved['visible_device']==card and saved['shard']==int(card)
                and not saved['reused_complete'], 'cold generation did not execute fresh on two distinct PPUs')
    for case,before in prior['cases'].items():
        source=file_for(case,'classification.json')
        result = read_json(source)
        generation = file_for(case,'generation/receipt.json')
        image = check_ref(result['synthetic_nifti'],generation.parent/f'{case}_enhance.nii.gz')
        detail = read_json(generation)
        require(sha256(image)==before['nifti_sha256'] and sha256(generation)==before['receipt_sha256']
                and image.stat().st_ino==before['nifti_inode'] and image.stat().st_mtime_ns==before['nifti_mtime_ns'],
                'resume repeated complete V5 generation')
        require(result['comparisons']==before['classification']['comparisons']
                and result['fallback_probes']==before['classification']['fallback_probes']
                and result['g1_fallback_probes']==before['classification']['g1_fallback_probes'],
                'reopened classifiers did not reproduce live predictions')
        require(result['generation_reused']==(case==replaced), 'resume did not replay only the incomplete classification')
        require(detail['status']=='COMPLETE' and detail['started_from_raw_ncct'] and detail['backend_prior_built_for_ncct']
                and detail['protocol']==config['v5']['protocol'] and detail['source']==fixtures()[case]['source']
                and detail['weights']=={k:v for k,v in config['v5']['weights'].items() if k!='flexict'},
                'cold generation chain, source or weights differ')
        require(detail['prior']['source']==fixtures()[case]['source']
                and detail['prior']['cache']['path']==str(OUT/'priors'/f'{case}.npz')
                and result['roi_source_sha256']==fixtures()[case]['source']['sha256']
                and result['roi_valid'], 'cold prior did not originate from the fixture NCCT')
        proofs[case]={'generation':detail,'classify':result,'resumed_after_generation':case==replaced}
    for i in range(2):
        shard=read_json(OUT/f'shard{i}.json')
        want = sorted(case for case in shard['statuses'] if case!=replaced)
        require(shard['reused_complete']==want, 'completed shard item was not skipped')
    subprocess.run([*cmd(),'--merge'],cwd=ROOT,check=True)
    manifest=read_json(OUT/'inference_record.json')
    output=rows(OUT/'diagnosis_predictions.csv')
    require(manifest['status']=='COMPLETE' and manifest['cases']==sorted(fixtures())
            and [r['case_id'] for r in output]==sorted(fixtures()), 'merge failed exact batch membership')
    return proofs, manifest


def array_difference(left,right):
    require(left.shape==right.shape,'compare preprocessing on different grids')
    difference=np.abs(left.astype(np.float64)-right)
    return {'max_abs':float(difference.max()),'mean_abs':float(difference.mean()),
            'changed_n':int(np.count_nonzero(difference))}


def localization(case,sample,generation):
    recorded = sample['v5_origin']
    stored = recorded.get('native')
    results = {}
    if stored and Path(stored['path']).is_file():
        path = check_ref(stored)
        fresh = Path(generation['nifti']['path'])
        original = np.asanyarray(nib.load(path,mmap=True).dataobj)
        new = np.asanyarray(nib.load(fresh,mmap=True).dataobj)
        results['native_v5_hu_difference'] = array_difference(original,new)
    else:
        results['native_reference_identity'] = recorded.get('native_hu_sha256')
    results['prior_native_matches'] = generation['prior']['hard_mask_sha256']==sample['prior_mask_sha256']
    return results


def verify():
    config=read_json(TRIAL)
    proof,manifest=verified_split_replay(config)
    records={r['case_id']:r for r in samples('val')}
    val = list(records.values())
    approved = sorted(fixtures())
    tol = read_json(PROTOCOL)['deployment']
    cold_cases={}
    for case in approved:
        item = records[case]
        result = proof[case]['classify']
        detail = proof[case]['generation']
        expected_hw = {name:hashlib.sha256(np.ascontiguousarray(np.load(check_ref(item[name]),mmap_mode='r',allow_pickle=False))).hexdigest()
                       for name in ('ncct','v5')}
        roi_matches = hashlib.sha256(item['weights'][0].tobytes()).hexdigest()==result['aorta_weights_sha256']
        view_checks = {key:expected_hw[key]==result['view_hu_sha256'][key] for key in expected_hw}
        geom = result['native_ncct_and_v5']
        same_forms = all(geom['ncct'][k]==geom['v5'][k] for k in ('shape','affine','qform','sform','qform_code','sform_code'))
        physical_ok = (all(view_checks.values()) and roi_matches and same_forms and geom['v5']['dtype']=='int16'
                       and geom['v5']['hu_slope']==1 and geom['v5']['hu_intercept']==0
                       and all(v['finite_hu'] for v in geom.values()) and result['crop_bounds_dhw']==item['bounds'])
        diag = localization(case,item,detail) if not physical_ok else {}
        cold_cases[case]={'label':fixtures()[case]['label'],'status':'PASS' if physical_ok else 'FAIL',
                          'origin':fixtures()[case]['source'], 'full_native':geom,'native_forms_match':same_forms,
                          'v5':detail['nifti'],'v5_native_hu_sha256':detail['native_hu_sha256_f_xyz'],
                          'prior':detail['prior'],'prior_source_and_spatial_evidence':result['roi_valid'],
                          'basis':'fresh V5 and TotalSegmentator, original Val40 NCCT',
                          'exact_classifier_views':view_checks,'exact_aorta_weights':roi_matches,
                          'acquisition_crop_bounds':result['crop_bounds_dhw'],'classification_shard':approved.index(case),
                          'resumed_after_generation':proof[case]['resumed_after_generation'],'diagnostics':diag}
    from evaluate import references
    legacy = references('val',val)
    group_checks={}
    potentials = [*config['probe_groups'],'E13 G4','System C']
    for group in potentials:
        if group in legacy:
            expected = legacy[group]['predictions']
            seeds=(503,1208,2026) if group=='System C' else SEEDS
        else:
            expected=checked_rows(RUNS/group/'val_predictions.csv',val)
            seeds=SEEDS
            if config['systems'][group]['calibration']['kind']=='positive_platt':
                expected=apply(expected,config['systems'][group]['calibration'])
        by={r['case_id']:r for r in expected}
        case_proofs={}
        for case in approved:
            model_check=proof[case]['classify']['comparisons'][group]
            orig=by[case]
            z_delta={str(seed):abs(model_check['logits'][str(seed)]-float(orig[f'seed{seed}_logit'])) for seed in seeds}
            p_delta=abs(model_check['probability']-float(orig['probability']))
            passes=(cold_cases[case]['status']=='PASS' and max(z_delta.values())<=tol['cold_logit_tolerance']
                    and p_delta<=tol['cold_probability_tolerance']
                    and model_check['predicted_label']==int(orig['predicted_label_0_5'])
                    and model_check['fallback_reason'] is None)
            case_proofs[case]={'status':'PASS' if passes else 'FAIL','actual':model_check,
                               'cached_probability':float(orig['probability']), 'abs_probability_delta':p_delta,
                               'abs_member_logit_delta':z_delta}
            if group in config['probe_groups'] and group!='G1':
                live_case = proof[case]['classify']
                branches=live_case['fallback_probes'][group]
                chosen=config['systems'][group]['fallback']
                if chosen=='G1_if_independently_accepted_else_System_C':
                    chosen='System C'
                if chosen=='same_model_raw_base':
                    prior_members=[checked_rows(RUNS/group/f'seed{s}'/'val_recheck_predictions.csv',val) for s in SEEDS]
                    base=combine(val,prior_members,SEEDS,'base_')
                    fallback_ref=next(row for row in base if row['case_id']==case)
                    expected_system=group+' raw global path'
                else:
                    fallback_ref=next(row for row in legacy['System C']['predictions'] if row['case_id']==case)
                    expected_system=chosen
                valid=all(values['fallback_reason']==reason and values['fallback_system']==expected_system
                          and values['calibration']=='raw'
                          and abs(values['probability']-float(fallback_ref['probability']))<=tol['cold_probability_tolerance']
                          for reason,values in branches.items())
                case_proofs[case]['roi_fallback']={'status':'PASS' if valid else 'FAIL', 'cases':branches,
                                                   'frozen_fallback_raw_probability':float(fallback_ref['probability']),
                                                   'system':expected_system}
                if group in live_case['g1_fallback_probes']:
                    g1_branches = live_case['g1_fallback_probes'][group]
                    g1_actual = live_case['comparisons']['G1']
                    g1_valid = all(values['fallback_reason']==reason and values['fallback_system']=='G1'
                                   and values['calibration']==g1_actual['calibration']
                                   and values['logits']==g1_actual['logits']
                                   and abs(values['probability']-g1_actual['probability'])<=tol['cold_probability_tolerance']
                                   for reason,values in g1_branches.items())
                    case_proofs[case]['g1_fallback'] = {'status':'PASS' if g1_valid else 'FAIL','cases':g1_branches}
                    valid = valid and g1_valid
                if not valid:
                    case_proofs[case]['status']='FAIL'
        good=all(r['status']=='PASS' for r in case_proofs.values())
        group_checks[group]={'status':'PASS' if good else 'FAIL','cases':case_proofs}
    attempts = verify_roi_validators()
    wrong = subprocess.run([*cmd(shards=1),'--merge'],cwd=ROOT,text=True,stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,check=False)
    require(wrong.returncode!=0 and 'different config, inputs or sharding plan' in wrong.stdout,
            'incompatible batch configuration was accepted')
    local_groups = [k for k in config['probe_groups'] if k!='G1']
    successful = (all(v['status']=='PASS' for v in cold_cases.values())
                  and all(group_checks[k]['status']=='PASS' for k in ('System C','E13 G4'))
                  and any(group_checks[k]['status']=='PASS' for k in local_groups or config['probe_groups']))
    output={'status':'PASS' if successful else 'FAIL','evaluated_at':now(),'acceptance_config_sha256':sha256(TRIAL),
            'cases':cold_cases,'groups':group_checks,'checks':{
                'actual_nifti_generation_and_prior':len(approved),'two_ppu_shards':'PASS',
                'merge':manifest,'interrupted_case_resume_without_regeneration':'PASS','complete_case_skipped':'PASS',
                'different_queue_or_config_rejected':'PASS','invalid_roi_guards':attempts,
                'failed_generation_retry':verify_generation_failure()},
            'threshold':.5, 'logit_tolerance':tol['cold_logit_tolerance'],
            'probability_tolerance':tol['cold_probability_tolerance']}
    atomic_json(ACCEPTANCE,output)
    print(output['status'],{g:r['status'] for g,r in group_checks.items()},flush=True)


def verify_final_case(shard):
    arch = read_json(ACCEPTANCE)
    config, inputs, system_c, e13 = validated_config(FINAL)
    case = sorted(inputs)[shard]
    original = expected_ncct('val',case)
    ref = inputs[case]['source']
    check_ref(ref,original)
    receipt = read_json(file_for(case,'generation/receipt.json'))
    cached = check_ref(receipt['nifti'],file_for(case,f'generation/{case}_enhance.nii.gz'))
    accepted_config = read_json(TRIAL)
    require(receipt['source']==ref and receipt['config_sha256']==sha256(TRIAL)
            and config['v5']==accepted_config['v5']
            and arch['cases'][case]['status']=='PASS' and arch['cases'][case]['prior']==receipt['prior']
            and arch['cases'][case]['v5']==receipt['nifti'], 'frozen deployment must share the accepted generation chain')
    torch_runtime()
    device = torch.device('cuda:0')
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), 'final replay needs its assigned PPU')
    loader = Deployment(config,system_c,e13,device,OUT)
    n,raw,bounds,_,views = prepared_views(original,cached,loader.backend)
    roi,_ = weights_from_prior(receipt['prior'],n,ref,loader.prior_weights,OUT,case,bounds)
    images,_ = prepare(raw,bounds,None,device)
    system = config['primary']
    predicted = loader.classify(system,images,roi,None)
    before = arch['groups'][system]['cases'][case]
    require(before['status']=='PASS' and predicted==before['actual'],
            'loaded final deployment does not reproduce its accepted case')
    extra = {}
    if system!='G1':
        fallback = loader.classify(system,images,None,'ROI_EMPTY')
        require(fallback['fallback_reason']=='ROI_EMPTY', 'frozen pipeline failed to report affected ROI')
        if system=='E13 G4':
            require(fallback['fallback_system']=='System C', 'frozen E13 recovery route differs')
            baseline = arch['groups']['System C']['cases'][case]['actual']
            require(all(fallback[k]==baseline[k] for k in ('probability','logits','calibration')),
                    'frozen E13 ROI fallback does not reproduce System C')
        else:
            expected = before['g1_fallback' if config['systems'][system]['fallback']=='G1'
                              else 'roi_fallback']['cases']['ROI_EMPTY']
            require(fallback==expected, 'final ROI fallback differs from the pre-freeze replay')
        extra['roi_empty'] = fallback
    path = OUT/f'final_replay_shard{shard}.json'
    atomic_json(path, {'status':'PASS','at':now(),'config_sha256':sha256(FINAL),'shard':shard,
                       'ppu':os.environ.get('CUDA_VISIBLE_DEVICES'),'case_id':case,'primary':predicted,
                       'fallback':extra,'generation_reused':True,'native_nifti_sha256':receipt['nifti']['sha256'],
                       'classified_view_sha256':views})
    print('final deployment',system,case,'PASS',flush=True)


def verify_final_index():
    config=read_json(FINAL)
    files=[OUT/f'final_replay_shard{shard}.json' for shard in range(2)]
    results=[read_json(path) for path in files]
    ids=sorted(fixtures())
    for shard,(case,proof) in enumerate(zip(ids,results,strict=True)):
        require(proof['status']=='PASS' and proof['case_id']==case and proof['shard']==shard
                and proof['ppu']==str(shard) and proof['config_sha256']==sha256(FINAL)
                and proof['primary']['system']==config['primary'], 'final configuration replay is incomplete')
    path=RESULTS/'final_deployment_replay.json'
    atomic_json(path, {'status':'PASS','at':now(),'final_config_sha256':sha256(FINAL),
                       'two_distinct_ppu_shards':True,'case_results':results,
                       'receipts':{str(p):sha256(p) for p in files}})
    append_summary('最终配置实载复核', f'冻结最终系统 {config["primary"]} 在两张 PPU 重新加载权重，并在两例冷启动 NIfTI 上'
                                    '逐成员复现缓存概率。复用本轮新生成的两例制品，无额外 V5 生成。')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','prepare-resume','verify','verify-final','final-index'))
    parser.add_argument('--shard-index',choices=(0,1),type=int)
    args=parser.parse_args()
    if args.stage=='verify-final':
        require(args.shard_index is not None, 'final configuration replay needs a fixed shard')
        verify_final_case(args.shard_index)
    else:
        {'prepare':prepare_fixtures,'prepare-resume':prepare_resume,'verify':verify,
         'final-index':verify_final_index}[args.stage]()
