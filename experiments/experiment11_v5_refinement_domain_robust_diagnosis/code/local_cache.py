"""Build one shared V5 local training cache and exact native-space validation data."""
import argparse
from itertools import product
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

from runtime import (E07, E09, E10, G0, ROI, RUNS, VERSION, atomic_json, audit_path, cache_path, cases,
                     cta_path, drop, identity, json_digest, ncct_path, read_json, sha256,
                     stop_signal, torch_runtime)
from audit import NCCT_PROTOCOL, array_comparison
from generation_v5 import (PROTOCOL, V5Pipeline, array_bytes_hash, atomic_npz, e10_prior, inputs_for,
                           verify_native)
from aorta_v5 import bounds, correct, patch_change
from aorta_v5_prior import translated_affine
from evaluate_g4_test200 import evaluation_grid, load_resampled, roi_bbox
from metrics_chunked import generation_metrics_roi_chunked, generation_metrics_chunked
from views import physical_view, save_view

CACHE = RUNS / "G1_shared"
EVAL_FILES = [E07/"code"/name for name in ("evaluate_g4_test200.py", "metrics_chunked.py")]
METRICS = ("roi_mae_hu","roi_psnr_db","roi_ssim_local_3d")


def canonical(image):
    return nib.as_closest_canonical(image)


def check_reference(base, other):
    if base.shape != other.shape or not np.allclose(base.affine, other.affine, atol=1e-5, rtol=0):
        raise ValueError("native CTA/NCCT/reference grid mismatch")


def ref_array(base, split, case_id, full=False):
    mask_path = ROI/split/case_id/"aorta.nii.gz"
    target_path = cta_path(split,case_id)
    qc_path = mask_path.with_name("qc.json")
    qc = read_json(qc_path)
    if qc["status"]!="COMPLETE" or qc["qc_status"]!="PASS":
        raise ValueError(f"fixed reference mask QC {case_id}")
    mask = nib.load(str(mask_path), mmap=True)
    target = nib.load(str(target_path), mmap=True)
    check_reference(base,target)
    check_reference(target,mask)
    _,shape,affine,spacing = evaluation_grid(base)
    roi = load_resampled(canonical(mask),shape,affine,0)>0.5
    envelope=roi_bbox(roi,halo=int(np.ceil(4./min(spacing)))+3)
    within=roi[envelope]
    expanded=ndimage.distance_transform_edt(~within,sampling=spacing)<=4.
    box=roi_bbox(expanded,halo=3)
    local_affine=translated_affine(affine,[outer.start+inner.start for outer,inner in zip(envelope,box)])
    local_roi,local_expanded=within[box].copy(),expanded[box].copy()
    target_image = canonical(target)
    target_data = target_image.get_fdata(dtype=np.float32,caching="unchanged")
    truth_image = nib.Nifti1Image(target_data,target_image.affine)
    target_local = load_resampled(truth_image, local_roi.shape, local_affine, 1)
    packed = {"truth":target_local, "roi":local_roi, "roi_4mm":local_expanded,"eval_affine":local_affine}
    if full:
        primary_box = roi_bbox(roi, halo=3)
        primary_roi = roi[primary_box].copy()
        primary_affine = translated_affine(affine, [part.start for part in primary_box])
        # Match E07's standalone ROI transform. Moving the origin to the
        # dilated ROI can change SciPy's constant-boundary padding by a plane.
        packed.update(primary_roi=primary_roi, primary_affine=primary_affine,
                      primary_truth=load_resampled(truth_image,primary_roi.shape,primary_affine,1),
                      full_truth=load_resampled(truth_image,shape,affine,1),full_affine=affine)
    source_info = {"reference_mask":identity(mask_path,sha256(mask_path)),
                   "reference_qc":identity(qc_path,sha256(qc_path)),
                   "reference_target":identity(target_path,sha256(target_path))}
    drop(target_path)
    drop(mask_path)
    return packed,source_info


def score_local(reference, prediction):
    combined = {}
    for key,prefix in (("roi","roi_"),("roi_4mm","roi_4mm_")):
        values = generation_metrics_roi_chunked(reference["truth"],prediction,reference[key])
        combined.update({prefix+k.removeprefix("roi_"):v for k,v in values.items()})
    return combined


def image_scores(reference, image, full=False):
    data = canonical(image)
    if full:
        values = data.get_fdata(dtype=np.float32, caching="unchanged")
        data = nib.Nifti1Image(values, data.affine)
    local = load_resampled(data, reference["roi"].shape, reference["eval_affine"], 1)
    if not full:
        return score_local(reference, local)
    primary = load_resampled(data,reference["primary_roi"].shape,reference["primary_affine"],1)
    result = generation_metrics_roi_chunked(reference["primary_truth"],primary,reference["primary_roi"])
    expanded = generation_metrics_roi_chunked(reference["truth"],local,reference["roi_4mm"])
    result.update({"roi_4mm_"+key.removeprefix("roi_"):value for key,value in expanded.items()})
    grid = load_resampled(data,reference["full_truth"].shape,reference["full_affine"],1)
    result.update({"full_"+k:v for k,v in generation_metrics_chunked(reference["full_truth"],grid).items()})
    return result


def native_context(base, local, reference):
    shape = reference["roi"].shape
    eval_affine = reference["eval_affine"]
    native_shape = np.asarray(base.shape)
    eval_corners = np.array(list(product(*[(0,n-1) for n in shape])), dtype=np.float64)
    transform = np.linalg.inv(base.affine) @ eval_affine
    corners = nib.affines.apply_affine(transform, eval_corners)
    start = np.maximum(0,np.floor(corners.min(axis=0)).astype(int)-2)
    end = np.minimum(native_shape,np.ceil(corners.max(axis=0)).astype(int)+3)
    if local is not None:
        patch_box, patch_affine = bounds(local["mask"].shape,local["affine"],base.shape,base.affine)
        plo = np.array([s.start for s in patch_box]); phi = np.array([s.stop for s in patch_box])
        start = np.minimum(start,plo); end = np.maximum(end,phi)
        patch_indices = np.stack((plo-start,phi-start),axis=1)
    else:
        patch_affine = base.affine
        patch_indices = np.empty((0,2),dtype=np.int32)
    crop = tuple(slice(int(a),int(b)) for a,b in zip(start,end))
    base_hu = np.asanyarray(base.dataobj)[crop].copy()
    return {"native_old":base_hu, "native_context_affine":translated_affine(base.affine,start),
            "patch_indices":patch_indices, "patch_affine":patch_affine}


def cached_native_patch(fields, native):
    if bool(fields["empty"]):
        return None
    if "old_native_bounds" in fields:
        coordinates=fields["old_native_bounds"]
        old=fields["old_native"]
        patch_affine=fields["old_native_affine"]
    else:
        patch=fields["patch_indices"]
        origin=nib.affines.apply_affine(np.linalg.inv(native.affine),fields["native_context_affine"][:3,3])
        start=np.rint(origin).astype(int)
        if not np.allclose(start,origin,rtol=0,atol=1e-4):
            raise ValueError("cached validation region is off the native voxel grid")
        local_box=tuple(slice(int(lo),int(hi)) for lo,hi in patch)
        coordinates=patch+start[:,None]
        old=fields["native_old"][local_box]
        patch_affine=fields["patch_affine"]
    box=tuple(slice(int(lo),int(hi)) for lo,hi in coordinates)
    expected,expected_affine=bounds(fields["mask"].shape,fields["affine"],native.shape,native.affine)
    if expected!=box or not np.allclose(expected_affine,patch_affine,rtol=0,atol=1e-5):
        raise ValueError("cached V4 patch geometry differs from original V5 projection")
    return box,patch_affine,old


def projected(fields, correction, gain):
    old = fields["native_old"].copy()
    if correction is not None:
        patch = tuple(slice(int(lo),int(hi)) for lo,hi in fields["patch_indices"])
        old[patch] = patch_change(old[patch],fields["patch_affine"],correction,fields["affine"],gain)
    local_image = canonical(nib.Nifti1Image(old,fields["native_context_affine"]))
    return load_resampled(local_image,fields["roi"].shape,fields["eval_affine"],1)


def check_projection(fields, base, local, pipeline):
    correction = correct(pipeline.refiner,inputs_for(local),device=pipeline.device) if local is not None else None
    native = np.asanyarray(base.dataobj)
    if local is not None:
        box, patch_affine = bounds(local["mask"].shape,local["affine"],base.shape,base.affine)
        backup = native[box].copy()
        native[box] = patch_change(backup,patch_affine,correction,local["affine"],1.)
    try:
        full_prediction = load_resampled(canonical(base),fields["roi"].shape,fields["eval_affine"],1)
    finally:
        if local is not None:
            native[box] = backup
    short = projected(fields,correction,1.)
    expected = score_local(fields,full_prediction)
    measured = score_local(fields,short)
    result = {"max_abs_hu":float(np.max(np.abs(short-full_prediction))),
              "metrics_delta":{key: measured[key]-value for key,value in expected.items()}}
    if (result["max_abs_hu"]>5e-4 or any(abs(v)>1e-5 for v in result["metrics_delta"].values())):
        raise ValueError(f"Local projection disagrees with exact native integer HU: {result}")
    return result


def synth_repair(pipeline,source,source_record,split,case_id,base,local,prior):
    orig = cache_path(split,"V5",case_id)
    from runtime import LINEAGES
    image = pipeline.synthesis(base,local)
    verify_native(nib.load(str(source)),image)
    c = canonical(image)
    view,bounds_ = physical_view(c.dataobj,c.header.get_zooms()[:3])
    stats = array_comparison(orig,view) if orig.is_file() else None
    generation = {"method":"E11 direct regeneration; native HU hash before compression",
                  "native_hu_sha256":array_bytes_hash(np.asarray(image.dataobj), order="F"),
                  "native_hu_layout":"Fortran XYZ",
                  "dtype":"int16","shape":list(image.shape),"affine":image.affine.tolist(),
                  "source":source_record,"weights":pipeline.weights,"prior":prior,"protocol":PROTOCOL}
    data_path = orig
    if stats is None or not stats["bitwise_equal"]:
        data_path = G0/"v5_repairs"/f"{case_id}.npy"
        save_view(data_path,view)
        atomic_json(data_path.with_name(data_path.name+".json"),{**LINEAGES["V5"],
                    "bounds_dhw":bounds_,"shape_dhw":list(view.shape),"dtype":"float32","cache_sha256":sha256(data_path),
                    "source_stamp":[source_record["size"],source_record["mtime_ns"]],"source_path":source_record["path"]})
    record = {"source":source_record,"generation":generation,"comparison":stats,
              "cache":identity(data_path,sha256(data_path))}
    atomic_json(G0/"v5_repairs"/f"{case_id}.json",record)
    return record


def save_local(pipeline, path, source, source_record, split, case_id, base, local, prior):
    fields = {} if local is None else local.copy()
    identity_ = {"source":source_record,"prior":prior,"weights":pipeline.weights,"generator":PROTOCOL}
    if split=="train" and local is not None:
        target=cta_path(split,case_id)
        target_image=nib.load(str(target),mmap=True)
        check_reference(base,target_image)
        fields["target"]=load_resampled(canonical(target_image),local["mask"].shape,local["affine"],1)
        box, local_affine = bounds(local["mask"].shape,local["affine"],base.shape,base.affine)
        fields["old_native"]=np.asanyarray(base.dataobj)[box].copy()
        fields["old_native_bounds"]=np.asarray([(sl.start,sl.stop) for sl in box])
        fields["old_native_affine"]=local_affine
        identity_["target"]=identity(target,sha256(target))
        drop(target)
    if split=="val":
        ref,ids=ref_array(base,split,case_id)
        fields.update(ref)
        fields.update(native_context(base,local,ref))
        identity_.update(ids)
        identity_["projection_check"]=check_projection(fields,base,local,pipeline)
    atomic_npz(path,empty=(local is None),**fields)
    identity_["cache"]=identity(path,sha256(path))
    atomic_json(path.with_suffix(".json"),identity_)


def prep(args):
    stop=stop_signal()
    G0.mkdir(parents=True,exist_ok=True)
    pipeline=V5Pipeline(args.device,prior_dir=G0/"verified_priors")
    splits=("train","val")
    nc={split:read_json(audit_path(split,"NCCT"))["cases"] for split in splits}
    errors = [(split,case) for split in splits for case in read_json(audit_path(split,"V5"))["errors"]]
    entries=list(dict.fromkeys([*errors, *((s,r["id"]) for s in splits for r in cases(s))]))
    if args.repair_only:
        entries=errors
    entered=time.monotonic()
    completed=0
    errors=set(errors)
    completed_by_split={s:0 for s in splits}
    for split,case_id in entries:
        if stop:
            break
        source=ncct_path(split,case_id)
        source_record=nc[split][case_id]["source"]
        if identity(source)!={k:v for k,v in source_record.items() if k!="sha256"}:
            raise ValueError(f"NCCT changed after cache audit: {case_id}")
        path=CACHE/split/f"{case_id}.npz"
        repair_needed=(split,case_id) in errors and not (G0/"v5_repairs"/f"{case_id}.json").is_file()
        needs_build=not path.with_suffix(".json").is_file()
        tick=time.monotonic()
        if repair_needed or needs_build:
            base,local,prior=pipeline.components(source,source_record,e10_prior(split,source))
            if needs_build:
                save_local(pipeline,path,source,source_record,split,case_id,base,local,prior)
            if repair_needed:
                synth_repair(pipeline,source,source_record,split,case_id,base,local,prior)
            del base,local
        completed+=1
        completed_by_split[split]+=1
        print(split,case_id,completed,len(entries),f"{time.monotonic()-tick:.2f}s",flush=True)
        if completed==len(errors):
            atomic_json(G0/"v5_repair_queue.json",{"status":"COMPLETE","n":completed,
                                                    "seconds":time.monotonic()-entered})
        if completed % 10 == 0:
            atomic_json(CACHE/"build_progress.json",{"cases":completed,"expected":len(entries),
                         "splits":completed_by_split,"seconds":time.monotonic()-entered})
    atomic_json(CACHE/("repair_progress.json" if args.repair_only else "progress.json"),{
        "status":"COMPLETE" if completed==len(entries) else "PARTIAL",
        "n":completed,"expected":len(entries),"splits":completed_by_split,
        "seconds":time.monotonic()-entered,
        "evaluation_code":{str(p):sha256(p) for p in EVAL_FILES},
        "weights":pipeline.weights})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--repair-only",action="store_true")
    args=parser.parse_args()
    torch_runtime()
    prep(args)


if __name__=="__main__":
    main()
