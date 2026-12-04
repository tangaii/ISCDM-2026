"""Evaluate finite V5 continuation and fusion candidates with the pinned E07 proxy."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
import torch

from runtime import (E07,E08,E09,E10,G0,ROI,ROOT,RUNS,WEIGHTS,atomic_json,audited,cases,checked_weights,
                     cta_path,drop,identity,json_digest,ncct_path,read_json,sha256,stop_signal,torch_runtime,
                     v5_output,write_csv,read_csv,LINEAGES)
from generation_v5 import V5Pipeline, array_bytes_hash, atomic_npz, e10_prior, inputs_for, verify_native
from local_cache import CACHE,EVAL_FILES,cached_native_patch,canonical,image_scores,ref_array
from aorta_v5 import Refiner,bounds,correct,patch_change
from views import physical_view
from refine import ARMS

GENERATION_DIR=ROOT/"results"/"generation"
GENERATION_RESULT=GENERATION_DIR/"summary.json"
G1_CANDIDATES=GENERATION_DIR/"g1_candidates.json"
G4_CANDIDATES=GENERATION_DIR/"g4_candidates.json"
TEST_PATCHES=CACHE/"test_native_patches"

COMPONENT=("roi_mae_hu","roi_psnr_db","roi_ssim_local_3d")
REQUIRE={"roi_mae_hu":0., "roi_psnr_db":.10, "roi_ssim_local_3d":.002}


def meets(metrics,baseline):
    return (metrics[COMPONENT[0]] < baseline[COMPONENT[0]] and
            metrics[COMPONENT[1]] >= baseline[COMPONENT[1]]-.10 and
            metrics[COMPONENT[2]] >= baseline[COMPONENT[2]]-.002)


def stats(rows,baseline):
    by_case={r["case_id"]:r for r in baseline}
    if set(by_case)!={r["case_id"] for r in rows}:
        raise ValueError("paired ROI patients differ")
    rng=np.random.default_rng(503)
    draw=rng.integers(len(rows),size=(2000,len(rows)))
    values={}
    for field in COMPONENT:
        ds=np.asarray([r[field]-by_case[r["case_id"]][field] for r in rows],dtype=np.float64)
        values[field]={"delta":float(ds.mean()),"ci95":np.quantile(ds[draw].mean(axis=1),[.025,.975]).tolist()}
    return {"direction":"candidate minus frozen V5","samples":2000,"metrics":values}


def avg(rows):
    return {k:float(np.mean([r[k] for r in rows],dtype=np.float64))
            for k in rows[0] if k not in ("case_id","seconds")
            and not k.endswith(("count","centres"))}


def historical_v5(split):
    path=E10/f"results/G1_V5_{split}/summary.json"
    data=read_json(path)
    if data["status"]!="COMPLETE" or data["expected_cases"]!=len(cases(split)):
        raise ValueError(f"historical V5 frozen scores lack all cases for {split}")
    result=data["models"]["candidate"]
    return {**result["metrics"],"seconds":data["compute_and_io_seconds"]}


def historical_g3a(split):
    path=E08/"runs/G3_roi_refinement/native_val/G3-A/metrics.json" if split=="val" else (
        E09/"runs/G1_baseline_completion/G3A_native_test200/G3-A/metrics.json")
    data=read_json(path)
    return {k:v for k,v in data.items() if k.startswith(("roi_","full_"))}


def pick_g1():
    baseline=historical_v5("val")
    runs={arm:read_json(RUNS/arm/"training.json") for arm in ARMS}
    if any(r["status"]!="COMPLETE" or r["epochs"]!=12 for r in runs.values()):
        raise ValueError("G1 models must finish all 12 epochs before selecting gains and Test200 candidates")
    ranked=sorted(ARMS,key=lambda name:runs[name]["best"]["val"]["roi_mae_hu"])
    candidates={}
    for name in ranked:
        directory=RUNS/name
        weight=directory/"best.pt"
        gain=1.
        val=runs[name]["best"]["val"]
        report=directory/"val_gains.json"
        if report.is_file():
            finite=read_json(report)["metrics"]
            eligible=[(float(g),v) for g,v in finite.items() if meets(v,baseline)]
            if eligible:
                gain,val=min(eligible,key=lambda pair:pair[1]["roi_mae_hu"])
        candidates[name]={"arm":name,"weight":str(weight),"sha256":sha256(weight),"gain":gain,"val":val,
                          "val_pass":meets(val,baseline),"best_epoch":runs[name]["best"]["epoch"],
                          "epochs":runs[name]["epochs"],"steps":runs[name]["steps"],
                          "train_seconds":runs[name]["seconds"],"validation_seconds":runs[name]["eval_seconds"]}
    eligible=sorted((name for name in ranked if candidates[name]["val_pass"]),
                    key=lambda name:candidates[name]["val"]["roi_mae_hu"])
    atomic_json(G1_CANDIDATES,{"val_baseline":baseline,"gains_allowed":[.75,1.,1.25],
                               "ranked_at_gain_1":ranked,"g1":candidates,"advance":eligible[:2]})
    print("G1 advancement",eligible[:2],flush=True)


def load_refiners(entries,device):
    models={}
    for name,record in entries.items():
        weight=Path(record["weight"])
        if sha256(weight)!=record["sha256"]:
            raise ValueError(f"refiner changed since Val40 selection: {name}")
        state=torch.load(weight,map_location="cpu",weights_only=True)
        model=Refiner().to(device,memory_format=torch.channels_last_3d).eval()
        model.load_state_dict(state["model"],strict=True)
        models[name]=model
    return models


def add_old_test():
    sys.path.append(str(E09/"code"))
    from g3a_native import generate_native,image_from_canonical
    from generation import GeneratorPipeline,load_matching,prepare_low,restore
    from evaluate_g4_test200 import load_prediction_index
    archive=E07/"runs/G6_final/G1_test200_inference"
    records=load_prediction_index(archive/"predictions_shard_000.csv")
    return generate_native,image_from_canonical,GeneratorPipeline,load_matching,prepare_low,restore,records


def get_g3a(split,case,source,device,pipeline,environment):
    _,image_from_canonical,_,load_matching,prepare_low,restore,archive=environment
    original=nib.load(str(source),mmap=True)
    c=canonical(original)
    spacing=c.header.get_zooms()[:3]
    refiner=WEIGHTS["g3a_refiner"]
    if split=="val":
        paired=E07/f"runs/G2_madunet/cache/{split}/{case}.npy"
        coarse=E07/f"runs/G4_aorta_refinement/coarse_cache/{split}/{case}.npy"
        a,b=(read_json(p.with_suffix(".json")) for p in (paired,coarse))
        paired_hash,coarse_hash=(sha256(p) for p in (paired,coarse))
        if (a["signature"]["source_sha256"]!=b["source_sha256"]
                or a["cache_sha256"]!=b["mADUNet_cache_sha256"]
                or paired_hash!=a["cache_sha256"] or coarse_hash!=b["output_sha256"]
                or b["checkpoint_sha256"]!=LINEAGES["G3-A"]["generator_sha256"]
                or not np.allclose(a["resampled_affine_ras"],b["output_affine_ras"],atol=1e-5,rtol=0)):
            raise ValueError(f"E07 low input mismatch {case}")
        pa=np.load(paired,mmap_mode="r",allow_pickle=False)
        cc=np.load(coarse,mmap_mode="r",allow_pickle=False)
        low_n=pa[0].transpose(2,1,0)
        low_c=cc.transpose(2,1,0)
        in_info=[identity(paired,paired_hash),identity(coarse,coarse_hash)]
    else:
        saved=archive[case]
        if (saved["status"]!="COMPLETE" or saved["model_version"]["generator_sha256"]!=pipeline.generator_sha):
            raise ValueError(f"untrusted old-Test200 G1 coarse base {case}")
        coarse=Path(saved["synthetic_cta_path"])
        native_coarse=load_matching(coarse,c)
        values=np.asarray(c.dataobj,dtype=np.float32)
        low_n=prepare_low(values,spacing,device)
        del values
        low_c=prepare_low(native_coarse,spacing,device,low_n.shape)
        del native_coarse
        if Path(saved["ncct_path"]).resolve()!=source.resolve():
            raise ValueError(f"wrong source for old-Test200 G1 coarse base {case}")
        in_info=[identity(coarse,sha256(coarse))]
    val=pipeline.refine(refiner,low_n,low_c)
    volume=restore(val,low_c,None,c.shape,device,mode="full")
    return image_from_canonical(original,volume),in_info


def mixed(v5,g3a,ratio):
    a=np.asanyarray(v5.dataobj)
    b=np.asarray(g3a.dataobj,dtype=np.float32)
    output=np.empty_like(a,dtype=np.int16,order="F")
    r=np.float32(ratio)
    w=np.float32(1.0-r)
    for z in range(0,a.shape[2],24):
        block=np.s_[:,:,z:z+24]
        output[block]=np.clip(np.rint(r*a[block]+w*b[block]),-32768,32767).astype(np.int16)
    generated=nib.Nifti1Image(output,v5.affine,header=v5.header.copy())
    generated.set_data_dtype(np.int16)
    generated.header.set_slope_inter(1.,0.)
    return generated


def frozen_input(archived,source):
    path=Path(archived["path"])
    if identity(path)!={k:v for k,v in archived.items() if k!="sha256"}:
        raise ValueError(f"audited V5 image changed: {path}")
    stored=nib.load(str(path),mmap=True)
    verify_native(source,stored)
    array=np.asanyarray(stored.dataobj).copy(order="F")
    image=nib.Nifti1Image(array,stored.affine,header=stored.header.copy())
    image.set_data_dtype(np.int16)
    image.header.set_slope_inter(1.,0.)
    drop(path)
    return image


def patch_inputs(v5pipe, source, source_record, split, case):
    path=CACHE/split/f"{case}.npz"
    if path.is_file():
        metadata=read_json(path.with_suffix(".json"))
        if metadata["source"]!=source_record or sha256(path)!=metadata["cache"]["sha256"]:
            raise ValueError(f"local V5 cache identity differs for {case}")
        with np.load(path,allow_pickle=False) as arrays:
            fields={k:arrays[k] for k in arrays.files if not k.startswith(("roi","eval","truth","target"))}
        if bool(fields["empty"]) or "old_native" in fields or "native_old" in fields:
            return fields,None
    base,fields,prior=v5pipe.components(source,source_record,e10_prior(split,source))
    if fields is None:
        return {"empty":np.asarray(True)},base
    box,affine=bounds(fields["mask"].shape,fields["affine"],base.shape,base.affine)
    layout={"empty":np.asarray(False),"old_native":np.asanyarray(base.dataobj)[box].copy(),
            "old_native_bounds":np.asarray([(s.start,s.stop) for s in box]),"old_native_affine":affine}
    return {**fields,**layout},base


def load_test_patch(case, source_record, history):
    path=TEST_PATCHES/f"{case}.npz"
    metadata=read_json(path.with_suffix(".json"))
    if (metadata["source"]!=source_record or metadata["v5_native"]!=history
            or sha256(path)!=metadata["cache"]["sha256"]):
        raise ValueError(f"invalid retained V5 Test200 region {case}")
    with np.load(path,allow_pickle=False) as arrays:
        return {k:arrays[k] for k in arrays.files}


def save_test_patch(case, fields, source, history):
    path=TEST_PATCHES/f"{case}.npz"
    fields={k:v for k,v in fields.items() if k in ("empty","old_native","old_native_bounds","old_native_affine",
                                                 "affine","mask","plain","base","auxiliary","soft")}
    atomic_npz(path,**fields)
    atomic_json(path.with_suffix(".json"),{"source":source,"v5_native":history,"cache":identity(path,sha256(path))})


def check_g3a_pair(image, expected):
    c=canonical(image)
    view,limits=physical_view(c.dataobj,c.header.get_zooms()[:3])
    truth=np.load(expected["cache"]["path"],mmap_mode="r")
    if list(map(list,limits))!=expected["bounds"] or not np.array_equal(view,truth):
        raise ValueError("reconstructed native G3-A differs from the audited corrected classification view")


def eval_suite(args,mode):
    tick=time.monotonic()
    stop=stop_signal()
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    split="test" if mode.startswith("test") else "val"
    g1=read_json(G1_CANDIDATES) if G1_CANDIDATES.is_file() else {"g1":{},"advance":[]}
    group=({arm:g1["g1"][arm] for arm in g1["advance"]} if mode=="test-all"
           else g1["g1"] if mode=="val-g1" else {})
    fusions={"G4-C":.90,"G4-D":.75} if mode=="val-fusion" else {}
    if mode=="test-all" and G4_CANDIDATES.is_file() and not args.without_fusion:
        g4=read_json(G4_CANDIDATES)
        fusions={arm:g4["fusions"][arm]["v5_share"] for arm in g4["advance"]}
    if not group and not fusions and mode!="test-all":
        print(f"{mode}: no competitive candidate passed Val40 ROI margins",flush=True)
        return
    nc=audited(split,"NCCT")
    v5=audited(split,"V5")
    models=load_refiners(group,device) if group else {}
    path=GENERATION_DIR/("test-refiner" if mode=="test-all" and args.without_fusion else mode)
    path.mkdir(parents=True,exist_ok=True)
    v5pipe=V5Pipeline(device,prior_dir=G0/"verified_priors") if group or split=="val" else None
    env=add_old_test() if fusions else None
    if fusions:
        checked_weights(("g1","g3a_refiner"))
    verified_g3a=audited(split,"G3-A") if fusions else {}
    g3a_pipe=env[2](device,generator_path=WEIGHTS["g1"]) if env else None
    from runtime import PRIOR_WEIGHTS
    roles=("v2","v4","v5_refiner",*PRIOR_WEIGHTS)
    weights=checked_weights((*roles,"g1","g3a_refiner") if fusions else roles)
    eval_identity={str(p):sha256(p) for p in (*EVAL_FILES,Path(__file__),ROOT/"code/local_cache.py")}
    version=json_digest({"mode":mode,"weights":weights,"eval":eval_identity,"g1":group,"fusion":fusions})
    selected=cases(split)
    for item in selected:
        if stop:
            break
        case=item["id"]
        dest=path/"case"/f"{case}.json"
        if dest.is_file() and read_json(dest).get("evaluation_sha256")==version:
            continue
        began=time.monotonic()
        source=ncct_path(split,case)
        source_record=nc[case]["source"]
        if identity(source)!={k:v for k,v in source_record.items() if k!="sha256"}:
            raise ValueError(f"audited NCCT content stamp changed for {case}")
        source_img=nib.load(str(source),mmap=True)
        reference,refs=ref_array(source_img,split,case,full=True)
        generated=v5[case]["generation"]
        history=generated.get("native")
        fields={}
        base=None
        if group:
            saved_patch=TEST_PATCHES/f"{case}.json"
            if split=="test" and history is not None and saved_patch.is_file():
                fields=load_test_patch(case,source_record,history)
            else:
                fields,base=patch_inputs(v5pipe,source,source_record,split,case)
        if history is not None:
            frozen=frozen_input(history,source_img)
        else:
            if base is None:
                base,local,_=v5pipe.components(source,source_record,e10_prior(split,source))
            else:
                local=None if bool(fields["empty"]) else fields
            frozen=v5pipe.synthesis(base,local)
            if array_bytes_hash(np.asanyarray(frozen.dataobj),order="F")!=generated["native_hu_sha256"]:
                raise ValueError(f"replayed frozen V5 HU identity differs for {case}")
        all_rows={"base":image_scores(reference,frozen,full=True)}
        if group:
            patch=cached_native_patch(fields,frozen)
            if patch is None:
                all_rows.update((name,all_rows["base"]) for name in group)
            else:
                view=np.asanyarray(frozen.dataobj)
                box,patch_affine,old=patch
                original=view[box].copy()
                inputs=inputs_for(fields)
                delta=correct(v5pipe.refiner,inputs,device=device)
                if not np.array_equal(original,patch_change(old,patch_affine,delta,fields["affine"],1.)):
                    raise ValueError(f"frozen V5 ROI differs from reconstructed native V4 region for {case}")
                for name,record in group.items():
                    delta=correct(models[name],inputs,device=device)
                    view[box]=patch_change(old,patch_affine,delta,fields["affine"],record["gain"])
                    all_rows[name]=image_scores(reference,frozen,full=True)
                view[box]=original
            if split=="test" and (history is None or not saved_patch.is_file()):
                save_test_patch(case,fields,source_record,history)
        extra={}
        if fusions:
            g3a,inputs=get_g3a(split,case,source,device,g3a_pipe,env)
            extra["g3a_inputs"]=inputs
            verify_native(source_img,g3a,kind="g3a")
            check_g3a_pair(g3a,verified_g3a[case])
            extra["g3a_corrected_view_verified"]=True
            all_rows["g3a"]=image_scores(reference,g3a,full=True)
            for name,ratio in fusions.items():
                mix=mixed(frozen,g3a,ratio)
                all_rows[name]=image_scores(reference,mix,full=True)
                del mix
            del g3a
        drop(source)
        atomic_json(dest,{"case_id":case,"evaluation_sha256":version,"source":source_record,"refs":refs,
                          "v5_identity":generated.get("native",generated.get("native_hu_sha256")),
                          "candidate_metrics":all_rows,"seconds":time.monotonic()-began,**extra})
        print(mode,case,f"{time.monotonic()-began:.2f}s",flush=True)
        del reference,base,fields,frozen
    rows=defaultdict(list)
    origins=[]
    for item in selected:
        dest=path/"case"/f"{item['id']}.json"
        if not dest.is_file():
            continue
        row=read_json(dest)
        if row.get("evaluation_sha256")!=version:
            continue
        origins.append(row["seconds"])
        for name,values in row["candidate_metrics"].items():
            rows[name].append({"case_id":row["case_id"],**values})
    complete=len(origins)==len(selected)
    totals={name:avg(values) for name,values in rows.items()}
    tests={}
    if complete:
        for name,values in rows.items():
            write_csv(path/f"{name}.csv",values)
            if name not in ("base","g3a"):
                tests[name]=stats(values,rows["base"])
    atomic_json(path/"summary.json",{"status":"COMPLETE" if complete else "PARTIAL",
                "n":len(origins),"expected":len(selected),"wall_seconds":time.monotonic()-tick,
                "case_seconds":sum(origins),"metrics":totals,"paired":tests,"evaluation":eval_identity,
                "generation_weights":weights,"evaluation_sha256":version})
    if mode=="val-fusion" and complete:
        possible={name:{"v5_share":share,"val":totals[name],"val_pass":meets(totals[name],totals["base"])}
                  for name,share in fusions.items()}
        ordered=sorted((n for n in possible if possible[n]["val_pass"]),
                       key=lambda n:possible[n]["val"]["roi_mae_hu"])
        atomic_json(G4_CANDIDATES,{"fusions":possible,"advance":ordered[:1]})
    print(mode,len(origins),len(selected),complete,flush=True)


def summary():
    g1=read_json(G1_CANDIDATES)
    val,test=historical_v5("val"),historical_v5("test")
    groups={"G1-A":{"val":val,"test":test,"state":"COMPLETE","gate":"GO",
                     "generator":{"domain":"V5"}},
            "Historical-G3-A":{"val":historical_g3a("val"),"test":historical_g3a("test"),
                                "state":"COMPLETE","gate":"baseline","generator":{"domain":"G3-A"}}}
    for arm,record in g1["g1"].items():
        groups[arm]={**record,"state":"COMPLETE","gate":"NO_GO_PERFORMANCE" if not record["val_pass"] else "VAL_ONLY",
                     "generator":{"domain":"V5-refined","refiner_weight":record["weight"],
                                  "refined_gain":record["gain"],"arm":arm}}
    g4=read_json(G4_CANDIDATES)["fusions"] if G4_CANDIDATES.is_file() else {}
    val_generation=GENERATION_DIR/"val-g1"/"summary.json"
    reconciliation={"tolerance_mae_psnr":1e-6,"historical_ssim_reference":{}}
    if val_generation.is_file():
        verified=read_json(val_generation)
        if verified["status"]=="COMPLETE":
            full_base=verified["metrics"]["base"]
            reconciliation["historical_ssim_reference"]["val"]={
                "historical":{key:val[key] for key in COMPONENT},
                "native_rerun":{key:full_base[key] for key in COMPONENT},
                "delta":{key:full_base[key]-val[key] for key in COMPONENT},
            }
            if any(abs(full_base[key]-val[key])>1e-6 for key in COMPONENT):
                raise ValueError("native Val40 V5 differs from the historical locked evaluation")
            groups["G1-A"]["historical_locked_val"]={key:val[key] for key in COMPONENT}
            for arm in ("G1-A",*ARMS):
                full=verified["metrics"]["base" if arm=="G1-A" else arm]
                expected=groups[arm]["val"]
                if any(abs(full[key]-expected[key])>1e-6 for key in COMPONENT[:2]):
                    raise ValueError(f"complete native Val40 differs from projected Val40 for {arm}")
                groups[arm]["val"]={**expected,**full}
                groups[arm]["val_full_seconds"]=verified["case_seconds"]
                if arm in ARMS:
                    groups[arm]["val_pass"]=meets(full,full_base)
                    groups[arm]["gate"]="VAL_ONLY" if groups[arm]["val_pass"] else "NO_GO_PERFORMANCE"
    fused_val=GENERATION_DIR/"val-fusion"/"summary.json"
    for arm,record in g4.items():
        groups[arm]={**record,"state":"COMPLETE","gate":"NO_GO_PERFORMANCE" if not record["val_pass"] else "VAL_ONLY",
                     "generator":{"domain":"V5-G3A-fusion","v5_share":record["v5_share"],"arm":arm}}
        if fused_val.is_file():
            groups[arm]["val_full_seconds"]=read_json(fused_val)["case_seconds"]
    eligible=["G1-A"]
    for mode in ("test-all","test-refiner"):
        p=GENERATION_DIR/mode/"summary.json"
        if not p.is_file():
            continue
        run=read_json(p)
        if run["status"]!="COMPLETE":
            continue
        basis=run["metrics"]["base"]
        reconciliation["historical_ssim_reference"]["test"]={
            "historical":{key:test[key] for key in COMPONENT},
            "native_rerun":{key:basis[key] for key in COMPONENT},
            "delta":{key:basis[key]-test[key] for key in COMPONENT},
        }
        if any(abs(basis[key]-test[key])>1e-6 for key in COMPONENT):
            raise ValueError("native old Test200 V5 differs from the historical locked evaluation")
        groups["G1-A"]["historical_locked_test"]={key:test[key] for key in COMPONENT}
        groups["G1-A"]["test"]={**test,**basis}
        groups["G1-A"]["test_seconds"]=run["case_seconds"]
        for arm,get in run["metrics"].items():
            if arm not in groups:
                continue
            groups[arm].update(test=get,test_seconds=run["case_seconds"],paired=run["paired"].get(arm),
                               gate="GO" if meets(get,basis) else "NO_GO_PERFORMANCE",
                               test_baseline=basis)
            if groups[arm]["gate"]=="GO":
                eligible.append(arm)
    selected=min(eligible,key=lambda arm:groups[arm]["test"]["roi_mae_hu"])
    atomic_json(GENERATION_RESULT,{"best_generator":groups[selected]["generator"],"best_group":selected,
                                  "groups":groups,"eligible_test_winners":eligible,
                                  "reconciliation":reconciliation,"status":"COMPLETE"})
    print("Generator",selected,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("pick-g1","val-g1","val-fusion","test-all","summary"))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--without-fusion",action="store_true")
    args=parser.parse_args()
    torch_runtime()
    GENERATION_DIR.mkdir(parents=True,exist_ok=True)
    if args.mode=="pick-g1":
        pick_g1()
    elif args.mode=="summary":
        summary()
    else:
        eval_suite(args,args.mode)


if __name__=="__main__":
    main()
