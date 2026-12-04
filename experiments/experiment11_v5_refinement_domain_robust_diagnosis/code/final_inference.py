"""Run a frozen E11 configuration from NCCT and merge verified shard partitions."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from runtime import (ROOT, E09, V5_CODE, PRIOR_WEIGHTS, LINEAGES, VERSION, amp, atomic_json, checked_weights,
                     drop, identity, json_digest, now, read_json, sha256, torch_runtime, write_csv)
from diagnosis import load_model, prepare_domains
from generation_v5 import PROTOCOL, V5Pipeline, array_bytes_hash, verify_native
from select_diagnosis import combine_logits
from views import physical_view

HERE=Path(__file__).resolve().parent


def source_case(path):
    return path.name.removesuffix(".gz").removesuffix(".nii").removesuffix("_plain_0000")


def input_queue(args):
    paths=[args.input] if args.input is not None else [
        p for p in args.input_dir.iterdir() if p.is_file() and p.name.endswith((".nii",".nii.gz"))]
    ordered=sorted((source_case(path),path.resolve(strict=True)) for path in paths)
    if not ordered or len(dict(ordered))!=len(ordered) or any(not case for case,_ in ordered):
        raise ValueError("input queue must contain NIfTI files with unique nonempty case IDs")
    return ordered


def verify_config(path):
    cfg=read_json(path)
    if cfg["schema"]!=1 or cfg["classifier"]["preprocess"]!=VERSION:
        raise ValueError("unsupported final inference configuration")
    requested={cfg["generator"]["domain"],*[m["domain"] for m in cfg["classifier"]["members"]]}
    if not requested.issubset({"V5","V5-refined","G3-A","NCCT","V5-G3A-fusion"}):
        raise ValueError("unknown generator or classifier input domain")
    if cfg["generator"]["domain"]=="NCCT":
        raise ValueError("a submission generation chain is required")
    declared=cfg["weights"]
    roles={"flexict",*[m["role"] for m in cfg["classifier"]["members"]]}
    if requested & {"V5","V5-refined","V5-G3A-fusion"}:
        roles |= {"v2","v4","v5_refiner",*PRIOR_WEIGHTS}
    if requested & {"G3-A","V5-G3A-fusion"}:
        roles |= {"g1","g3a_refiner"}
    if "V5-refined" in requested:
        roles.add("e11_refiner")
    if roles!=set(declared):
        raise ValueError(f"frozen configuration weight set differs. Need {sorted(roles)}")
    weights=checked_weights(sorted(roles),declared)
    sources=cfg["code_sha256"]
    required_code={str(HERE/name) for name in ("runtime.py","ops.py","final_inference.py","generation_v5.py",
                                               "diagnosis.py","select_diagnosis.py","g3a_native.py")}
    if not required_code.issubset(sources) or json_digest(sources)!=cfg["code_version_sha256"]:
        raise ValueError("incomplete frozen source identity")
    for name,expected in sources.items():
        if sha256(Path(name))!=expected:
            raise ValueError(f"frozen code changed: {name}")
    scale=cfg["classifier"]["calibration"]
    if not (float(scale["slope"])>0 and 0<=float(scale["threshold"])<=1
            and np.isfinite([scale["slope"],scale["intercept"],scale["threshold"]]).all()):
        raise ValueError("invalid frozen calibration")
    return cfg,weights


def view(image):
    c=nib.as_closest_canonical(image)
    array,bounds=physical_view(c.dataobj,c.header.get_zooms()[:3])
    return array,bounds,c.header.get_zooms()[2]


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        yield


def link_artifact(actual, destination):
    if actual == destination:
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and os.path.samefile(actual, destination):
        return
    temporary=destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        os.link(actual,temporary)
    except OSError as error:
        if error.errno!=18:
            raise
        temporary.symlink_to(actual)
    temporary.replace(destination)


class Generator:
    def __init__(self, cfg, checked, device, shared):
        self.config=cfg
        self.weights=checked
        self.device=device
        self.shared=shared
        self.v5=None
        self.refiner=None

    def descriptor(self,domain):
        if domain=="G3-A":
            return {"domain":domain,"weights":{k:self.weights[k] for k in ("g1","g3a_refiner")},
                    "restoration":"E09 full native float32","code":sha256(HERE/"g3a_native.py")}
        if domain=="V5-G3A-fusion":
            return {"domain":domain,"v5":self.descriptor("V5"),"g3a":self.descriptor("G3-A"),
                    "v5_share":float(self.config["generator"]["v5_share"])}
        result={"domain":domain,"weights":{k:self.weights[k] for k in ("v2","v4","v5_refiner",*PRIOR_WEIGHTS)},
                "protocol":PROTOCOL,"code":sha256(HERE/"generation_v5.py"),"gain":1.}
        if domain=="V5-refined":
            result.update(gain=float(self.config["generator"]["refined_gain"]),refiner=self.weights["e11_refiner"])
        return result

    def get(self,domain,case,source,source_id,target):
        descriptor=self.descriptor(domain)
        provenance={"case_id":case,"source":source_id,"generation":descriptor}
        key=json_digest(provenance)
        dest=target if self.shared is None else self.shared/"images"/f"{key}.nii.gz"
        side=dest.with_name(dest.name+".json")
        with exclusive(dest.with_name(dest.name+".lock")):
            if side.is_file() and dest.is_file():
                existing=read_json(side)
                reusable=(all(existing.get(k)==v for k,v in provenance.items())
                          and existing["output_sha256"]==sha256(dest))
                if reusable:
                    image=nib.load(str(dest),mmap=True)
                    verify_native(nib.load(str(source),mmap=True),image,"g3a" if domain=="G3-A" else "v5")
                    link_artifact(dest,target)
                    return existing
            began=time.monotonic()
            prior=None
            if domain=="G3-A":
                command=[sys.executable,str(HERE/"g3a_native.py"),"--source",str(source),"--output",str(dest),
                         "--device",str(self.device)]
                for role,flag in (("g1","g1"),("g3a_refiner","refiner")):
                    command.extend((f"--{flag}",self.weights[role]["path"],
                                    f"--{flag}-sha256",self.weights[role]["sha256"]))
                subprocess.run(command,check=True)
                image=nib.load(str(dest),mmap=True)
            elif domain=="V5-G3A-fusion":
                v5_file=target.parent/"internal_v5"/target.name
                g3a_file=target.parent/"internal_g3a"/target.name
                self.get("V5",case,source,source_id,v5_file)
                self.get("G3-A",case,source,source_id,g3a_file)
                n=nib.load(str(v5_file),mmap=True)
                g=nib.load(str(g3a_file),mmap=True)
                a=np.asanyarray(n.dataobj)
                b=np.asarray(g.dataobj,dtype=np.float32)
                if not np.isfinite(b).all():
                    raise ValueError("nonfinite G3-A HU")
                ratio=np.float32(descriptor["v5_share"])
                values=np.clip(np.rint(ratio*a+(np.float32(1.)-ratio)*b),-32768,32767).astype(np.int16)
                image=nib.Nifti1Image(values,n.affine,header=n.header.copy())
                image.set_data_dtype(np.int16)
                image.header.set_slope_inter(1.,0.)
                from validate_cta import write_native_nifti
                write_native_nifti(dest,image)
            else:
                if self.v5 is None:
                    private=(self.shared if self.shared is not None else target.parent)/"priors"
                    self.v5=V5Pipeline(self.device,self.weights,prior_dir=private)
                base,local,prior=self.v5.components(source,source_id)
                if domain=="V5-refined" and self.refiner is None:
                    from aorta_v5 import RECIPE, Refiner
                    state=torch.load(self.weights["e11_refiner"]["path"],map_location="cpu",weights_only=True)
                    if state["recipe"]!=RECIPE:
                        raise ValueError("incompatible refiner")
                    self.refiner=Refiner().to(self.device,memory_format=torch.channels_last_3d).eval()
                    self.refiner.load_state_dict(state["model"],strict=True)
                image=self.v5.synthesis(base,local,descriptor["gain"],
                                        self.refiner if domain=="V5-refined" else None)
                self.v5.save(dest,image)
            saved=nib.load(str(dest),mmap=True)
            verify_native(nib.load(str(source),mmap=True),saved,"g3a" if domain=="G3-A" else "v5")
            values=np.asanyarray(image.dataobj)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite generated HU {case}")
            record={**provenance,"status":"COMPLETE","created":now(),"seconds":time.monotonic()-began,
                    "output_sha256":sha256(dest),"native_hu_sha256":array_bytes_hash(values,order="F"),
                    "shape":list(saved.shape),"affine":saved.affine.tolist(),"dtype":str(saved.get_data_dtype()),
                    "qform_code":int(saved.header["qform_code"]),"sform_code":int(saved.header["sform_code"]),
                    "hu_min":float(values.min()),"hu_max":float(values.max()),"prior":prior}
            atomic_json(side,record)
            link_artifact(dest,target)
            return record


def load_classifiers(cfg,weights,device):
    models=[]
    for member in cfg["classifier"]["members"]:
        model,signature=load_model(weights[member["role"]]["path"],device)
        domain=member["domain"]
        if json_digest(signature)!=member["checkpoint_signature_sha256"]:
            raise ValueError(f"classifier signature mismatch for {member['name']}")
        if signature.get("pretrained_sha256")!=weights["flexict"]["sha256"]:
            raise ValueError("classifier differs from frozen FlexiCT pretraining")
        enabled=signature.get("allowed_inference_domains")
        if enabled is not None:
            if domain not in enabled:
                raise ValueError(f"{domain} was not approved for classifier {member['name']}")
            lineage=signature.get("train_lineages",{}).get(domain,{})
            if domain=="V5-refined" and (
                    lineage["refiner"]["sha256"]!=weights["e11_refiner"]["sha256"] or
                    lineage["gain"]!=cfg["generator"]["refined_gain"]):
                raise ValueError("matched classifier refiner or gain differs from the frozen generator")
            if domain=="V5-G3A-fusion" and (lineage["v5_share"]!=cfg["generator"]["v5_share"] or
                    any(lineage["g3a"][k]!=weights[k] for k in ("g1","g3a_refiner"))):
                raise ValueError("matched classifier fusion identity differs from the frozen generator")
        elif signature.get("lineage")!=LINEAGES.get(domain):
            raise ValueError(f"historical classifier generation lineage differs for {member['name']}")
        models.append(model)
    return models


@torch.inference_mode()
def classify(cfg,models,device,source,views):
    plain,bounds,spacing=view(nib.load(str(source),mmap=True))
    cached={}
    logits={}
    for member,model in zip(cfg["classifier"]["members"],models):
        domain=member["domain"]
        if domain not in cached:
            arrays=(plain,)
            if domain!="NCCT":
                candidate,pair_bounds,_=view(nib.load(str(views[domain]),mmap=True))
                if pair_bounds!=bounds:
                    raise ValueError(f"native physical classifier crops differ for {domain}")
                arrays=(plain,candidate)
            cached[domain]={"inputs":prepare_domains(arrays,bounds,device,spacing_z=spacing),
                            "view_hu_sha256":array_bytes_hash(arrays[-1])}
        with amp(device):
            output=model(*(x[None] for x in cached[domain]["inputs"]))
        logits[member["name"]]=float(output.float().item())
    scalar,raw=combine_logits(np.asarray(list(logits.values()))[:,None],cfg["classifier"]["combine"])
    cal=cfg["classifier"]["calibration"]
    p=float(raw[0]) if cal["kind"]=="raw" else float(expit(np.float64(cal["slope"])*scalar[0]+cal["intercept"]))
    return {"member_logits":logits,"raw_logit":float(scalar[0]),"raw_probability":float(raw[0]),
            "probability":p,"threshold":float(cal["threshold"]),"prediction":int(p>=cal["threshold"]),
            "class_views":{domain:r["view_hu_sha256"] for domain,r in cached.items()},
            "ncct_view_hu_sha256":array_bytes_hash(plain),"bounds":bounds}


def final_csv(output,records):
    if not records:
        return
    rows=[{"case_id":r["case_id"],"probability":r["classification"]["probability"],
           "predicted_label":r["classification"]["prediction"],"raw_probability":r["classification"]["raw_probability"],
           "raw_logit":r["classification"]["raw_logit"],"scta":r["output"]} for r in records]
    write_csv(output,rows)


def completed(output,case,queue_hash,config_hash,source_id,cfg):
    path=output/"case"/f"{case}.json"
    if not path.is_file():
        return None
    record=read_json(path)
    if ((record.get("status"),record.get("queue_sha256"),record.get("config_sha256"),record.get("source"))
            != ("COMPLETE",queue_hash,config_hash,source_id)):
        return None
    primary=cfg["generator"]["domain"]
    members=cfg["classifier"]["members"]
    expected={primary,*(m["domain"] for m in members if m["domain"]!="NCCT")}
    if set(record.get("generation",{}))!=expected or set(record.get("outputs",{}))!=expected:
        return None
    for domain in expected:
        actual=output_path(output,case,domain,primary)
        produced=record["generation"][domain]
        if (record["outputs"][domain]!=str(actual) or produced.get("source")!=source_id
                or not actual.is_file() or sha256(actual)!=produced.get("output_sha256")):
            return None
    prediction=record["classification"]
    if (set(prediction["member_logits"])!={m["name"] for m in members}
            or not np.isfinite(list(prediction["member_logits"].values())).all()
            or not 0 <= prediction["probability"] <= 1
            or prediction["threshold"]!=cfg["classifier"]["calibration"]["threshold"]
            or prediction["prediction"]!=int(prediction["probability"]>=prediction["threshold"])
            or record["output"]!=record["outputs"][primary]
            or record["output_sha256"]!=record["generation"][primary]["output_sha256"]):
        return None
    return record


def output_path(output,case,domain,primary):
    directory=output/"scta" if domain==primary else output/"internal"/domain
    return directory/f"{case}_enhance.nii.gz"


def merge(args,cfg,weights,queue,queue_hash,config_hash):
    expected={case:str(source) for case,source in queue}
    identity_expected={"queue_sha256":queue_hash,"config_sha256":config_hash,"weights":weights,
                       "shards":args.shards}
    all_cases={}
    for s in range(args.shards):
        path=args.output_dir/f"shard_{s:03d}.json"
        shard=read_json(path)
        if (shard["status"]!="COMPLETE" or shard["shard"]!=s
                or any(shard.get(k)!=v for k,v in identity_expected.items())):
            raise ValueError(f"shard configuration, model or queue differs: {path}")
        assigned={case for case,_ in queue[s::args.shards]}
        if set(shard["cases"])!=assigned or assigned & all_cases.keys():
            raise ValueError(f"incomplete or overlapping shard {s}")
        for case in assigned:
            source=Path(expected[case])
            source_id=identity(source,sha256(source))
            record=completed(args.output_dir,case,queue_hash,config_hash,source_id,cfg)
            if record is None or json_digest(record)!=shard["cases"][case]:
                raise ValueError(f"missing or altered case output {case}")
            all_cases[case]=record
    if set(all_cases)!=set(expected):
        raise ValueError("merged case set differs from expected NCCT queue")
    for case,record in all_cases.items():
        source_img=nib.load(expected[case],mmap=True)
        for domain,path in record["outputs"].items():
            verify_native(source_img,nib.load(path,mmap=True), "g3a" if domain=="G3-A" else "v5")
    final_csv(args.output_dir/"diagnosis_predictions.csv",[all_cases[c] for c,_ in queue])
    atomic_json(args.output_dir/"inference_record.json",{
        **identity_expected,"status":"COMPLETE","case_ids":list(expected),"cases":len(all_cases),"completed_at":now()})
    print(f"Merged and verified {len(all_cases)} patient outputs",flush=True)


def bind_output(args,queue_hash,config_hash):
    expected={"queue_sha256":queue_hash,"config_sha256":config_hash,"shards":args.shards}
    path=args.output_dir/"job.json"
    with exclusive(args.output_dir/"job.lock"):
        if path.exists():
            if read_json(path)!=expected:
                raise ValueError("output directory belongs to a different frozen configuration or input queue")
        elif args.merge:
            raise ValueError("missing inference job identity on merge")
        else:
            atomic_json(path,expected)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input",type=Path)
    src.add_argument("--input-dir",type=Path)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--generation-cache",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--merge",action="store_true")
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:
        parser.error("require 0 <= shard < shards")
    args.output_dir=args.output_dir.resolve()
    if args.generation_cache is not None:
        args.generation_cache=args.generation_cache.resolve()
    if args.input_dir is not None and args.input_dir.resolve()==args.output_dir:
        parser.error("the output directory must differ from the input queue")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    queue=input_queue(args)
    # Size and timestamp keep queue identity cheap and content SHA256 binds every completed case.
    queue_hash=json_digest([[case,identity(path)] for case,path in queue])
    cfg,weights=verify_config(args.config)
    config_hash=sha256(args.config)
    bind_output(args,queue_hash,config_hash)
    if args.merge:
        with exclusive(args.output_dir/"merge.lock"):
            merge(args,cfg,weights,queue,queue_hash,config_hash)
        return
    with exclusive(args.output_dir/f"shard_{args.shard:03d}.lock"):
        infer(args,cfg,weights,queue,queue_hash,config_hash)


def infer(args,cfg,weights,queue,queue_hash,config_hash):
    from runtime import G0
    G0.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    torch_runtime()
    torch.cuda.set_device(device)
    generator=Generator(cfg,weights,device,args.generation_cache)
    models=load_classifiers(cfg,weights,device)
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    selected=queue[args.shard::args.shards]
    records=[]
    for case,source in selected:
        if stopped:
            break
        source_record=identity(source,sha256(source))
        previous=completed(args.output_dir,case,queue_hash,config_hash,source_record,cfg)
        if previous is not None:
            records.append(previous)
            continue
        tick=time.monotonic()
        main_domain=cfg["generator"]["domain"]
        domains=dict.fromkeys((main_domain,*(m["domain"] for m in cfg["classifier"]["members"])))
        paths={}
        generation={}
        for domain in domains:
            if domain=="NCCT":
                continue
            target=output_path(args.output_dir,case,domain,main_domain)
            paths[domain]=target
            generation[domain]=generator.get(domain,case,source,source_record,target)
        classified=classify(cfg,models,device,source,paths)
        record={"status":"COMPLETE","case_id":case,"queue_sha256":queue_hash,"config_sha256":config_hash,
                "source":source_record,"output":str(paths[main_domain]),"output_sha256":generation[main_domain]["output_sha256"],
                "generation":generation,"outputs":{d:str(p) for d,p in paths.items()},
                "classification":classified,"seconds":time.monotonic()-tick}
        atomic_json(args.output_dir/"case"/f"{case}.json",record)
        records.append(record)
        for image in paths.values():
            drop(image)
        drop(source)
        print(f"{case}: p={classified['probability']:.8f}, elapsed {record['seconds']:.2f}s",flush=True)
    shard_record={"status":"COMPLETE" if len(records)==len(selected) else "PARTIAL",
                  "queue_sha256":queue_hash,"config_sha256":config_hash,"weights":weights,
                  "shard":args.shard,"shards":args.shards,"device":str(device),
                  "cases":{r["case_id"]:json_digest(r) for r in records}}
    atomic_json(args.output_dir/f"shard_{args.shard:03d}.json",shard_record)
    if args.shards==1 and shard_record["status"]=="COMPLETE":
        final_csv(args.output_dir/"diagnosis_predictions.csv",records)
        atomic_json(args.output_dir/"inference_record.json",shard_record)


if __name__=="__main__":
    main()
