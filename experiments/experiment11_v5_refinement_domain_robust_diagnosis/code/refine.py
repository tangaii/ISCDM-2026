"""Continue three V5 refiners from epoch 13 using the same sampled XYZ patches."""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np
import torch
from torch import nn

from runtime import RUNS, atomic_json, cases, checked_weights, identity, json_digest, read_json, sha256, stop_signal, torch_runtime, write_csv
from generation_v5 import inputs_for, atomic_npz
from local_cache import CACHE, METRICS, projected, score_local
from aorta_v5 import (PATCH, RECIPE, Refiner, correct, loss_function, weighted_mean)
from train_cta import load_checkpoint

SEED = 503
EPOCHS = 12
BATCH = 64
PER_CASE = 12
ARMS = ("G1-B","G1-C","G1-D")
GAINS = (0.75, 1., 1.25)


def cache_index(split, verify=False):
    indexed = {}
    for row in cases(split):
        case=row["id"]
        file=CACHE/split/f"{case}.npz"
        metadata=read_json(file.with_suffix(".json"))
        current=identity(file)
        declared=metadata["cache"]
        if current!={k:v for k,v in declared.items() if k!="sha256"}:
            raise ValueError(f"changed generator cache {file}")
        if verify and sha256(file)!=declared["sha256"]:
            raise ValueError(f"generator cache hash mismatch {file}")
        indexed[case]=file
    return indexed


def make_plan(paths, destination):
    ids, data = [], []
    for case,path in paths.items():
        with np.load(path,allow_pickle=False) as fields:
            if bool(fields["empty"]):
                continue
            ids.append(case)
            data.append((fields["anchors"], np.asarray(fields["base"].shape)))
    if not ids:
        raise ValueError("no nonempty NCCT training priors")
    rng=np.random.default_rng(SEED)
    plan=np.empty((EPOCHS,len(ids)*PER_CASE,6),dtype=np.int32)
    for epoch in range(EPOCHS):
        rows=[]
        for group in rng.permutation(2*len(ids)):
            index=int(group//2)
            anchors,shape=data[index]
            for _ in range(PER_CASE//2):
                center=anchors[rng.integers(len(anchors))]+rng.integers(-5,6,size=3)
                start=np.clip(center-np.asarray(PATCH)//2,0,np.maximum(shape-PATCH,0))
                flips=rng.random(2)<.5
                rows.append([index,*start,*flips])
        plan[epoch]=rows
    atomic_npz(destination,ids=np.asarray(ids),sample_plan=plan)
    print(f"Saved common sample plan for {len(ids)} participants and {EPOCHS} epochs",flush=True)


class PatchReader:
    def __init__(self,ids,paths):
        self.paths=[paths[case] for case in ids]
        self.recent=OrderedDict()

    def patch(self,row):
        case,x,y,z,flip_x,flip_y=map(int,row)
        if case not in self.recent:
            with np.load(self.paths[case],allow_pickle=False) as fields:
                self.recent[case]=(inputs_for(fields),tuple(fields[key] for key in ("base","target","near")))
            if len(self.recent)>6:
                self.recent.popitem(last=False)
        self.recent.move_to_end(case)
        inputs,goals=self.recent[case]
        region=tuple(slice(start,start+extent) for start,extent in zip((x,y,z),PATCH))
        patch=inputs[(slice(None),*region)]
        target=np.stack([goal[region] for goal in goals])
        padding=[(0,max(0,n-k)) for n,k in zip(PATCH,patch.shape[1:])]
        if any(hi for _,hi in padding):
            patch=np.pad(patch,[(0,0),*padding])
            target=np.pad(target,[(0,0),*padding])
        axes=tuple(i for i,flip in zip((1,2),(flip_x,flip_y)) if flip)
        return np.flip(patch,axes), np.flip(target,axes)


def objective(arm, correction, goals):
    original=loss_function(correction,goals)
    if arm=="G1-B":
        return original
    base,target,mask=goals.split(1,dim=1)
    residual=(base+correction).clamp(-1000,3000)-target.clamp(-1000,3000)
    squared=weighted_mean((residual/250).square(),mask)
    result=original+.10*squared
    if arm=="G1-D":
        # The original operator uses normalized predictions in XYZ layout.
        error=(base+correction).clamp(-1000,3000)/4000-target.clamp(-1000,3000)/4000
        axes=[]
        for axis in (-3,-2,-1):
            n=mask.size(axis)-1
            support=mask.narrow(axis,0,n)*mask.narrow(axis,1,n)
            axes.append(weighted_mean(error.diff(dim=axis).abs(),support)*(4000/250))
        result=result+.15*(sum(axes)/3-axes[-1])
    return result


@torch.inference_mode()
def validation(model, val, device, gains=(1.,)):
    model.eval()
    start=time.monotonic()
    rows={gain:[] for gain in gains}
    def score(case_id, local, correction):
        return {gain:{"case_id":case_id,**score_local(local,projected(local,correction,gain))} for gain in gains}

    with ThreadPoolExecutor(max_workers=1) as worker:
        pending=None
        for case_id,path in val.items():
            with np.load(path,allow_pickle=False) as fields:
                local={name:fields[name] for name in fields.files}
            correction=None if bool(local["empty"]) else correct(model,inputs_for(local),device=device)
            if pending is not None:
                for gain,result in pending.result().items():
                    rows[gain].append(result)
            pending=worker.submit(score,case_id,local,correction)
        if pending is not None:
            for gain,result in pending.result().items():
                rows[gain].append(result)
    return {str(gain):{"metrics":{k:float(np.mean([row[k] for row in batch],dtype=np.float64))
                                  for k in batch[0] if k!="case_id" and not k.endswith(("count","centres"))},
                       "rows":batch} for gain,batch in rows.items()},time.monotonic()-start


def checkpoint(path, payload):
    temp=path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as file:
        torch.save(payload,file)
        file.flush()
        os.fdatasync(file.fileno())
    temp.replace(path)


def settings(paths,plan,arm,microbatch):
    return {"group":arm,"initial":checked_weights(("v5_refiner",))["v5_refiner"],
            "recipe":RECIPE,"seed":SEED,"train_cohort":"Train158","val_cohort":"Val40",
            "initial_epoch":13,"epochs":EPOCHS,"patch_xyz":list(PATCH),"patches_per_case":PER_CASE,
            "sample_plan_sha256":sha256(plan),"cache_index_sha256":json_digest(
                {split:{case:read_json(p.with_suffix(".json"))["cache"]["sha256"] for case,p in items.items()}
                 for split,items in paths.items()}),
            "training_source_sha256":sha256(__file__),
            "effective_batch":BATCH,"microbatch":microbatch,"optimizer":"AdamW","learning_rate":1e-4,
            "weight_decay":2e-4,"lowest_lr":1e-5,"precision":"bf16","gain":1.0,"grad_clip":1.,"scheduler":"cosine"}


def initialized_model(device,sig):
    state=load_checkpoint(sig["initial"]["path"])
    if state["recipe"]!=RECIPE or state["best_epoch"]!=13 or float(state["gain"])!=1.:
        raise ValueError("unexpected frozen V5 recipe / best epoch / gain")
    model=Refiner().to(device,memory_format=torch.channels_last_3d)
    model.load_state_dict(state["model"],strict=True)
    return model


def train(args,paths,device):
    stop=stop_signal()
    run=RUNS/args.arm
    run.mkdir(exist_ok=True)
    plan_path=CACHE/"sample_plan.npz"
    sig=settings(paths,plan_path,args.arm,args.microbatch)
    atomic_json(run/"config.json",sig)
    with np.load(plan_path,allow_pickle=False) as file:
        ids=file["ids"].tolist()
        plan=file["sample_plan"]
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    model=initialized_model(device,sig)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=2e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS,eta_min=1e-5)
    reader=PatchReader(ids,paths["train"])
    stage={"epoch":1,"index":0,"steps":0,"loss_sum":0.,"history":[],"best":None,"seconds":0.,
           "eval_seconds":0.,"peak_allocated_gib":0.,"peak_reserved_gib":0.}
    path=run/"latest.pt"
    if path.is_file():
        state=torch.load(path,map_location="cpu",weights_only=True)
        if sig!=state["signature"]:
            raise ValueError("refiner resume configuration changed")
        model.load_state_dict(state["model"],strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        stage.update(state["stage"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["device_rng"],device)
        nprng=state["numpy_rng"]
        np.random.set_state((nprng[0],np.asarray(nprng[1],dtype=np.uint32),*nprng[2:]))
        del state
    started=time.monotonic()
    already=stage["seconds"]

    def elapsed():
        stage["seconds"]=already+time.monotonic()-started
        stage["peak_allocated_gib"]=max(stage["peak_allocated_gib"],torch.cuda.max_memory_allocated(device)/2**30)
        stage["peak_reserved_gib"]=max(stage["peak_reserved_gib"],torch.cuda.max_memory_reserved(device)/2**30)

    def snapshot():
        elapsed()
        nprng=np.random.get_state()
        checkpoint(path,{"signature":sig,"recipe":RECIPE,"model":model.state_dict(),
            "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"stage":stage,
            "cpu_rng":torch.get_rng_state(),"device_rng":torch.cuda.get_rng_state(device),
            "numpy_rng":[nprng[0],nprng[1].tolist(),*nprng[2:]]})

    def progress(status):
        elapsed()
        atomic_json(run/"progress.json",{"status":status,"eligible_cases":len(ids),
                    **{k:v for k,v in stage.items() if k!="history"}})
        print(f"{args.arm}: {status}, epoch {stage['epoch']}, updates {stage['steps']}, {stage['seconds']:.1f}s",flush=True)

    for epoch in range(stage["epoch"],EPOCHS+1):
        model.train()
        picks=plan[epoch-1]
        for index in range(stage["index"],len(picks),BATCH):
            if stop:
                snapshot()
                progress("PARTIAL")
                return
            batch=picks[index:index+BATCH]
            optimizer.zero_grad(set_to_none=True)
            if args.microbatch != BATCH and len(batch)>args.microbatch:
                raise ValueError("V5 weighted loss must normalize globally per effective batch")
            pair=list(zip(*(reader.patch(row) for row in batch)))
            inputs=torch.from_numpy(np.stack(pair[0])).to(device,memory_format=torch.channels_last_3d)
            goals=torch.from_numpy(np.stack(pair[1])).to(device)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                correction=model(inputs)
            loss=objective(args.arm,correction,goals)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            stage["steps"]+=1
            stage["index"]=index+len(batch)
            stage["loss_sum"]+=float(loss.item())
            if stage["steps"]%15==0:
                progress("TRAINING")
        if stop:
            snapshot()
            progress("PARTIAL")
            return
        scheduler.step()
        scored,seconds=validation(model,paths["val"],device)
        stage["eval_seconds"]+=seconds
        row={"epoch":epoch,"steps":stage["steps"],"loss":stage["loss_sum"]/int(np.ceil(len(picks)/BATCH)),
             "val":scored["1.0"]["metrics"],"validation_seconds":seconds}
        stage["history"].append(row)
        if stage["best"] is None or row["val"]["roi_mae_hu"]<stage["best"]["val"]["roi_mae_hu"]:
            stage["best"]=row
            weight={"signature":sig,"recipe":RECIPE,"model":model.state_dict(),
                    "history":stage["history"],"gain":1.,"best_epoch":epoch,
                    "best":row["val"]["roi_mae_hu"],"best_record":row}
            checkpoint(run/"best.pt",weight)
            write_csv(run/"val_best.csv",scored["1.0"]["rows"])
        stage.update(epoch=epoch+1,index=0,loss_sum=0.)
        snapshot()
        atomic_json(run/"epoch_metrics.json",stage["history"])
        progress("VALIDATED")
    elapsed()
    atomic_json(run/"training.json",{"status":"COMPLETE","eligible_cases":len(ids),"epochs":EPOCHS,
                                    "empty_priors":sorted(set(paths["train"])-set(ids)),**stage})
    progress("COMPLETE")


def gains(args,paths,device):
    state=load_checkpoint(RUNS/args.arm/"best.pt")
    model=Refiner().to(device,memory_format=torch.channels_last_3d)
    model.load_state_dict(state["model"],strict=True)
    scores,seconds=validation(model,paths["val"],device,GAINS)
    path=RUNS/args.arm
    for gain,entry in scores.items():
        write_csv(path/f"val_gain_{gain}.csv",entry["rows"])
    atomic_json(path/"val_gains.json",{"seconds":seconds,
                "metrics":{g:entry["metrics"] for g,entry in scores.items()}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("plan",*ARMS))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--microbatch",type=int,default=BATCH,choices=(BATCH,))
    parser.add_argument("--gains",action="store_true")
    args=parser.parse_args()
    torch_runtime()
    paths={split:cache_index(split,verify=args.arm=="plan") for split in ("train","val")}
    if args.arm=="plan":
        make_plan(paths["train"],CACHE/"sample_plan.npz")
        return
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support is required for formal training")
    if args.gains:
        gains(args,paths,device)
    else:
        train(args,paths,device)


if __name__=="__main__":
    main()
