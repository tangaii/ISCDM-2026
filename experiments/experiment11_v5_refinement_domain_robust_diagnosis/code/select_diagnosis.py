"""Select fixed diagnosis candidates on Val40 and compare paired old-Test200 outcomes."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import binomtest, spearmanr
from sklearn.model_selection import StratifiedKFold

from runtime import E09,E10,ROOT,RUNS,atomic_json,cases,read_csv,read_json,sha256,write_csv
from classification_metrics import metrics,score

OUTPUT=ROOT/"results"/"diagnosis"
ENS_ARMS = ("G2-B","G2-C","G2-D")
TEN=E10/"runs/G2_V5_DeltaFusion"
NINE=E09/"runs/G3_diagnosis_ensemble/seed503"


@dataclass(frozen=True)
class Candidate:
    name: str
    members: tuple
    combine: str = "single"
    historical_calibration: tuple | None = None


def members():
    result={"E09-503":(NINE,NINE,"G3-A")}
    for seed in (503,1208,2026):
        result[f"E10-{seed}"]=(TEN/f"seed{seed}",E10/f"results/G2_V5_seed{seed}","V5")
    for arm in (*ENS_ARMS,"G2-E","G4-match"):
        for seed in (503,1208):
            name=f"{arm}-{seed}"
            run=RUNS/arm/f"seed{seed}"
            if ((run/"training.json").is_file() and read_json(run/"training.json")["status"]=="COMPLETE"
                    and ((arm!="G4-match" and seed==503) or (run/"test_metrics.json").is_file())):
                domain=read_json(run/"config.json")["allowed_inference_domains"][0]
                result[name]=(run,run,domain)
    return result


def ordered_cohort(split):
    values=cases(split)
    return [row["id"] for row in values],np.asarray([int(row["label"]) for row in values],dtype=np.int64)


def prediction_source(name, source, split):
    run, root, domain=source[name]
    path=root/f"{split}_predictions.csv" if name.startswith(("E09","E10")) else root/f"{split}_{domain}.csv"
    records=read_csv(path)
    ids,y=ordered_cohort(split)
    indexed={str(row["case_id"]):row for row in records}
    if set(indexed)!=set(ids) or len(indexed)!=len(records):
        raise ValueError(f"patient set or repeated ID in {path}")
    if not np.array_equal([int(indexed[k]["label"]) for k in ids], y):
        raise ValueError(f"truth mismatch {path}")
    z=np.asarray([float(indexed[k]["logit"]) for k in ids],dtype=np.float64)
    p=np.asarray([float(indexed[k]["probability"]) for k in ids],dtype=np.float64)
    tolerance=2e-7 if name.startswith("E09") else 1e-12
    if not np.isfinite(z).all() or not np.allclose(expit(z),p,atol=tolerance,rtol=0):
        raise ValueError(f"probability/logit mismatch {path}")
    return z,path


def combine_logits(logits,method):
    logits=np.asarray(logits,dtype=np.float64)
    if method=="single":
        if len(logits)!=1:
            raise ValueError("single predictor expects exactly one model")
        return logits[0],expit(logits[0])
    if method=="probability_mean":
        p=expit(logits).mean(axis=0,dtype=np.float64)
        return logit(np.clip(p,np.finfo(np.float64).eps,1-np.finfo(np.float64).eps)),p
    if method=="logit_mean":
        z=logits.mean(axis=0,dtype=np.float64)
        return z,expit(z)
    raise ValueError(f"unsupported probability fusion {method}")


def fit_calibration(kind,z,y):
    if kind=="raw":
        return 1.,0.
    def loss(params):
        slope=np.exp(params[0])
        intercept=params[1] if kind=="platt" else 0.
        pred=slope*z+intercept
        # Small fixed penalty discourages extreme fits on separable Val folds.
        return float((np.logaddexp(0,pred)-y*pred).mean()+.01*np.square(params).sum())
    bounds=[(-2.3,2.3)] if kind=="temperature" else [(-2.3,2.3),(-10,10)]
    fit=minimize(loss,np.zeros(len(bounds)),method="L-BFGS-B",bounds=bounds)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"calibration optimizer did not finish for {kind}")
    return float(np.exp(fit.x[0])),float(fit.x[1] if kind=="platt" else 0.)


def choose_threshold(y,p):
    levels=np.unique(p)
    choices=np.unique(np.r_[.5, (levels[:-1]+levels[1:])/2.])
    return float(max(choices,key=lambda t: (score(metrics(y,p,float(t))), t==.5, -abs(t-.5), t)))


def calibrate(z,p,y):
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=503).split(z,y))
    records={}
    for kind in ("raw","temperature","platt"):
        cv=p.copy()
        if kind!="raw":
            for fit,tune in folds:
                slope,intercept=fit_calibration(kind,z[fit],y[fit])
                cv[tune]=expit(slope*z[tune]+intercept)
        slope,intercept=fit_calibration(kind,z,y)
        val=p if kind=="raw" else expit(slope*z+intercept)
        threshold=choose_threshold(y,val)
        records[kind]={"slope":slope,"intercept":intercept,"threshold":threshold,
                       "fixed_0_5":metrics(y,val),"frozen":metrics(y,val,threshold),
                       "cv":{k:v for k,v in metrics(y,cv).items() if k in ("brier","logloss","ece")}}
    pick="raw"
    for kind in ("temperature","platt"):
        old,new=records[pick]["cv"],records[kind]["cv"]
        if old["logloss"]-new["logloss"]>=.005 and new["brier"]<=old["brier"]:
            pick=kind
    return pick,records


def pair_stats(labels,pred,base,predicted,baseline):
    rng=np.random.default_rng(503)
    correct=predicted==labels
    reference=baseline==labels
    pos=np.flatnonzero(labels==1)
    neg=np.flatnonzero(labels==0)
    pdraw=rng.integers(len(pos),size=(2000,len(pos)))
    ndraw=rng.integers(len(neg),size=(2000,len(neg)))
    def u(p):
        diff=p[pos,None]-p[None,neg]
        return (diff>0)+.5*(diff==0)
    ranking=u(pred)-u(base)
    auc=ranking[pdraw[:,:,None],ndraw[:,None,:]].mean(axis=(1,2))
    right=correct.astype(float)-reference.astype(float)
    iid=rng.integers(len(labels),size=(2000,len(labels)))
    acc=right[iid].mean(axis=1)
    wins=int((correct&~reference).sum())
    losses=int((reference&~correct).sum())
    return {"n":len(labels),"draws":2000,"direction":"candidate minus baseline",
            "auroc":{"delta":float(ranking.mean()),"ci95":np.quantile(auc,[.025,.975]).tolist(),
                     "resampling":"stratified patient paired"},
            "acc":{"delta":float(right.mean()),"ci95":np.quantile(acc,[.025,.975]).tolist(),
                   "resampling":"patient paired"},
            "mcnemar_two_sided":float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
            "pearson":float(np.corrcoef(pred,base)[0,1]),
            "spearman":float(spearmanr(pred,base).statistic),
            "candidate_only_correct":wins,"baseline_only_correct":losses,
            "both_wrong":int((~correct&~reference).sum()),"both_correct":int((correct&reference).sum())}


def training_pick(source):
    choices={}
    for arm in ENS_ARMS:
        for seed in (503,1208):
            name=f"{arm}-{seed}"
            if name not in source or not (source[name][0]/"test_metrics.json").is_file():
                continue
            training=read_json(source[name][0]/"training.json")
            choices[name]=(round(training["best"]["score"],12),-ENS_ARMS.index(arm),-seed)
    if not choices:
        return None
    return max(choices,key=choices.get)


def inherited_calibration(path, compiled=False):
    source=read_json(path)
    params=source["calibration"] if compiled else source["classifier"]["calibration"]
    return (float(params["slope"]),float(params["intercept"]),
            float(source["threshold"] if compiled else params["threshold"]),str(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-only",action="store_true",
                        help="write an explicitly partial historical/interim comparison when main models are pending")
    args=parser.parse_args()
    tick=time.monotonic()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    source=members()
    finalist=training_pick(source)
    required={f"{a}-503" for a in (*ENS_ARMS,"G2-E")}
    if not args.available_only and not required.issubset(source):
        raise RuntimeError(f"incomplete formal classifiers: {sorted(required-set(source))}")
    nominal=[Candidate(name,(name,)) for name in source]
    nominal+=[Candidate("E09-503-historical",("E09-503",),historical_calibration=inherited_calibration(
        E10/"final_selection/system_C_historical.json")),
              Candidate("E10-1208-historical",("E10-1208",),historical_calibration=inherited_calibration(
        E10/"results/G2_V5_seed1208/calibration/selection.json",compiled=True)),
              Candidate("E10-2026-historical",("E10-2026",),historical_calibration=inherited_calibration(
        E10/"final_selection/system_B_shared.json"))]
    nominal+= [Candidate("G3-A",("E10-503","E10-1208","E10-2026"),"probability_mean"),
               Candidate("G3-A-historical-raw",("E10-503","E10-1208","E10-2026"),"probability_mean",
                         historical_calibration=(1.,0.,.5,"E10 original equal raw probabilities at fixed 0.5")),
               Candidate("G3-B",("E09-503","E10-503"),"logit_mean"),
               Candidate("E10-Val-preselected-heterogeneous",("E09-503","E10-2026"),"logit_mean")]
    if finalist and "G2-E-503" in source:
        nominal += [Candidate("G3-C",(finalist,"E10-503"),"probability_mean"),
                    Candidate("G3-D",(finalist,"E10-503"),"logit_mean"),
                    Candidate("G3-E",(finalist,"G2-E-503"),"probability_mean"),
                    Candidate("G3-F",(finalist,"E10-503","G2-E-503"),"probability_mean")]
    records, retained, comparisons = {},{},{}
    ids_val,y_val=ordered_cohort("val")
    ids_test,y_test=ordered_cohort("test")
    provenance={}
    for candidate in nominal:
        try:
            members_val=[prediction_source(m,source,"val") for m in candidate.members]
            members_test=[prediction_source(m,source,"test") for m in candidate.members]
        except FileNotFoundError:
            if args.available_only:
                continue
            raise
        for m,(_,val_file),(_,test_file) in zip(candidate.members,members_val,members_test):
            if m not in provenance:
                run, _, domain = source[m]
                provenance[m]={"checkpoint":str(run/"best.pt"),"sha256":sha256(run/"best.pt"),
                               "training":str(run/"training.json"),"domain":domain,
                               "val_predictions_sha256":sha256(val_file),"test_predictions_sha256":sha256(test_file)}
        z,p=combine_logits([t[0] for t in members_val],candidate.combine)
        zz,pp=combine_logits([t[0] for t in members_test],candidate.combine)
        best,grid=calibrate(z,p,y_val)
        if candidate.historical_calibration:
            slope,intercept,threshold,path=candidate.historical_calibration
            stability=expit(slope*z+intercept)
            best="historical_raw" if (slope,intercept)==(1.,0.) else "historical_platt"
            grid[best]={"slope":slope,"intercept":intercept,"threshold":threshold,
                        "fixed_0_5":metrics(y_val,stability),"frozen":metrics(y_val,stability,threshold),
                        "fit_reference":path,"cv":None}
        final_prob={}
        for kind,record in grid.items():
            probability=pp if kind in ("raw","historical_raw") else expit(record["slope"]*zz+record["intercept"])
            record["test_fixed_0_5"]=metrics(y_test,probability)
            record["test_frozen"]=metrics(y_test,probability,record["threshold"])
            final_prob[kind]=probability
        entry={"members":list(candidate.members),"combine":candidate.combine,
               "chosen_calibration":best,"calibrations":grid,
               "val_score":score(grid[best]["frozen"]),
               "test_frozen_score":score(grid[best]["test_frozen"]),
               "test_raw_score":score(grid["raw"]["test_fixed_0_5"]),
               "val_raw_score":score(grid["raw"]["fixed_0_5"])}
        records[candidate.name]=entry
        retained[candidate.name]=(pp,final_prob[best],grid[best]["threshold"])
        if candidate.combine!="single":
            for split,ids,labels,logits,raw,choices in (
                    ("val",ids_val,y_val,z,p,{k:(p if k in ("raw","historical_raw") else expit(v["slope"]*z+v["intercept"]))
                                         for k,v in grid.items()}),
                ("test",ids_test,y_test,zz,pp,final_prob),
            ):
                write_csv(OUTPUT/f"{candidate.name}_{split}.csv",[
                    {"case_id":case,"label":int(labels[i]),"logit":float(logits[i]),
                     "probability":float(raw[i]),"selected_probability":float(choices[best][i]),
                     "threshold":grid[best]["threshold"],"predicted":int(choices[best][i]>=grid[best]["threshold"])}
                    for i,case in enumerate(ids)])
    for baseline in ("G3-B","G3-A","G3-A-historical-raw","E10-1208-historical",
                     "E10-503", "G2-B-503", "G2-C-503", "G2-C-1208"):
        if baseline not in retained:
            continue
        ref_raw,ref_prob,ref_threshold=retained[baseline]
        for candidate,(raw,p,t) in retained.items():
            if candidate==baseline:
                continue
            comparisons[f"{candidate} vs {baseline}"]={
                "fixed_0_5":pair_stats(y_test,raw,ref_raw,raw>=.5,ref_raw>=.5),
                "val_frozen":pair_stats(y_test,p,ref_prob,p>=t,ref_prob>=ref_threshold)}
    def rank(metric, *, allowed=None):
        valid=[c for c in records if allowed is None or allowed(c)]
        return sorted(valid,key=lambda name:(-round(metric(records[name]),12),name))
    def validation_order(name):
        row=records[name]
        cv=row["calibrations"][row["chosen_calibration"]]["cv"] or {}
        return (-round(row["val_score"],12),-round(row["val_raw_score"],12),
                cv.get("logloss",float("inf")),cv.get("brier",float("inf")),name)
    val_order=sorted(records,key=validation_order)
    rankings={"val_fixed":rank(lambda c:c["val_raw_score"]),
              "val_frozen":val_order,
              "test_auroc":rank(lambda c:c["calibrations"]["raw"]["test_fixed_0_5"]["auroc"]),
              "test_balance":rank(lambda c:max(c["test_frozen_score"],c["test_raw_score"])),
              "test_brier":rank(lambda c:c["calibrations"][c["chosen_calibration"]]["test_frozen"]["brier"]*-1),
              "val_shared":[name for name in val_order
                      if all(provenance[m]["domain"] in ("V5","NCCT") for m in records[name]["members"])]}
    status="COMPLETE" if required.issubset(records) else "PARTIAL"
    atomic_json(OUTPUT/"summary.json",{"status":status,"seconds":time.monotonic()-tick,
        "val_only_rule":"five stratified folds, prefer raw, fixed .005 CV LogLoss gain with no Brier worsening; final threshold by Val40 score. Composite ties ordered by raw score, OOF LogLoss, OOF Brier, identifier.",
        "interpretation":"old Test200 development only", "nominal_cross_domain":finalist,
        "rankings":rankings,"candidates":records,"provenance":provenance})
    atomic_json(OUTPUT/"paired_statistics.json",comparisons)
    print("Classifiers",status,rankings,flush=True)


if __name__=="__main__":
    main()
