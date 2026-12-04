"""Check fresh NCCT inference and historical classifier outputs against audited patient records."""
import argparse
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from scipy.special import expit, logit
import torch

from diagnosis import load_samples, predict
from final_inference import load_classifiers, verify_config, view
from generation_v5 import array_bytes_hash
from runtime import (E09,E10,G0,ROOT,atomic_json,audited,cases,drop,read_csv,read_json,sha256,torch_runtime)
from select_diagnosis import combine_logits, members, prediction_source


def historical_reference():
    seeds=(503,1208,2026)
    return {**{f"E10-{s}": E10/f"results/G2_V5_seed{s}" for s in seeds},
            "E09-503":E09/"runs/G3_diagnosis_ensemble/seed503"}


def cached(args,config,weights):
    device=torch.device(args.device)
    torch_runtime()
    torch.cuda.set_device(device)
    models=load_classifiers(config,weights,device)
    reports={}
    sources=members()
    rng_time=time.monotonic()
    for split in ("val","test"):
        samples=load_samples(split,("V5",))
        actual=[]
        records={}
        for model,member in zip(models,config["classifier"]["members"]):
            name=member["name"]
            expected,_=prediction_source(name,sources,split)
            patient=predict(model,samples,("V5",),device)["V5"]
            observed=np.asarray([r["logit"] for r in patient],dtype=np.float64)
            gap=np.abs(expected-observed)
            records[name]={"patients":len(patient),"exact_logits":int((gap==0).sum()),
                           "max_abs_logit":float(gap.max())}
            actual.append(observed)
        file=E10/"results/G2_V5_ensemble"/f"{split}_predictions.csv"
        expected={str(r["case_id"]):float(r["probability"]) for r in read_csv(file)}
        _,raw=combine_logits(actual,"probability_mean")
        gap=np.abs(raw-np.asarray([expected[r["id"]] for r in cases(split)]))
        reports[split]={"members":records,"n":len(gap),"ensemble_max_abs_probability":float(gap.max()),
                        "ensemble_exact_to_1e_12":int((gap<=1e-12).sum()),"historical_prediction_sha256":sha256(file)}
    good=all(r["ensemble_max_abs_probability"]<=1e-6 and
             all(v["max_abs_logit"]<=1e-6 for v in r["members"].values()) for r in reports.values())
    atomic_json(args.report,{"status":"COMPLETE" if good else "BLOCKED","seconds":time.monotonic()-rng_time,
                             "config_sha256":sha256(args.config),"cohorts":reports})
    if not good:
        raise ValueError("V5 three-seed historical classification mismatch")


def probes(args,config):
    directory=args.output.resolve()
    output=read_json(directory/"inference_record.json")
    if output["status"]!="COMPLETE" or sha256(args.config)!=output["config_sha256"]:
        raise ValueError("different inference configuration or incomplete probe")
    summary=ROOT/"results/diagnosis/summary.json"
    history=historical_reference()
    provenance=read_json(summary)["provenance"]
    cases_by_split={row["id"]:split for split in ("val","test") for row in cases(split)}
    all_cases={}
    for case in output["case_ids"] if "case_ids" in output else output["cases"]:
        split=cases_by_split[case]
        row=read_json(directory/"case"/f"{case}.json")
        c=row["classification"]
        bounds=audited(split,"NCCT")[case]["bounds"]
        plain=audited(split,"NCCT")[case]
        plain_hash=array_bytes_hash(np.load(plain["cache"]["path"],mmap_mode="r"))
        if bounds!=c["bounds"] or plain_hash!=c["ncct_view_hu_sha256"]:
            raise ValueError(f"fresh NCCT classification view mismatch {case}")
        domains={}
        for domain,item in row["generation"].items():
            expected=audited(split,domain)[case]
            reference_view=expected["cache"]["path"]
            observed=c["class_views"].get(domain)
            view_exact=(array_bytes_hash(np.load(reference_view,mmap_mode="r"))==observed
                        if observed is not None else None)
            fresh_path=Path(row["outputs"][domain])
            native_in=expected["generation"]
            if "native" in native_in:
                original=Path(native_in["native"]["path"])
                original_hash=array_bytes_hash(np.asanyarray(nib.load(original,mmap=True).dataobj),order="F")
                drop(original)
            else:
                original_hash=native_in.get("native_hu_sha256")
            native_exact=(original_hash==item["native_hu_sha256"]) if original_hash else None
            legacy_view_difference=None
            if view_exact is False and domain=="G3-A" and split=="val" and config["candidate"]=="E09-503":
                # Val40 used inherited E07 low resolution arrays. Independently generated
                # G3-A uses its full native NCCT-only path for future patients.
                fresh,_,_=view(nib.load(fresh_path,mmap=True))
                delta=np.abs(fresh-np.load(reference_view,mmap_mode="r"))
                legacy_view_difference={"mae_hu":float(delta.mean()),"max_abs_hu":float(delta.max()),
                                        "history":"E07 inherited low resolution Val40 inputs"}
            if ((view_exact is False and legacy_view_difference is None)
                    or (native_exact is not None and not native_exact)):
                raise ValueError(f"fresh {domain} mismatch against audited cohort cache {case}, native={native_exact}, view={view_exact}")
            domains[domain]={"view_bitwise_equal":view_exact,"native_hu_bitwise_equal":native_exact,
                             "legacy_view_difference":legacy_view_difference,
                             "output_sha256":item["output_sha256"],"native_hu_sha256":item["native_hu_sha256"],
                             "native_shape":item["shape"],"native_affine":item["affine"],
                             "qform_code":item["qform_code"],"sform_code":item["sform_code"],"dtype":item["dtype"],
                             "hu_min":item["hu_min"],"hu_max":item["hu_max"],"image_seconds":item["seconds"]}
            drop(fresh_path)
        discrepancies={}
        for member in config["classifier"]["members"]:
            name,domain=member["name"],member["domain"]
            f=(history[name]/f"{split}_predictions.csv" if name in history else
               Path(provenance[name]["checkpoint"]).parent/f"{split}_{domain}.csv")
            old=next(float(r["logit"]) for r in read_csv(f) if str(r["case_id"])==case)
            gap=abs(c["member_logits"][name]-old)
            if gap>1e-6:
                raise ValueError(f"fresh diagnosis {name} differs from evaluated logit for {case} by {gap}")
            discrepancies[name]={"logit":c["member_logits"][name],"evaluated_logit":old,"abs_error":gap}
        z=np.asarray([r["logit"] for r in discrepancies.values()],dtype=np.float64)
        scheme=config["classifier"]["combine"]
        if scheme=="probability_mean":
            expected_raw=expit(z).mean()
            eps=np.finfo(np.float64).eps
            expected_logit=logit(np.clip(expected_raw,eps,1-eps))
        else:
            expected_logit=z.mean()
            expected_raw=expit(expected_logit)
        frozen=config["classifier"]["calibration"]
        expected=expected_raw if frozen["kind"]=="raw" else expit(frozen["slope"]*expected_logit+frozen["intercept"])
        if (abs(expected_logit-c["raw_logit"])>1e-12 or abs(expected_raw-c["raw_probability"])>1e-12
                or abs(expected-c["probability"])>1e-12 or frozen["threshold"]!=c["threshold"]
                or c["prediction"]!=int(expected>=frozen["threshold"])):
            raise ValueError(f"fresh fusion, calibration or threshold mismatch {case}")
        probability=np.float64(c["probability"])
        all_cases[case]={"split":split,"spacing_z":plain["spacing_z"],"source_sha256":row["source"]["sha256"],
                         "ncct_view_equal":True,"domains":domains,"members":discrepancies,
                         "raw_logit":c["raw_logit"],"raw_probability":c["raw_probability"],
                         "final_probability":float(probability),"threshold":c["threshold"],
                         "prediction":c["prediction"],"seconds":row["seconds"]}
    exact=all(item["legacy_view_difference"] is None for row in all_cases.values() for item in row["domains"].values())
    atomic_json(args.report,{"status":"COMPLETE" if exact else "COMPLETE_WITH_LIMITATIONS",
                "inference_record":str(directory/"inference_record.json"),
                "config":str(args.config.resolve()),"config_sha256":sha256(args.config),
                "calibration":config["classifier"]["calibration"],"cases":all_cases,
                "n":len(all_cases),"shards":output["shards"]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    cfg,weights=verify_config(args.config)
    if args.output:
        probes(args,cfg)
    else:
        cached(args,cfg,weights)


if __name__=="__main__":
    main()
