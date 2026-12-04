"""Freeze deduplicated inferred systems and bind every referenced model and helper."""
import argparse
from pathlib import Path
import sys

import torch

from runtime import (CLASS_CODE, E07, E08, E09, E10, LINEAGES, PRIOR_WEIGHTS, ROOT, V5_CODE, VERSION,
                     atomic_json, checked_weights, json_digest, read_json, sha256, drop)
from select_diagnosis import OUTPUT
from generation_v5 import PROTOCOL

FINAL=ROOT/"final_selection"
CODE=ROOT/"code"


def relevant_code(domains):
    files=sorted(CODE/name for name in ("runtime.py","ops.py","final_inference.py","generation_v5.py",
                "diagnosis.py","select_diagnosis.py","g3a_native.py"))
    files+= [CLASS_CODE/name for name in ("common.py","delta_fusion.py","views.py")]
    files+=sorted((E07/"vendor/flexict/flexi_ct").rglob("*.py"))
    if "G3-A" in domains or "V5-G3A-fusion" in domains:
        files+= [E09/"code"/name for name in ("generation.py",)] + [
            E07/"code"/name for name in ("ctagan_core.py","g4_refinement.py","cache_ctagan_coarse_2mm.py")]
    if {"V5","V5-refined","V5-G3A-fusion"}&set(domains):
        files += [V5_CODE/name for name in ("infer_v5_ncct_only.py","aorta_v5.py","aorta_v5_prior.py","cta_data.py",
                  "cta_models.py","robust_cta.py","structure_cta.py","train_cta.py","validate_cta.py","isal.py")]
        seg=E07/"envs/totalsegmentator_pkgs"
        files += [seg/name for name in ("totalsegmentator/python_api.py","totalsegmentator/nnunet.py",
                    "nnunetv2/inference/predict_from_raw_data.py")]
    return {str(p):sha256(p) for p in files}


def selection(summary,candidate,override=None,raw_fixed=False):
    selected=summary["candidates"][candidate]
    kind=selected["chosen_calibration"]
    if override is None:
        if raw_fixed:
            return {"kind":"raw","slope":1.,"intercept":0.,"threshold":.5,
                    "fit_split":None,"threshold_selection_split":"fixed"}
        rec=selected["calibrations"][kind]
    else:
        rec=override
        kind=override.get("kind","platt")
    return {"kind":kind.removeprefix("historical_"),
            **{k:float(rec[k]) for k in ("slope","intercept","threshold")},
            "fit_split":None if kind.removeprefix("historical_")=="raw" else "Val40",
            "threshold_selection_split":"fixed" if kind=="historical_raw" else "Val40",
            **({"fit_reference":rec["fit_reference"]} if "fit_reference" in rec else {})}


def config(summary,candidate,generated,override=None,raw_fixed=False):
    info=summary["candidates"][candidate]
    priors=set(PRIOR_WEIGHTS)
    weights={}
    membership=[]
    domains={generated["domain"]}
    for index,name in enumerate(info["members"]):
        item=summary["provenance"][name]
        role=f"classifier_{index}"
        weights[role]={"path":item["checkpoint"],"sha256":item["sha256"]}
        path=Path(weights[role]["path"])
        if sha256(path)!=item["sha256"]:
            raise ValueError(f"checkpoint changed since patient evaluation {name}")
        state=torch.load(path,map_location="cpu",weights_only=True)
        sig=state["signature"]
        del state
        drop(path)
        domains.add(item["domain"])
        membership.append({"name":name,"role":role,"domain":item["domain"],
             "checkpoint_signature_sha256":json_digest(sig),"train_lineages":sig.get("train_lineages",sig.get("lineage")),
             "training_cohort":sig.get("training_cohort","Train158"),
             "allowed_inference_domains":sig.get("allowed_inference_domains",[item["domain"]]),
             "initial_flexict_sha256":sig["pretrained_sha256"],"seed":sig["seed"]})
    needed={"flexict"}
    if domains&{"V5","V5-refined","V5-G3A-fusion"}:
        needed|={"v2","v4","v5_refiner",*priors}
    if domains&{"G3-A","V5-G3A-fusion"}:
        needed|={"g1","g3a_refiner"}
    weights.update(checked_weights(sorted(needed)))
    if "V5-refined" in domains:
        model=Path(generated["refiner_weight"]).resolve(strict=True)
        weights["e11_refiner"]={"path":str(model),"sha256":sha256(model)}
    generation_contract={"dtype":"float32" if generated["domain"]=="G3-A" else "int16",
          "geometry":"original NCCT shape, affine, qform and sform", "units":"HU",
          "v5":PROTOCOL if domains & {"V5","V5-refined","V5-G3A-fusion"} else None,
          "g3a":"E09 native full restoration" if domains & {"G3-A","V5-G3A-fusion"} else None}
    hashes=relevant_code(domains)
    return {"schema":1,"candidate":candidate,"generator":generated,"generation_contract":generation_contract,
            "weights":weights,
            "classifier":{"preprocess":VERSION,"members":membership,"combine":info["combine"],
                          "calibration":selection(summary,candidate,override,raw_fixed)},
            "code_sha256":hashes,
            "historical_reference_commits":{"project":"9331818f054643d299b4bea02f66f8365c44b9ef",
                                            "upstream_v5":"f67509964336207797cf3bbd5a1b903d8751e50e"},
            "historical_v5_upstream_cohort":"Train160",
            "official_flexict_pretrained":weights["flexict"],
            "prior":{"version":"totalsegmentator-2.11.0-aorta-fast-on-E07-2mm-NCCT-v1",
                     "models":["Dataset297 fast 3mm","Dataset298 rough crop 6mm"]} if priors.issubset(weights) else None,
            "entrypoint":str(CODE/"final_inference.py"),
            "code_version_sha256":json_digest(hashes),
            "selection_fitting_split":"Val40"}


def write_config(destination,value):
    if destination.exists() and read_json(destination)==value:
        return
    atomic_json(destination,value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical",action="store_true")
    args=parser.parse_args()
    summary=read_json(OUTPUT/"summary.json")
    historical=read_json(E10/"final_selection/system_B_shared.json")
    legacy_2026=config(summary,"E10-2026",{"domain":"V5"},override=historical["classifier"]["calibration"])
    fallback=read_json(E10/"final_selection/system_C_historical.json")
    preserve=config(summary,"E09-503",{"domain":"G3-A"},override=fallback["classifier"]["calibration"])
    if args.historical:
        write_config(FINAL/"e10_seed2026_probe.json",legacy_2026)
        write_config(FINAL/"system_C_v5_three_seed.json",config(summary,"G3-A-historical-raw",{"domain":"V5"}))
        write_config(FINAL/"historical_e09.json",preserve)
        return
    from evaluate_generation_e11 import GENERATION_RESULT
    generation=read_json(GENERATION_RESULT)
    best_independent=generation["best_generator"]
    chosen_domain=best_independent["domain"]
    valid=summary["rankings"]
    by_name=summary["candidates"]
    provenance=summary["provenance"]
    domains={"V5":{"domain":"V5"},"G3-A":{"domain":"G3-A"},chosen_domain:best_independent}
    def generation_domain(candidate):
        generated={provenance[m]["domain"] for m in by_name[candidate]["members"]}-{ "NCCT" }
        return next(iter(generated)) if len(generated)==1 and generated.issubset(domains) else None
    matching=[name for name in valid["val_frozen"] if len(by_name[name]["members"])==1
              and generation_domain(name)==chosen_domain]
    if not matching:
        matching=[name for name in valid["val_frozen"] if len(by_name[name]["members"])==1
                  and generation_domain(name)=="V5"]
    shared=[name for name in valid["val_frozen"] if len(by_name[name]["members"])>1
            and generation_domain(name) is not None]
    systems={"A":matching[0],"B":shared[0],"C":"G3-A-historical-raw"}
    baseline=by_name[systems["C"]]["calibrations"]["historical_raw"]["test_frozen"]
    promotion={}
    for key in ("A","B"):
        evaluated=by_name[systems[key]]
        measure=evaluated["calibrations"][evaluated["chosen_calibration"]]["test_frozen"]
        promotion[key]={"auroc_delta":measure["auroc"]-baseline["auroc"],
                        "score_delta":evaluated["test_frozen_score"]-by_name[systems["C"]]["test_frozen_score"]}
    survivors=[key for key,row in promotion.items() if row["auroc_delta"]>=-.001 and row["score_delta"]>=0]
    recommended=min(survivors,key=lambda key:valid["val_frozen"].index(systems[key])) if survivors else "C"
    written={}
    seen={}
    values={key:config(summary,candidate,domains[generation_domain(candidate)]) for key,candidate in systems.items()}
    values["historical"]=preserve
    destinations={"A":"system_A.json","B":"system_B.json","C":"system_C_v5_three_seed.json",
                  "historical":"historical_e09.json"}
    for key,value in values.items():
        calib=value["classifier"]["calibration"]
        content=json_digest({"generator":value["generator"],"weights":value["weights"],
                    "members":value["classifier"]["members"],"combine":value["classifier"]["combine"],
                    "calibration":[calib[k] for k in ("kind","slope","intercept","threshold")]})
        if content not in seen:
            dest=FINAL/destinations[key]
            write_config(dest,value)
            seen[content]=dest
        written[key]=str(seen[content])
    atomic_json(FINAL/"selection.json",{"systems":written,"recommended":recommended,
        "recommended_config":written[recommended],"class_candidate":systems[recommended],
        "engineering_promotion_gate":{"reference":"frozen V5 three raw probabilities and fixed 0.5",
              "criteria":"old Test200 finite comparison: score nonnegative delta and AUROC delta >= -.001",
              "results":promotion},
        "best_independent_generator":best_independent,"best_matching_single":matching[0],
        "matching_single_generator":generation_domain(matching[0]),
        "best_shared_ensemble":shared[0],
        "val40_pre_freeze":valid["val_frozen"][0],"test200_top_auroc":valid["test_auroc"][0],
        "test200_top_balance":valid["test_balance"][0],"test200_best_brier":valid["test_brier"][0],
        "system_D":"NOT_STARTED, independent generation and diagnosis streams not explicitly authorized",
        "official_rule_source":"https://www.imagecomputing.org/isicdm2026/#/Challenge/Four"})
    print("Frozen",written,recommended,flush=True)


if __name__=="__main__":
    main()
