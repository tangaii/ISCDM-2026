"""Prepare precisely paired classifier views for the single winning new generator."""
import argparse
import importlib.util
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from diagnosis import calculate, load_model, load_samples, predict
from evaluate_generation_e11 import (GENERATION_RESULT, add_old_test, check_g3a_pair, frozen_input,
                                     get_g3a, load_refiners, load_test_patch, mixed, patch_inputs)
from generation_v5 import PROTOCOL, V5Pipeline, array_bytes_hash, e10_prior, inputs_for, verify_native
from local_cache import cached_native_patch, canonical
from runtime import (E09, G0, ROOT, VERSION, WEIGHTS, atomic_json, audit_path,
                     E10, audited, cases, checked_weights, drop, identity, json_digest, ncct_path,
                     read_json, sha256, stop_signal, torch_runtime, write_csv)
from aorta_v5 import correct, patch_change
from classification_metrics import metrics
from views import physical_view, save_view


def endpoint(image):
    c=canonical(image)
    return physical_view(c.dataobj,c.header.get_zooms()[:3])


def same_view(first,second):
    return first[1]==second[1] and np.array_equal(first[0],second[0])


def e09_prepare_classifier():
    path=E09/"code/prepare_classifier.py"
    spec=importlib.util.spec_from_file_location("e09_prepare_classifier",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_g3a_train(case,source,device,pipeline,environment,expected,inherited_low):
    _,image_from_canonical,_,_,_,restore,_=environment
    original=nib.load(str(source),mmap=True)
    canonical_source=canonical(original)
    low_ncct,low_coarse,(paired,coarse)=inherited_low(
        canonical_source,canonical_source.header.get_zooms()[:3],"train",case,pipeline.generator_sha)
    pair_record=read_json(paired.with_suffix(".json"))
    coarse_record=read_json(coarse.with_suffix(".json"))
    pair_hash=sha256(paired)
    coarse_hash=sha256(coarse)
    source_hash=expected["source"]["sha256"]
    if ([str(paired),str(coarse)]!=expected["generation"]["refiner_inputs"]
            or pair_record["signature"]["source_sha256"]!=source_hash
            or coarse_record["source_sha256"]!=source_hash
            or pair_record["cache_sha256"]!=pair_hash
            or coarse_record["output_sha256"]!=coarse_hash
            or coarse_record["mADUNet_cache_sha256"]!=pair_hash):
        raise ValueError(f"E07 Train158 G3-A input identity mismatch for {case}")
    refined=pipeline.refine(WEIGHTS["g3a_refiner"],low_ncct,low_coarse)
    native=restore(refined,low_coarse,None,canonical_source.shape,device,mode="full")
    image=image_from_canonical(original,native)
    del low_ncct,low_coarse
    drop(paired)
    drop(coarse)
    return image,[identity(paired,pair_hash),identity(coarse,coarse_hash)]


class MatchingGenerator:
    def __init__(self, selected, device):
        self.selected=selected
        self.device=device
        self.domain=selected["domain"]
        self.v5=V5Pipeline(device,prior_dir=G0/"verified_priors")
        self.lineage={"domain":self.domain,"protocol":VERSION,"v5":self.v5.weights,"generation_protocol":PROTOCOL}
        self.refiner=None
        self.g3a=None
        if self.domain=="V5-refined":
            path=Path(selected["refiner_weight"])
            self.lineage.update(refiner=identity(path,sha256(path)),gain=selected["refined_gain"])
            self.refiner=load_refiners({"selected":{"weight":path,"sha256":self.lineage["refiner"]["sha256"]}},
                                       device)["selected"]
        elif self.domain=="V5-G3A-fusion":
            self.lineage.update(g3a=checked_weights(("g1","g3a_refiner")),v5_share=selected["v5_share"])
            self.env=add_old_test()
            self.g3a=self.env[2](device,generator_path=WEIGHTS["g1"])
            self.inherited_low=e09_prepare_classifier().inherited_low
        else:
            raise ValueError("no new generator was selected for classification matching")
        atomic_json(G0/f"{self.domain}_lineage.json",self.lineage)

    def archived_v5(self,split,case,source_id,source_img):
        path=E10/"runs/G1_generation/output_dev"/f"{case}_enhance.nii.gz"
        sidecar=Path(str(path)+".json")
        if not path.is_file() or not sidecar.is_file():
            return None,None
        record=read_json(sidecar)
        expected_weights={key:self.v5.weights[key]["sha256"] for key in ("v2","v4","v5_refiner")}
        expected_source={key:source_id[key] for key in ("path","size","mtime_ns")}
        expected_protocol={"recipe":PROTOCOL["recipe"],"precision":PROTOCOL["precision"],
                           "channels_last_3d":PROTOCOL["channels_last_3d"],
                           "compact_batch_size":PROTOCOL["compact_batch_size"],
                           "native_reconstruction_batch_size":PROTOCOL["native_reconstruction_batch_size"]}
        if (record.get("status")!="COMPLETE" or record.get("source")!=expected_source
                or record.get("weights_sha256")!=expected_weights
                or {key:record.get(key) for key in expected_protocol}!=expected_protocol
                or record.get("output_sha256")!=sha256(path)):
            raise ValueError(f"archived V5 source, weights, protocol or output identity mismatch for {case}")
        image=nib.load(str(path),mmap=True)
        verify_native(source_img,image)
        if (record.get("shape_xyz")!=list(image.shape) or record.get("dtype")!=str(image.get_data_dtype())
                or record.get("qform_code")!=image.get_qform(coded=True)[1]
                or record.get("sform_code")!=image.get_sform(coded=True)[1]
                or not np.allclose(record.get("affine"),image.affine,atol=1e-5,rtol=0)
                or not np.allclose(record.get("affine"),source_img.affine,atol=1e-5,rtol=0)):
            raise ValueError(f"archived V5 native geometry or dtype mismatch for {case}")
        observed,bounds=endpoint(image)
        expected=audited(split,"V5")[case]
        if (list(map(list,bounds))!=expected["bounds"]
                or not np.array_equal(observed,np.load(expected["cache"]["path"],mmap_mode="r"))):
            raise ValueError(f"archived V5 physical classifier view mismatch for {case}")
        return image,{"path":str(path),"output_sha256":record["output_sha256"],
                      "sidecar_sha256":sha256(sidecar),"physical_view_bitwise_equal":True,
                      "source":expected_source,"weights_sha256":expected_weights,
                      "protocol":expected_protocol}

    def frozen_or_base(self, split,case,source,source_id,historical,source_img):
        archived=historical.get("native")
        shared=None
        if self.domain=="V5-refined":
            if split=="test" and archived:
                shared=load_test_patch(case,source_id,archived)
            else:
                shared,base=patch_inputs(self.v5,source,source_id,split,case)
        if archived:
            return frozen_input(archived,source_img),shared
        if self.domain=="V5-G3A-fusion":
            image,archive=self.archived_v5(split,case,source_id,source_img)
            if image is not None:
                return image,{"v5_archived_native":archive}
        # A proven regenerated V5 can be replayed using the same source and prior binding.
        if self.domain!="V5-refined" or base is None:
            base,local,_=self.v5.components(source,source_id,e10_prior(split,source))
        else:
            local=None if bool(shared["empty"]) else shared
        result=self.v5.synthesis(base,local)
        if array_bytes_hash(np.asanyarray(result.dataobj),order="F")!=historical["native_hu_sha256"]:
            actual_hash=array_bytes_hash(np.asanyarray(result.dataobj),order="F")
            expected=audited(split,"V5")[case]
            observed_view,bounds=endpoint(result)
            expected_view=np.load(expected["cache"]["path"],mmap_mode="r")
            view_difference={"same_bounds":list(map(list,bounds))==expected["bounds"],
                             "shape":list(observed_view.shape),"expected_shape":list(expected_view.shape),
                             "bitwise_equal":np.array_equal(observed_view,expected_view),
                             "max_abs_hu":float(np.max(np.abs(observed_view-expected_view)))
                             if observed_view.shape==expected_view.shape else None,
                             "mean_abs_hu":float(np.mean(np.abs(observed_view-expected_view),dtype=np.float64))
                             if observed_view.shape==expected_view.shape else None}
            raise ValueError(f"frozen V5 replay differs for {case}; actual={actual_hash}; "
                             f"expected={historical['native_hu_sha256']}; input_view={view_difference}")
        return result,shared

    def synthesis(self, split,case,source,source_id,historical,source_img,g3a_expected,verify_full=False):
        frozen,local=self.frozen_or_base(split,case,source,source_id,historical,source_img)
        details=local if isinstance(local,dict) and "v5_archived_native" in local else {}
        if self.domain=="V5-refined":
            patch=cached_native_patch(local,frozen)
            if patch is not None:
                box,affine,old=patch
                actual=np.asanyarray(frozen.dataobj)[box]
                features=inputs_for(local)
                delta=correct(self.v5.refiner,features,device=self.device)
                if not np.array_equal(actual,patch_change(old,affine,delta,local["affine"],1.)):
                    raise ValueError(f"frozen V5 native patch cannot be reconstructed for {case}")
                delta=correct(self.refiner,features,device=self.device)
                actual[:]=patch_change(old,affine,delta,local["affine"],self.selected["refined_gain"])
            if verify_full:
                base,raw,_=self.v5.components(source,source_id,e10_prior(split,source))
                rebuilt=self.v5.synthesis(base,raw,self.selected["refined_gain"],self.refiner)
                if (not np.array_equal(np.asanyarray(frozen.dataobj),np.asanyarray(rebuilt.dataobj))
                        or not same_view(endpoint(frozen),endpoint(rebuilt))):
                    raise ValueError(f"whole native independent reconstruction differs for {case}")
                details["exact_whole_native_and_classifier_view"]=True
            return frozen,details
        if split=="train":
            g3a,refs=get_g3a_train(case,source,self.device,self.g3a,self.env,g3a_expected,self.inherited_low)
        else:
            g3a,refs=get_g3a(split,case,source,self.device,self.g3a,self.env)
        verify_native(source_img,g3a,"g3a")
        check_g3a_pair(g3a,g3a_expected)
        if verify_full:
            a=np.asanyarray(frozen.dataobj)
            b=np.asarray(g3a.dataobj,dtype=np.float32)
            ratio=np.float32(self.selected["v5_share"])
            direct=np.clip(np.rint(ratio*a+(np.float32(1.)-ratio)*b),-32768,32767).astype(np.int16)
            details["exact_whole_native_and_classifier_view"]=True
        result=mixed(frozen,g3a,self.selected["v5_share"])
        if verify_full and not np.array_equal(np.asanyarray(result.dataobj),direct):
            raise ValueError(f"streamed integer-HU fusion differs from the whole native calculation {case}")
        return result,{**details,"g3a_inputs":refs,"g3a_corrected_view_verified":True}


def build(args,device,selected):
    stop=stop_signal()
    gen=MatchingGenerator(selected,device)
    start=time.monotonic()
    for split in args.splits:
        target=G0/"matched"/split/gen.domain
        ncct=audited(split,"NCCT")
        originals=audited(split,"V5")
        peers=audited(split,"G3-A") if gen.g3a else {}
        expected=cases(split)
        valid={}
        for i,row in enumerate(expected):
            if stop:
                break
            case=row["id"]
            path=target/f"{case}.npy"
            manifest=path.with_suffix(".json")
            source=ncct_path(split,case)
            stamp=ncct[case]["source"]
            if manifest.is_file():
                record=read_json(manifest)
                if (record["source"]==stamp and record["lineage"]==gen.lineage and path.exists()
                        and sha256(path)==record["cache"]["sha256"]):
                    valid[case]=record
                    continue
            case_start=time.monotonic()
            if identity(source,sha256(source))!=stamp:
                raise ValueError(f"audited NCCT changed for matched view {case}")
            source_img=nib.load(source,mmap=True)
            historical=originals[case]["generation"]
            generated,details=gen.synthesis(split,case,source,stamp,historical,source_img,peers.get(case),i<2)
            verify_native(source_img,generated)
            view,bounds=endpoint(generated)
            if list(map(list,bounds))!=ncct[case]["bounds"] or not np.isfinite(view).all():
                raise ValueError(f"matched physical view differs from E09 correction for {case}")
            save_view(path,view)
            record={"case_id":case,"cache":identity(path,sha256(path)),"source":stamp,
                    "lineage":gen.lineage,"bounds":ncct[case]["bounds"],"label":int(row["label"]),
                    "spacing_z":ncct[case]["spacing_z"],"generation":{"source":stamp,"weights":gen.lineage,
                      "native_hu_sha256":array_bytes_hash(np.asanyarray(generated.dataobj),order="F"),
                      "shape":list(generated.shape),"affine":generated.affine.tolist(),
                      "historical_v5":historical,**details},"seconds":time.monotonic()-case_start}
            atomic_json(manifest,record)
            valid[case]=record
            print(split,case,len(valid),len(expected),f"{record['seconds']:.1f}s",flush=True)
            drop(source)
            del generated,view
        done=len(valid)==len(expected)
        atomic_json(audit_path(split,gen.domain),{"status":"COMPLETE" if done else "PARTIAL",
                    "n":len(valid),"expected":len(expected),"split":split,"domain":gen.domain,"cases":valid,
                    "lineage_sha256":json_digest(gen.lineage),"seconds":time.monotonic()-start})
        if not done:
            return


def transfer(device,selected):
    tick=time.monotonic()
    domain=selected["domain"]
    summaries=ROOT/"results/diagnosis/summary.json"
    old=read_json(summaries)
    valid=[key for key in old["rankings"]["val_frozen"] if key in old["provenance"]
           and len(old["candidates"][key]["members"])==1
           and old["provenance"][key]["domain"]=="V5"]
    reference=valid[0]
    provenance=old["provenance"][reference]
    path=Path(provenance["checkpoint"])
    if sha256(path)!=provenance["sha256"]:
        raise ValueError("transfer classifier checkpoint changed since evaluation")
    model,signature=load_model(path,device)
    prior=old["candidates"][reference]
    kind=prior["chosen_calibration"]
    frozen=prior["calibrations"][kind]
    root=ROOT/"results/diagnosis"
    comparisons={}
    for split in ("val","test"):
        output=root/f"new_domain_transfer_{split}.csv"
        rows=predict(model,load_samples(split,(domain,)),(domain,),device)[domain]
        write_csv(output,rows)
        y=np.array([row["label"] for row in rows],dtype=np.int64)
        z=np.array([row["logit"] for row in rows],dtype=np.float64)
        p=expit(frozen["slope"]*z+frozen["intercept"])
        comparisons[split]={"raw":calculate(rows),"original_val_frozen":metrics(y,p,frozen["threshold"]),
                            "V5_reference":frozen["frozen" if split=="val" else "test_frozen"]}
    atomic_json(root/"new_domain_transfer.json",{"status":"COMPLETE","candidate":reference,
                    "checkpoint":provenance,"original_inference_domain":"V5","evaluated_domain":domain,
                    "calibration":{k:frozen[k] for k in ("slope","intercept","threshold")},"results":comparisons,
                    "seconds":time.monotonic()-tick,"deployable_as_matched":False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","transfer"))
    parser.add_argument("--splits",nargs="+",choices=("train","val","test"),default=["train","val"])
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    torch_runtime()
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    selected=read_json(GENERATION_RESULT)["best_generator"]
    if args.action=="build":
        build(args,device,selected)
    else:
        transfer(device,selected)


if __name__=="__main__":
    main()
