"""Independent V5 + E16 G2 inference entry point.

The entry point accepts a flat directory of NCCT NIfTI files. It performs one
V5 synthesis per case and one forward pass through each of the five frozen
classification members. Case records are written atomically for resumption.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
for relative in ("environment/totalsegmentator_pkgs", "code/generation", "code/classification/flexi_ct", "code/classification", "code/geometry"):
    path = str(PACKAGE_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from generation_v5 import V5Pipeline, verify_native
import generation_v5 as generation_backend
from generation_v5 import array_bytes_hash
from runtime import PACKAGE_ROOT as GEN_PACKAGE_ROOT, atomic_json, checked_weights, sha256
from cta_data import load_volume
from views import physical_view, prepare_pair, as_slices
from preprocess import prepare as prepare_e15
from rdelta_fusion import RDeltaFusion
from delta_fusion import DeltaFusionClassifier
import geometry

CONFIG_PATH = PACKAGE_ROOT / "configs/final_system.json"
PROTOCOL_PATH = PACKAGE_ROOT / "configs/inference_protocol.json"
INPUT_SUFFIX = "_plain_0000.nii.gz"
THRESHOLD = 0.5
CASE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,96}")


def config_sha256(path=CONFIG_PATH):
    return sha256(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "predicted_label", "probability"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_config(path=CONFIG_PATH):
    path = Path(path).resolve(strict=True)
    cfg = read_json(path)
    if cfg.get("status") != "FROZEN" or cfg.get("system") != "V5+E16 G2":
        raise ValueError("configuration is not the frozen V5+E16 G2 system")
    if read_json(PROTOCOL_PATH).get("status") != "FROZEN":
        raise ValueError("inference protocol is not frozen")
    return cfg, sha256(path)


def inspect_input(path):
    path = Path(path)
    if path.is_symlink() or not path.name.endswith(INPUT_SUFFIX):
        raise ValueError(f"invalid NCCT input filename: {path}")
    path = path.resolve(strict=True)
    case_id = path.name.removesuffix(INPUT_SUFFIX)
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise ValueError(f"invalid case ID in input filename: {path.name}")
    digest = sha256(path)
    generation_backend.drop(path)
    image = nib.load(str(path), mmap=True)
    header = image.header
    shape = tuple(int(x) for x in image.shape)
    if len(shape) != 3 or any(x < 2 for x in shape):
        raise ValueError(f"input is not a 3D CT: {path}")
    slope = getattr(image.dataobj, "slope", 1.0)
    intercept = getattr(image.dataobj, "inter", 0.0)
    slope = 1.0 if slope is None else float(slope)
    intercept = 0.0 if intercept is None else float(intercept)
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope == 0:
        raise ValueError(f"invalid NIfTI scaling: {path}")
    stored_dtype = np.dtype(header.get_data_dtype())
    if stored_dtype.kind in "iu":
        hu_values_finite = True
        hu_finiteness_basis = "integer_voxels_and_finite_nifti_scaling"
    else:
        raw_hu, _ = load_volume(path)
        hu_values_finite = bool(np.isfinite(raw_hu).all())
        del raw_hu
        hu_finiteness_basis = "decoded_voxel_scan"
        if not hu_values_finite:
            raise ValueError(f"nonfinite HU values: {path}")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    return {
        "case_id": case_id,
        "path": str(path),
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "sha256": digest,
        "shape": list(shape),
        "affine": image.affine.tolist(),
        "qform": None if qform is None else qform.tolist(),
        "qform_code": int(qcode),
        "sform": None if sform is None else sform.tolist(),
        "sform_code": int(scode),
        "spacing": [float(x) for x in header.get_zooms()[:3]],
        "header_dtype": str(header.get_data_dtype()),
        "dataobj_dtype": str(getattr(image.dataobj, "dtype", header.get_data_dtype())),
        "slope": slope,
        "intercept": intercept,
        "hu_values_finite": hu_values_finite,
        "hu_finiteness_basis": hu_finiteness_basis,
    }


def discover_inputs(input_dir, case_list=None):
    input_dir = Path(input_dir).resolve(strict=True)
    if case_list:
        wanted = {line.strip() for line in Path(case_list).read_text().splitlines() if line.strip()}
        if not wanted:
            raise ValueError("case list is empty")
        paths = [input_dir / f"{case}{INPUT_SUFFIX}" for case in sorted(wanted)]
        if any(not path.is_file() for path in paths):
            raise ValueError("case list has missing input files")
    else:
        paths = sorted(input_dir.glob(f"*{INPUT_SUFFIX}"))
    if not paths:
        raise ValueError(f"no {INPUT_SUFFIX} files in {input_dir}")
    records = [inspect_input(path) for path in paths]
    if len({row["case_id"] for row in records}) != len(records):
        raise ValueError("duplicate case IDs")
    return sorted(records, key=lambda row: row["case_id"])


def load_classifier_models(device, config, package_root=PACKAGE_ROOT):
    models = {"system_c": [], "residual_aorta": []}
    manifest = {item["role"]: item for item in config["weights"]}
    for case_name in ("C-503", "C-1208", "C-2026"):
        path = package_root / "weights/classification" / f"{case_name}.pt"
        declared = manifest[case_name]
        if declared["path"] != str(path.relative_to(package_root)) or sha256(path) != declared["sha256"]:
            raise ValueError(f"{case_name} weight identity differs from frozen manifest")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = DeltaFusionClassifier(pretrained=False)
        model.load_state_dict(payload["model"], strict=True)
        model.to(device).eval()
        del payload
        generation_backend.drop(path)
        models["system_c"].append((case_name, model, sha256(path)))
    for case_name in ("R-503", "R-1208"):
        path = package_root / "weights/classification" / f"{case_name}.pt"
        declared = manifest[case_name]
        if declared["path"] != str(path.relative_to(package_root)) or sha256(path) != declared["sha256"]:
            raise ValueError(f"{case_name} weight identity differs from frozen manifest")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("config", {}).get("features") != ["aorta"]:
            raise ValueError(f"{case_name} is not the frozen RDeltaFusion aorta model")
        model = RDeltaFusion(["aorta"], pretrained=False)
        model.load_state_dict(payload["model"], strict=True)
        model.to(device).eval()
        del payload
        generation_backend.drop(path)
        models["residual_aorta"].append((case_name, model, sha256(path)))
    return models


def classifier_inputs(source, generated, prior_record, output_root, device):
    original = nib.load(str(source), mmap=True)
    synthetic = nib.load(str(generated), mmap=True)
    verify_native(original, synthetic)
    volumes = []
    bounds = None
    for image in (original, synthetic):
        ras = nib.as_closest_canonical(image)
        view, area = physical_view(ras.dataobj, ras.header.get_zooms()[:3])
        area = [list(pair) for pair in area]
        if bounds is not None and area != bounds:
            raise ValueError("NCCT and generated sCTA classifier crops differ")
        bounds = area
        volumes.append(view)
    crop = geometry.slices(bounds)
    raw = np.stack([volume[crop] for volume in volumes]).astype(np.float32, copy=False)
    cache = Path(output_root) / prior_record["cache"]["path"]
    if sha256(cache) != prior_record["cache"]["sha256"]:
        raise ValueError("aortic prior cache checksum differs")
    with np.load(cache, allow_pickle=False) as values:
        mask = values["mask"]
        affine = values["affine"]
    generation_backend.drop(cache)
    if mask.dtype != np.bool_ or mask.ndim != 3 or int(mask.sum()) != int(prior_record["mask_voxels"]):
        raise ValueError("aortic prior mask identity differs")
    if array_bytes_hash(mask) != prior_record["hard_mask_sha256"]:
        raise ValueError("aortic prior mask hash differs")
    canonical = nib.as_closest_canonical(original)
    projected, projected_bounds = geometry.project_prior(mask, affine, canonical.shape, canonical.affine,
                                                         canonical.header.get_zooms()[:3])
    if projected_bounds != bounds:
        raise ValueError("projected aortic prior is outside classifier crop")
    token_weights, occupancy = geometry.region_weights(projected, bounds)
    roi = token_weights[0]
    if not np.isfinite(roi).all() or float(roi.sum()) <= 0:
        raise ValueError("aortic prior has no effective classifier token")
    return volumes[0], volumes[1], bounds, raw, roi, token_weights, occupancy


def classify(source, generated, prior_record, output_root, models, device):
    ncct_view, scta_view, bounds, raw, roi, token_weights, occupancy = classifier_inputs(
        source, generated, prior_record, output_root, device)
    # E10 System C exact paired preprocessing produces [3, 1, D, H, W].
    global_inputs = prepare_pair(ncct_view, scta_view, bounds, device, seed=None,
                                 source_spacing_z=float(nib.load(str(source), mmap=True).header.get_zooms()[2]))
    ncct_global, scta_global, delta_global = global_inputs.unbind(0)
    z_c = {}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for name, model, _ in models["system_c"]:
            value = model(ncct_global[None], scta_global[None], delta_global[None])
            z_c[name] = float(value.float().item())
    # E15 G1 exact preprocessing uses the same raw pair and physical bounds.
    prepare_weights = np.stack((roi, np.zeros_like(roi)))
    local_inputs, _ = prepare_e15(raw, bounds, prepare_weights, device)
    ncct_local, scta_local, delta_local = local_inputs.unbind(0)
    roi_tensor = torch.as_tensor(roi, device=device, dtype=torch.float32)[None]
    z_r = {}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for name, model, _ in models["residual_aorta"]:
            evidence = model.evidence(ncct_local[None], scta_local[None], delta_local[None], roi_tensor)
            full, _, _, _ = model.logits(evidence, dropout=False)
            z_r[name] = float(full.float().item())
    p_c_members = {name: float(expit(np.float64(value))) for name, value in z_c.items()}
    p_r_members = {name: float(expit(np.float64(value))) for name, value in z_r.items()}
    p_c = float(np.mean(np.asarray(list(p_c_members.values()), dtype=np.float64)))
    p_r = float(np.mean(np.asarray(list(p_r_members.values()), dtype=np.float64)))
    p_final = float(np.float64(0.5) * np.float64(p_c) + np.float64(0.5) * np.float64(p_r))
    return {"z_c": z_c, "p_c_members": p_c_members, "p_c": p_c,
            "z_r": z_r, "p_r_members": p_r_members, "p_r": p_r,
            "p_final": p_final, "predicted_label": int(p_final >= THRESHOLD),
            "roi_occupancy": occupancy, "classifier_bounds": bounds}


def process_case(record, pipeline, models, output_root, config_hash, device):
    case_id = record["case_id"]
    case_dir = Path(output_root) / "cases"
    scta_dir = Path(output_root) / "scta"
    prior_dir = Path(output_root) / "priors"
    case_dir.mkdir(parents=True, exist_ok=True)
    scta_dir.mkdir(parents=True, exist_ok=True)
    prior_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = case_dir / f"{case_id}.json"
    generation_receipt_path = case_dir / f"{case_id}.generation.json"
    destination = scta_dir / f"{case_id}_enhance.nii.gz"
    if receipt_path.is_file() and destination.is_file():
        saved = read_json(receipt_path)
        if saved.get("status") == "COMPLETE" and saved.get("input_sha256") == record["sha256"] and saved.get("config_sha256") == config_hash:
            verify_native(nib.load(record["path"], mmap=True), nib.load(str(destination), mmap=True))
            return saved
    source = Path(record["path"])
    source_record = {"filename": source.name, "size": record["size"], "sha256": record["sha256"]}
    started = time.monotonic()
    prior = None
    generated_sha = None
    generation_reused = False
    if generation_receipt_path.is_file() and destination.is_file():
        generation = read_json(generation_receipt_path)
        if (generation.get("status") == "COMPLETE"
                and generation.get("input_sha256") == record["sha256"]
                and generation.get("config_sha256") == config_hash
                and generation.get("scta_sha256") == sha256(destination)):
            verify_native(nib.load(str(source), mmap=True), nib.load(str(destination), mmap=True))
            prior = generation["prior"]
            cache = Path(output_root) / prior["cache"]["path"]
            if not cache.is_file() or sha256(cache) != prior["cache"]["sha256"]:
                raise ValueError("completed generation prior cache is missing or changed")
            generated_sha = generation["scta_sha256"]
            generation_reused = True
    if not generation_reused:
        generation_error = None
        for attempt in range(3):
            try:
                base, local, prior = pipeline.components(source, source_record)
                if local is None or int(prior.get("mask_voxels", 0)) < 32 or not prior.get("cache"):
                    raise RuntimeError("BLOCKED: aortic prior is empty or unavailable")
                temporary = scta_dir / f".{case_id}.{os.getpid()}.tmp.nii.gz"
                pipeline.save(temporary, pipeline.synthesis(base, local))
                verify_native(nib.load(str(source), mmap=True), nib.load(str(temporary), mmap=True))
                generated_sha = sha256(temporary)
                os.replace(temporary, destination)
                atomic_json(generation_receipt_path, {
                    "status":"COMPLETE", "case_id":case_id, "input_sha256":record["sha256"],
                    "config_sha256":config_hash, "scta_sha256":generated_sha,
                    "scta_relative_path":destination.relative_to(output_root).as_posix(), "prior":prior,
                })
                break
            except Exception as error:
                generation_error = error
                if attempt < 2:
                    time.sleep(1.0)
                else:
                    atomic_json(receipt_path, {"status":"BLOCKED", "case_id":case_id,
                                               "input_sha256":record["sha256"], "config_sha256":config_hash,
                                               "generation_status":"BLOCKED", "classification_status":"SKIPPED",
                                               "error":repr(error), "generation_attempts":attempt+1})
                    raise
        if generation_error is not None and generated_sha is None:
            raise generation_error
    last_error = None
    for attempt in range(3):
        try:
            result = classify(source, destination, prior, output_root, models, device)
            record_out = {
                "status":"COMPLETE", "case_id":case_id, "input_sha256":record["sha256"],
                "scta_sha256":generated_sha, "prior_sha256":prior["cache"]["sha256"],
                "config_sha256":config_hash, "generation_status":"COMPLETE",
                "classification_status":"COMPLETE", "fallback_status":"NONE",
                "generation_reused_on_resume":generation_reused,
                "classification_attempts":attempt+1, "elapsed_seconds":time.monotonic()-started,
                "scta_relative_path":destination.relative_to(output_root).as_posix(), "prior":prior, **result,
                "threshold":THRESHOLD,
                "weight_sha256":{name:digest for family in models.values() for name,_,digest in family},
            }
            atomic_json(receipt_path, record_out)
            return record_out
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(1.0)
            else:
                atomic_json(receipt_path, {"status":"BLOCKED", "case_id":case_id,
                                           "input_sha256":record["sha256"], "config_sha256":config_hash,
                                           "generation_status":"COMPLETE", "classification_status":"BLOCKED",
                                           "error":repr(error), "classification_attempts":attempt+1,
                                           "scta_sha256":generated_sha})
                raise
    raise last_error


def write_summary(records, output_root):
    rows=[]
    for record in sorted(records,key=lambda x:x["case_id"]):
        rows.append({"case_id":record["case_id"],"predicted_label":record["predicted_label"],"probability":format(record["p_final"],'.17g')})
    atomic_csv(Path(output_root)/"predictions.csv",rows)
    atomic_json(Path(output_root)/"run_summary.json", {"status":"COMPLETE","cases":len(records),"classification_member_forwards":len(records)*5,"records":[r["case_id"] for r in records]})


def run(args):
    cfg, config_hash = load_config(args.config)
    records = discover_inputs(args.input_dir, args.case_list)
    if args.formal:
        frozen = read_json(PACKAGE_ROOT / "audit/input_manifest.json")
        if frozen.get("status") != "FROZEN_AUTHORIZED_TEST80" or frozen.get("config_sha256") != config_hash or len(frozen.get("records", [])) != 80:
            raise ValueError("formal queue is not bound to the frozen Test80 input manifest")
        approved = {row["case_id"]: row for row in frozen["records"]}
        def portable_identity(row):
            return {key: value for key, value in row.items() if key not in ("path", "mtime_ns")}
        if any(approved.get(row["case_id"]) is None
               or portable_identity(approved[row["case_id"]]) != portable_identity(row)
               for row in records):
            raise ValueError("formal input shard differs from the frozen Test80 manifest")
        if not args.case_list and len(records) != 80:
            raise ValueError(f"formal Test80 requires 80 cases, found {len(records)}")
    if not args.formal and len(records) > 4:
        raise ValueError("development cold-start mode accepts at most four cases")
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    portable_records = [{key:value for key,value in row.items() if key not in ("path", "mtime_ns")} for row in records]
    atomic_json(output_root/f"input_records_{args.device.replace(':', '_')}.json", {"status":"FROZEN_QUEUE","config_sha256":config_hash,"records":portable_records})
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("V5 formal inference requires a CUDA PPU")
    torch.cuda.set_device(device)
    pipeline = V5Pipeline(device, prior_dir=output_root/"priors")
    models = load_classifier_models(device, cfg)
    output=[]
    for index, record in enumerate(records,1):
        print(json.dumps({"stage":"case_start","case_id":record["case_id"],"index":index,"total":len(records)},ensure_ascii=False),flush=True)
        result=process_case(record,pipeline,models,output_root,config_hash,device)
        output.append(result)
        print(json.dumps({"stage":"case_complete","case_id":record["case_id"],"p_final":result["p_final"],"label":result["predicted_label"],"seconds":result["elapsed_seconds"]},ensure_ascii=False),flush=True)
    if len(output)==len(records):
        write_summary(output,output_root)
    return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--config',type=Path,default=CONFIG_PATH)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--case-list',type=Path)
    parser.add_argument('--formal',action='store_true')
    args=parser.parse_args()
    raise SystemExit(run(args))

if __name__=='__main__': main()
