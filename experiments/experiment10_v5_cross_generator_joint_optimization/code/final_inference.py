"""Run a hash-locked NCCT-only generator and diagnosis configuration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parent
V5_CODE = ROOT / "code/v5"
CLASSIFIER_CODE = ROOT / "code/classifier"
VENDOR = ROOT / "vendor/ISICDM-2026-Challenge-4"
sys.path.insert(0, str(CLASSIFIER_CODE))
sys.path.insert(0, str(V5_CODE))

from common import atomic_json, torch_runtime  # noqa: E402
from delta_fusion import load_local  # noqa: E402
from prepare_classifier import lineage as v5_lineage  # noqa: E402
from views import DHW, physical_view, prepare_pair  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("no patient predictions to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def output_name(path: Path) -> str:
    name = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem
    return f"{name.removesuffix('_plain_0000')}_enhance.nii.gz"


def case_id(path: Path) -> str:
    name = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem
    return name.removesuffix("_plain_0000")


def sources(args: argparse.Namespace) -> list[Path]:
    if args.input is not None:
        paths = [args.input.resolve()]
    else:
        paths = sorted(path.resolve() for path in args.input_dir.iterdir()
                       if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    identifiers = [case_id(path) for path in paths]
    if not paths or len(set(identifiers)) != len(identifiers):
        raise ValueError("input must contain NIfTI cases with unique IDs")
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("an input NIfTI is unavailable")
    return paths


def verify_config(config_path: Path) -> tuple[dict, dict[str, str]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    actual = {}
    for role, item in config["weights"].items():
        path = Path(item["path"]).resolve()
        digest = sha256_file(path)
        if digest != item["sha256"]:
            raise ValueError(f"frozen {role} SHA256 differs from configuration")
        actual[role] = digest
    return config, actual


def run_v5(args: argparse.Namespace, selected: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    totalseg_path = PROJECT / "experiments/experiment07_safe_recovery_innovation/envs/totalsegmentator_pkgs"
    environment["TOTALSEG_PYTHONPATH"] = str(totalseg_path)
    environment["PYTHONPATH"] = os.pathsep.join((str(V5_CODE), str(totalseg_path),
                                                  environment.get("PYTHONPATH", "")))
    environment["TOTALSEG_WEIGHTS_PATH"] = str(
        PROJECT / "experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator")
    environment["V5_PRIOR_CACHE"] = str(ROOT / "runs/G1_generation/prior_cache")
    with TemporaryDirectory(prefix="e10-ncct-input-") as temporary:
        input_dir = Path(temporary)
        for source in selected:
            (input_dir / source.name).symlink_to(source)
        command = [sys.executable, str(V5_CODE / "infer_v5_ncct_only.py"),
                   "--input-dir", str(input_dir), "--output-dir", str(output),
                   "--v2-weight", str(VENDOR / "runs/cta_improved_v2/generator_best.pt"),
                   "--v4-weight", str(VENDOR / "runs/cta_structure_v4/generator_blend.pt"),
                   "--v5-weight", str(VENDOR / "runs/cta_aorta_v5/refiner_best.pt"),
                   "--device", args.device, "--shard", "0", "--shards", "1"]
        subprocess.run(command, check=True, env=environment)


def run_g3a(args: argparse.Namespace, selected: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="e10-ncct-input-") as temporary:
        input_dir = Path(temporary)
        for source in selected:
            (input_dir / source.name).symlink_to(source)
        command = [sys.executable, str(CLASSIFIER_CODE / "generate_g3a.py"),
                   "--input-dir", str(input_dir), "--output-dir", str(output),
                   "--device", args.device]
        subprocess.run(command, check=True)


def verify_generation(config: dict, source: Path, destination: Path) -> dict:
    sidecar_path = destination.with_name(destination.name + ".json")
    if not destination.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"generated sCTA or provenance sidecar missing for {case_id(source)}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    stat = source.stat()
    if sidecar.get("status") != "COMPLETE":
        raise ValueError(f"incomplete sCTA record for {case_id(source)}")
    if config["generator"]["kind"] == "v5":
        if sidecar.get("weights_sha256") != {
                key: config["weights"][key]["sha256"] for key in ("v2", "v4", "v5_refiner")}:
            raise ValueError(f"V5 lineage differs for {case_id(source)}")
    else:
        if (sidecar.get("generator_sha256") != config["weights"]["g1"]["sha256"]
                or sidecar.get("refiner_sha256") != config["weights"]["g3a_refiner"]["sha256"]):
            raise ValueError(f"G3-A lineage differs for {case_id(source)}")
    identity = sidecar.get("source", {})
    matches = (identity.get("path") == str(source.resolve())
               and identity.get("size") == stat.st_size
               and identity.get("mtime_ns") == stat.st_mtime_ns)
    output_hash = sidecar.get("output_sha256")
    if not matches or output_hash != sha256_file(destination):
        raise ValueError(f"sCTA input identity or output checksum differs for {case_id(source)}")
    ncct = nib.load(str(source), mmap=True)
    scta = nib.load(str(destination), mmap=True)
    if scta.shape != ncct.shape or not np.allclose(scta.affine, ncct.affine, atol=1e-5, rtol=0):
        raise ValueError(f"native sCTA geometry differs for {case_id(source)}")
    for form in ("qform_code", "sform_code"):
        if int(scta.header[form]) != int(ncct.header[form]):
            raise ValueError(f"native sCTA {form} differs for {case_id(source)}")
    if scta.get_data_dtype() not in (np.dtype(np.int16), np.dtype(np.float32)):
        raise ValueError(f"unexpected HU output type for {case_id(source)}")
    return sidecar


def classify(config: dict, actual_hashes: dict[str, str], selected: list[Path],
             scta_dir: Path, output: Path, args: argparse.Namespace) -> list[dict]:
    torch_runtime()
    device = torch.device(args.device)
    classifiers = config["classifier"]["checkpoints"]
    models = []
    for item in classifiers:
        path = Path(item["path"]).resolve()
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"classifier weight changed while running: {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("signature", {}).get("lineage") != item["lineage"]:
            raise ValueError(f"classifier lineage differs from frozen config: {path}")
        model, _ = load_local(path, device, expected_lineage=item["lineage"])
        models.append(model)
    ensemble = config["classifier"].get("combine", "mean_logit")
    if ensemble not in {"single", "mean_logit"}:
        raise ValueError(f"unsupported classifier combination {ensemble}")
    calibration = config["classifier"]["calibration"]
    rows = []
    with torch.inference_mode():
        for source in selected:
            destination = scta_dir / output_name(source)
            sidecar = verify_generation(config, source, destination)
            ncct_image = nib.as_closest_canonical(nib.load(str(source), mmap=True))
            scta_image = nib.as_closest_canonical(nib.load(str(destination), mmap=True))
            ncct = np.asarray(ncct_image.dataobj, dtype=np.float32)
            scta = np.asarray(scta_image.dataobj, dtype=np.float32)
            if not np.isfinite(ncct).all() or not np.isfinite(scta).all():
                raise ValueError(f"nonfinite HU in {case_id(source)}")
            spacing = ncct_image.header.get_zooms()[:3]
            ncct_view, bounds = physical_view(ncct, spacing)
            scta_view, scta_bounds = physical_view(scta, spacing)
            if tuple(bounds) != tuple(scta_bounds) or ncct_view.shape != DHW or scta_view.shape != DHW:
                raise ValueError(f"classifier crop mismatch in {case_id(source)}")
            logits = []
            for model in models:
                inputs = prepare_pair(ncct_view, scta_view, bounds, device, seed=None,
                                      source_spacing_z=float(spacing[2]))
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                    logits.append(float(model(*(value[None] for value in inputs)).float().item()))
            raw_logit = logits[0] if ensemble == "single" else float(np.mean(np.asarray(logits, dtype=np.float64)))
            probability = float(expit(np.float64(calibration["slope"] * raw_logit
                                                 + calibration["intercept"])))
            stat = source.stat()
            rows.append({"case_id": case_id(source), "source_path": str(source),
                         "scta_path": str(destination), "scta_sha256": sidecar["output_sha256"],
                         "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                         "raw_logit": raw_logit, "member_logits": json.dumps(logits),
                         "probability": probability, "threshold": calibration["threshold"],
                         "predicted_label": int(probability >= calibration["threshold"])})
            del ncct_image, scta_image, ncct, scta, ncct_view, scta_view
    return rows


def merge_shards(config: dict, args: argparse.Namespace) -> None:
    rows = []
    for shard in range(args.shards):
        path = args.output_dir / f"diagnosis_predictions_shard_{shard:03d}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    identifiers = [row["case_id"] for row in rows]
    if not rows or len(set(identifiers)) != len(identifiers):
        raise ValueError("prediction shard contains missing or duplicate case IDs")
    rows.sort(key=lambda row: row["case_id"])
    write_csv(args.output_dir / "diagnosis_predictions.csv", rows)
    atomic_json(args.output_dir / "inference_record.json", {
        "status": "COMPLETE", "system": config["system"], "cases": len(rows),
        "new_test80": "NOT_ACCESSED", "predictions": str(args.output_dir / "diagnosis_predictions.csv"),
        "config": str(args.config.resolve()), "shards": args.shards})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()
    config, hashes = verify_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_shards:
        if args.input is not None or args.input_dir is not None:
            parser.error("merge-shards consumes prediction shards and does not take NCCT inputs")
        merge_shards(config, args)
        return
    if (args.input is None) == (args.input_dir is None):
        parser.error("provide exactly one of --input or --input-dir")
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error("--input-dir must be an existing directory")
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= shard < shards")
    if args.input is not None and args.shards != 1:
        parser.error("single-case inference uses one shard")
    all_sources = sources(args)
    selected = all_sources[args.shard::args.shards]
    if not selected:
        raise ValueError(f"shard {args.shard} contains no NCCT inputs")
    scta_dir = args.output_dir / "scta"
    if config["generator"]["kind"] == "v5":
        if args.input is None:
            run_v5(args, selected, scta_dir)
        else:
            run_v5(args, [args.input.resolve()], scta_dir)
    elif config["generator"]["kind"] == "e09_g3a":
        run_g3a(args, selected, scta_dir)
    else:
        raise ValueError(f"unsupported generator kind {config['generator']['kind']}")
    rows = classify(config, hashes, selected, scta_dir, args.output_dir, args)
    name = ("diagnosis_predictions.csv" if args.shards == 1
            else f"diagnosis_predictions_shard_{args.shard:03d}.csv")
    write_csv(args.output_dir / name, rows)
    record_name = ("inference_record.json" if args.shards == 1
                   else f"inference_record_shard_{args.shard:03d}.json")
    atomic_json(args.output_dir / record_name, {
        "status": "COMPLETE", "system": config["system"], "input_cases": len(selected),
        "device": args.device, "shard": args.shard, "shards": args.shards,
        "new_test80": "NOT_ACCESSED", "weights": hashes,
        "predictions": str(args.output_dir / name), "source_is_ncct_only": True})
    print(json.dumps({"status": "COMPLETE", "cases": len(rows), "predictions": str(args.output_dir / name)},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
