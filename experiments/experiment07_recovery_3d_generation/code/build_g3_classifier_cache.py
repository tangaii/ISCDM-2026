"""Build the train158/val40 classifier cache from the frozen G3-A sCTA model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiment import CACHE, dev_cases, read_json, sha256, write_json
from evaluate_g1_madunet import resize_to_shape
from g3_refinement import ResidualRefiner, predict_refined
from prepare import native
from train_g1_madunet import HIGH, LOW

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "final_selection"))
from pipeline import WINDOW_SCTA, classifier_views


def preprocessing_fingerprint() -> str:
    paths = (
        Path(__file__).resolve(),
        EXP / "code/evaluate_g1_madunet.py",
        EXP / "code/g3_refinement.py",
        EXP / "code/evaluate_g3_refinement.py",
        EXP / "final_selection/pipeline.py",
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def run(args: argparse.Namespace) -> None:
    cases = dev_cases()
    ids = sorted(cases)
    train_n = sum(cases[case_id]["split"] == "train" for case_id in ids)
    val_n = sum(cases[case_id]["split"] == "val" for case_id in ids)
    if (train_n, val_n) != (158, 40):
        raise RuntimeError(f"expected train158/val40, received train{train_n}/val{val_n}")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    refiner = ResidualRefiner().to(device)
    refiner.load_state_dict(state["model"], strict=True)
    refiner.eval()

    source_metadata_path = CACHE / "E07_G1_madunet_full_v2/metadata.json"
    source_metadata = read_json(source_metadata_path)
    first_stage_dir = CACHE / "E07_G1_madunet_full_v2/plain"
    ncct_cache = CACHE / "classifier_ncct"
    ncct_metadata = ncct_cache / "metadata.json"
    if not ncct_metadata.is_file():
        raise FileNotFoundError(f"NCCT cache is missing: {ncct_metadata}")

    generator_sha = source_metadata["generator_sha256"]
    if state["config"].get("generator_sha256") != generator_sha:
        raise RuntimeError("G3-A checkpoint was trained against a different first-stage generator")
    refiner_sha = sha256(args.checkpoint)
    prep_sha = preprocessing_fingerprint()
    output = CACHE / args.cache_name / "classifier"
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    for index, case_id in enumerate(ids, 1):
        row = cases[case_id]
        source_path = CACHE / "madunet_1p5/plain" / f"{case_id}.npy"
        first_stage_path = first_stage_dir / f"{case_id}.npy"
        source_sidecar = read_json(first_stage_path.with_suffix(".json"))
        source_signature = source_sidecar.get("signature", {})
        if (source_signature.get("plain_sha256") != row["plain"]["sha256"]
                or source_signature.get("source_cache_sha256") != sha256(source_path)
                or source_signature.get("generator_sha256") != generator_sha
                or source_signature.get("preprocessing_sha256") != source_metadata["preprocessing_sha256"]
                or source_sidecar.get("cache_sha256") != sha256(first_stage_path)):
            raise RuntimeError(f"G1 first-stage cache provenance mismatch for {case_id}")
        signature = {
            "plain_sha256": row["plain"]["sha256"],
            "source_cache_sha256": sha256(source_path),
            "first_stage_cache_sha256": sha256(first_stage_path),
            "generator_sha256": generator_sha,
            "first_stage_preprocessing_sha256": source_metadata["preprocessing_sha256"],
            "first_stage_sidecar_sha256": sha256(first_stage_path.with_suffix(".json")),
            "refiner_sha256": refiner_sha,
            "preprocessing_sha256": prep_sha,
            "target_spacing_mm": 1.5,
            "classifier_window_hu": list(WINDOW_SCTA),
            "prediction_format": "physical HU after G3-A inverse normalization",
            "native_restoration": "trilinear zoom using audited canonical geometry",
            "test_used": False,
        }
        cache_path = output / f"{case_id}.npy"
        sidecar_path = cache_path.with_suffix(".json")
        if cache_path.exists() or sidecar_path.exists():
            if not cache_path.is_file() or not sidecar_path.is_file():
                raise FileExistsError(f"partial G3 classifier cache exists for {case_id}")
            existing = read_json(sidecar_path)
            if existing.get("signature") == signature and existing.get("cache_sha256") == sha256(cache_path):
                continue
            raise RuntimeError(f"G3 classifier cache provenance mismatch for {case_id}")

        source = np.load(source_path, mmap_mode="r", allow_pickle=False)
        first_stage = np.load(first_stage_path, mmap_mode="r", allow_pickle=False)
        if source.shape != first_stage.shape:
            raise ValueError(f"G3 cache input shapes differ for {case_id}")
        prediction = predict_refined(refiner, source, first_stage, device, args.batch_size, args.stride)
        prediction_hu = prediction * (HIGH - LOW) + LOW
        native_shape = native(case_id, "plain").shape
        prediction_hu = resize_to_shape(prediction_hu, native_shape)
        prediction_xyz = prediction_hu.transpose(2, 1, 0)
        spacing = tuple(float(value) for value in row["plain"]["canonical_spacing_mm"])
        normalized, raw, pads = classifier_views(prediction_xyz, spacing, WINDOW_SCTA)
        temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.stack((normalized, raw)), allow_pickle=False)
        os.replace(temporary, cache_path)
        write_json(sidecar_path, {"signature": signature, "padding_dhw": pads.tolist(),
                                  "cache_sha256": sha256(cache_path)})
        if index % 20 == 0 or index == len(ids):
            print(f"G3-A classifier cache {index}/{len(ids)} elapsed={time.monotonic()-started:.1f}s",
                  flush=True)
        del source, first_stage, prediction, prediction_hu, prediction_xyz

    metadata = {
        "status": "COMPLETE",
        "ids": ids,
        "train_n": train_n,
        "val_n": val_n,
        "split": "fixed train158/val40",
        "generator_sha256": generator_sha,
        "refiner_checkpoint": str(args.checkpoint),
        "refiner_sha256": refiner_sha,
        "preprocessing_sha256": prep_sha,
        "source_cache_metadata_sha256": sha256(source_metadata_path),
        "ncct_cache_metadata_sha256": sha256(ncct_metadata),
        "delta_definition": "clip((sCTA_raw_hu - NCCT_raw_hu) / 2000, -2, 2)",
        "target_spacing_mm": 1.5,
        "device": args.device,
        "test_used": False,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(output / "metadata.json", metadata)
    print(json.dumps({key: value for key, value in metadata.items() if key != "ids"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--cache-name", default="E07_G3A_refinement")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=64)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
