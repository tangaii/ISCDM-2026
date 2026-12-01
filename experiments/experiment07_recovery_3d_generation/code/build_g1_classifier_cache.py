"""Generate matched G1 sCTA inputs for the fixed train158/val40 classifier split."""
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

from experiment import CACHE, RUNS, dev_cases, read_json, sha256, write_json
from evaluate_g1_madunet import predict_resampled, resize_to_shape
from prepare import native
from train_g1_madunet import HIGH, LOW, make_networks, cache_path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "final_selection"))
from pipeline import WINDOW_SCTA, classifier_views


def code_fingerprint() -> str:
    files = [Path(__file__).resolve(), EXP / "code/evaluate_g1_madunet.py",
             EXP / "code/train_g1_madunet.py", EXP / "final_selection/pipeline.py"]
    digest = hashlib.sha256()
    for path in files:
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
    generator, _ = make_networks(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    generator.load_state_dict(checkpoint["generator"], strict=True)
    generator.eval()
    generator_sha = sha256(args.checkpoint)
    preprocessing_sha = code_fingerprint()
    source_hashes = {case_id: cases[case_id]["plain"]["sha256"] for case_id in ids}
    output = CACHE / args.cache_name / "classifier"
    ncct_cache = CACHE / "classifier_ncct"
    ncct_metadata = ncct_cache / "metadata.json"
    if not ncct_metadata.is_file():
        raise FileNotFoundError(f"NCCT cache is missing: {ncct_metadata}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    batch_size = args.batch_size
    stride = args.stride

    for index, case_id in enumerate(ids, 1):
        row = cases[case_id]
        spacing = tuple(float(value) for value in row["plain"]["canonical_spacing_mm"])
        signature = {
            "plain_sha256": row["plain"]["sha256"],
            "generator_sha256": generator_sha,
            "preprocessing_sha256": preprocessing_sha,
            "target_spacing_mm": 1.5,
            "native_restoration": "trilinear zoom, same geometry procedure as val evaluation",
            "classifier_window_hu": list(WINDOW_SCTA),
            "classifier_target_spacing_mm": 1.5,
            "prediction_format": "physical HU after inverse normalization",
            "batch_size": batch_size,
            "stride": stride,
        }
        cache_path_out = output / f"{case_id}.npy"
        metadata_path = cache_path_out.with_suffix(".json")
        if cache_path_out.exists() or metadata_path.exists():
            if not cache_path_out.is_file() or not metadata_path.is_file():
                raise FileExistsError(f"partial cache exists for {case_id}; preserved it and stopped")
            existing = read_json(metadata_path)
            if (existing.get("signature") == signature
                    and existing.get("cache_sha256") == sha256(cache_path_out)):
                continue
            raise RuntimeError(f"cache signature mismatch for {case_id}; choose a new cache name")

        plain_1p5 = np.load(cache_path(case_id, "plain"), mmap_mode="r", allow_pickle=False)
        prediction_normalized = predict_resampled(generator, plain_1p5, device, batch_size, stride)
        prediction_hu_1p5 = prediction_normalized * (HIGH - LOW) + LOW
        original_shape = native(case_id, "plain").shape
        prediction_hu_dhw = resize_to_shape(prediction_hu_1p5, original_shape)
        prediction_hu_xyz = prediction_hu_dhw.transpose(2, 1, 0)
        normalized, raw, pads = classifier_views(prediction_hu_xyz, spacing, WINDOW_SCTA)
        tmp_path = cache_path_out.with_name(f".{cache_path_out.name}.{os.getpid()}.tmp")
        with tmp_path.open("wb") as stream:
            np.save(stream, np.stack((normalized, raw)), allow_pickle=False)
        os.replace(tmp_path, cache_path_out)
        write_json(metadata_path, {"signature": signature, "padding_dhw": pads.tolist(),
                                   "cache_sha256": sha256(cache_path_out)})
        if index % 20 == 0 or index == len(ids):
            print(f"matched G1 classifier cache {index}/{len(ids)} elapsed={time.monotonic()-started:.1f}s",
                  flush=True)
        del plain_1p5, prediction_normalized, prediction_hu_1p5, prediction_hu_dhw, prediction_hu_xyz

    metadata = {
        "status": "COMPLETE",
        "ids": ids,
        "train_n": train_n,
        "val_n": val_n,
        "split": "fixed train158/val40",
        "generator_checkpoint": str(args.checkpoint),
        "generator_sha256": generator_sha,
        "preprocessing_sha256": preprocessing_sha,
        "source_plain_hashes_sha256": hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
        "ncct_cache_metadata_sha256": sha256(ncct_metadata),
        "delta_definition": "clip((scta_raw_hu - ncct_raw_hu) / 2000, -2, 2)",
        "target_spacing_mm": 1.5,
        "batch_size": batch_size,
        "stride": stride,
        "device": args.device,
        "amp": "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "off",
        "test_used": False,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(output / "metadata.json", metadata)
    print(json.dumps({key: value for key, value in metadata.items() if key != "ids"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-name", default="E07_G1_madunet")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=64)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
