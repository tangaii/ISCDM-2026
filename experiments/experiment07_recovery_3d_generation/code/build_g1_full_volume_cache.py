"""Build train/val-only 1.5 mm first-stage sCTA volumes for G3-A."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiment import CACHE, dev_cases, sha256, write_json
from evaluate_g1_madunet import predict_resampled
from train_g1_madunet import HIGH, LOW, make_networks, cache_path


TARGET_SPACING_MM = 1.5


def run(args: argparse.Namespace) -> None:
    cases = dev_cases()
    train_n = sum(row["split"] == "train" for row in cases.values())
    val_n = sum(row["split"] == "val" for row in cases.values())
    if (train_n, val_n) != (158, 40):
        raise RuntimeError(f"expected train158/val40, found train{train_n}/val{val_n}")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    generator, _ = make_networks(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()
    generator_sha = sha256(args.checkpoint)
    code_sha = hashlib.sha256("".join(
        sha256(path) for path in (Path(__file__).resolve(), Path(__file__).with_name("evaluate_g1_madunet.py"))
    ).encode()).hexdigest()
    output = CACHE / "E07_G1_madunet_full_v2" / "plain"
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    for index, case_id in enumerate(sorted(cases), 1):
        row = cases[case_id]
        source = cache_path(case_id, "plain")
        source_sha = row["plain"]["sha256"]
        destination = output / f"{case_id}.npy"
        metadata_path = destination.with_suffix(".json")
        signature = {
            "plain_sha256": source_sha,
            "source_cache_sha256": sha256(source),
            "generator_sha256": generator_sha,
            "preprocessing_sha256": code_sha,
            "target_spacing_mm": TARGET_SPACING_MM,
            "layout": "canonical RAS DHW",
            "normalization": "float16 [0,1], HU clipped [-1024,3000]",
        }
        if destination.exists() or metadata_path.exists():
            if not destination.is_file() or not metadata_path.is_file():
                raise FileExistsError(f"partial G3 cache exists for {case_id}")
            current = json.loads(metadata_path.read_text(encoding="utf-8"))
            if current.get("signature") != signature or current.get("cache_sha256") != sha256(destination):
                raise RuntimeError(f"G3 cache signature mismatch for {case_id}")
            continue

        normalized = np.load(source, mmap_mode="r", allow_pickle=False)
        if not np.isfinite(normalized).all() or float(normalized.min()) < 0 or float(normalized.max()) > 1:
            raise ValueError(f"G1 1.5mm source cache is invalid for {case_id}")
        prediction = predict_resampled(generator, normalized, device,
                                       args.batch_size, args.stride)
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, prediction.astype(np.float16), allow_pickle=False)
        os.replace(temporary, destination)
        signature_record = {"signature": signature, "source_cache_shape_dhw": list(normalized.shape),
                            "output_shape_dhw": list(prediction.shape),
                            "cache_sha256": sha256(destination)}
        write_json(metadata_path, signature_record)
        if index % 20 == 0 or index == len(cases):
            print(f"G3 first-stage sCTA cache {index}/{len(cases)} elapsed={time.monotonic()-started:.1f}s",
                  flush=True)

    metadata = {
        "status": "COMPLETE", "split": "fixed train158/val40", "train_n": train_n,
        "val_n": val_n, "generator_checkpoint": str(args.checkpoint),
        "generator_sha256": generator_sha, "preprocessing_sha256": code_sha,
        "target_spacing_mm": TARGET_SPACING_MM, "source_modality": "NCCT only",
        "output_format": "canonical RAS DHW float16 [0,1] at 1.5 mm",
        "case_ids": sorted(cases), "test_used": False,
        "device": args.device, "elapsed_seconds": time.monotonic() - started,
    }
    write_json(output.parent / "metadata.json", metadata)
    print(json.dumps({key: value for key, value in metadata.items() if key != "case_ids"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=64)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
