"""Extract matched E07 G4-B full-scan features for the permitted test cohort."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import E07, FLEXICT, REFINERS, ROOT, Stop, atomic_json, drop_cache, ncct_path
from common import test_case_ids_without_labels
from common import torch_runtime
from ctagan_core import sha256
from generation import GeneratorPipeline, grid_shape, load_volume, prepare_low

sys.path.insert(0, str(E07 / "code"))
import extract_g4_flexict_features as feature_extractor

HU_MIN = -1000.0
HU_MAX = 3000.0


def actual_spacing(shape, source_shape, spacing):
    return tuple(((size - 1) * step / (out - 1)) if out > 1 else step
                 for size, out, step in zip(source_shape, shape, spacing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/G4_local_global/global_features/test/ncct")
    args = parser.parse_args()
    torch_runtime()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder, refiner_model, _ = feature_extractor.load_models(device, REFINERS["C"])
    pipeline = GeneratorPipeline(device)
    pipeline.refiners[REFINERS["C"]] = refiner_model
    generator_hash = sha256(pipeline.generator_path)
    refiner_hash = sha256(REFINERS["C"])
    encoder_hash = sha256(FLEXICT)
    stop = Stop()
    started = time.monotonic()
    rows = test_case_ids_without_labels()
    completed = 0
    for row in rows:
        if stop:
            return 0
        case_id = row["id"]
        output = args.output_dir / f"{case_id}.npy"
        metadata_path = output.with_suffix(".json")
        if output.is_file() and metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("feature_sha256") == sha256(output):
                completed += 1
                continue

        tick = time.monotonic()
        original, canonical, source, spacing = load_volume(ncct_path("test", case_id))
        coarse_work = args.output_dir / f".{case_id}.coarse.npy"
        coarse_native = pipeline.coarse(source, coarse_work)
        low_shape = grid_shape(source.shape, spacing)
        ncct_low = prepare_low(source, spacing, device, low_shape)
        coarse_low = prepare_low(coarse_native, spacing, device, low_shape)
        refined_low = pipeline.refine(REFINERS["C"], ncct_low, coarse_low)
        spacing_2mm = actual_spacing(low_shape, source.shape, spacing)
        ncct_hu = ncct_low * (HU_MAX - HU_MIN) + HU_MIN
        scta_hu = refined_low * (HU_MAX - HU_MIN) + HU_MIN
        features = feature_extractor.extract_window_features(encoder, device,
                                                              feature_extractor.resample_flexict(
                                                                  ncct_hu, spacing_2mm, (-1000.0, 1000.0)),
                                                              feature_extractor.resample_flexict(
                                                                  scta_hu, spacing_2mm, (-1000.0, 3000.0)))
        temporary = output.with_name(f".{output.name}.{__import__('os').getpid()}.tmp.npy")
        with temporary.open("wb") as stream:
            np.save(stream, features.astype(np.float16), allow_pickle=False)
            stream.flush()
        temporary.replace(output)
        signature = {
            "case_id": case_id,
            "generator_sha256": generator_hash,
            "refiner_sha256": refiner_hash,
            "encoder_sha256": encoder_hash,
            "native_shape_xyz": list(source.shape),
            "native_spacing_xyz_mm": list(spacing),
            "grid_shape_xyz": list(low_shape),
            "grid_spacing_xyz_mm": list(spacing_2mm),
            "window_protocol": {"window_dhw": [96, 128, 128], "stride_depth": 48},
        }
        atomic_json(metadata_path, {"status": "COMPLETE", "case_id": case_id,
                                    "feature_shape": list(features.shape), "feature_dtype": "float16",
                                    "feature_sha256": sha256(output), "signature": signature,
                                    "source_ncct": str(ncct_path("test", case_id)),
                                    "inference_batch_size": 1,
                                    "seconds": time.monotonic() - tick})
        if isinstance(coarse_native, np.memmap):
            coarse_native._mmap.close()
        coarse_work.unlink(missing_ok=True)
        del source, ncct_low, coarse_low, refined_low, ncct_hu, scta_hu, features
        del original, canonical
        drop_cache(ncct_path("test", case_id))
        completed += 1
        if completed == 1 or completed % 10 == 0:
            record = {"cases": completed, "total": len(rows),
                      "seconds": time.monotonic() - started,
                      "last_seconds": time.monotonic() - tick}
            atomic_json(args.output_dir / "progress.json", record)
            print(record, flush=True)
    atomic_json(args.output_dir / "complete.json", {
        "status": "COMPLETE", "cases": completed, "seconds": time.monotonic() - started,
        "generator_sha256": generator_hash, "refiner_sha256": refiner_hash,
        "encoder_sha256": encoder_hash, "labels_read": False,
        "reference_roi_read": False, "true_cta_read": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
