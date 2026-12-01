"""Prepare reusable development arrays. Never resolve a test source path."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from experiment import CACHE, ROOT, dev_cases, read_json, sha256, write_json


def install(path, array):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(tmp, path)


def cache_one(case, modality):
    source = case[modality]
    folder = CACHE / "native" / modality
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / (case["id"] + ".npy")
    low = folder / (case["id"] + ".low.npy")
    meta = out.with_suffix(".json")
    fingerprint = {"source_sha256": source["sha256"], "layout": "canonical RAS stored DHW; norm HU [-1024,3071]; two-by-two bilinear pixel centers", "code_sha256": sha256(__file__)}
    if out.exists() and low.exists() and meta.exists() and read_json(meta) == fingerprint:
        return
    path = ROOT / source["path"]
    if sha256(path) != source["sha256"]:
        raise ValueError(f"source mismatch after audit: {path}")
    image = nib.as_closest_canonical(nib.load(path))
    stored = np.asarray(image.dataobj)
    volume = np.ascontiguousarray(stored.transpose(2, 1, 0))
    install(out, volume)
    if volume.shape[1:] == (512, 512):
        dense = np.empty((len(volume), 256, 256), dtype=np.float16)
        for start in range(0, len(volume), 32):
            slab = np.clip(volume[start:start + 32], -1024, 3071).astype(np.float32)
            slab = (slab + 1024.0) / 4095.0 * 2.0 - 1.0
            dense[start:start + len(slab)] = (slab[:, ::2, ::2] + slab[:, 1::2, ::2]
                                             + slab[:, ::2, 1::2] + slab[:, 1::2, 1::2]) * 0.25
        install(low, dense)
    else:
        raise ValueError(f"unsupported training image dimensions: {volume.shape}")
    write_json(meta, fingerprint)


def native(case_id, modality, low=False):
    suffix = ".low.npy" if low else ".npy"
    return np.load(CACHE / "native" / modality / (case_id + suffix), mmap_mode="r", allow_pickle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cases = list(dev_cases().values())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(cache_one, case, modality) for case in cases for modality in ("plain", "enhance")]
        for n, task in enumerate(as_completed(tasks), 1):
            task.result()
            if n % 30 == 0 or n == len(tasks):
                print(f"development arrays {n}/{len(tasks)}", flush=True)
    write_json(CACHE / "native/complete.json", {"n_cases": len(cases), "source_audit_sha256": sha256(Path(__file__).resolve().parents[1] / "runs/G0_audit/audit.json")})


if __name__ == "__main__":
    main()
