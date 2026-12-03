#!/usr/bin/env python3
"""Bounded memory checks on a deliberately large development case.

The probe reads one compressed NIfTI in slabs and writes a disk backed
float16 preprocessing product. It never keeps the complete source and
preprocessed volume in Python memory at the same time.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def process(args: argparse.Namespace) -> int:
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    started = time.monotonic()
    image = nib.as_closest_canonical(nib.load(str(source), mmap=True))
    shape = tuple(int(v) for v in image.shape)
    zooms = tuple(float(v) for v in image.header.get_zooms()[:3])
    if len(shape) != 3 or shape[0] < 128 or shape[1] < 128 or shape[2] < 128:
        raise ValueError(f"probe case is not a large 3-D volume: {shape}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Canonical storage is Z,Y,X. The memmap keeps only the disk-backed output.
    mapped = np.lib.format.open_memmap(output, mode="w+", dtype=np.float16,
                                       shape=(shape[2], shape[1] // 2, shape[0] // 2))
    running_sum = 0.0
    running_sq = 0.0
    voxel_count = 0
    raw_min, raw_max = np.inf, -np.inf
    chunk = 8
    for z0 in range(0, shape[2], chunk):
        z1 = min(shape[2], z0 + chunk)
        slab = np.asarray(image.dataobj[:, :, z0:z1], dtype=np.float32)
        if not np.isfinite(slab).all():
            raise ValueError(f"non-finite slab at z={z0}")
        slab = np.clip(slab, -1024.0, 3071.0)
        raw_min = min(raw_min, float(slab.min()))
        raw_max = max(raw_max, float(slab.max()))
        running_sum += float(slab.sum(dtype=np.float64))
        running_sq += float(np.square(slab, dtype=np.float64).sum(dtype=np.float64))
        voxel_count += int(slab.size)
        norm = ((slab + 1024.0) / 4095.0 * 2.0 - 1.0).astype(np.float32, copy=False)
        # Area average for a bounded, on-disk 2x2 preprocessing representation.
        norm = norm[: shape[0] - shape[0] % 2, : shape[1] - shape[1] % 2]
        low = (norm[0::2, 0::2] + norm[1::2, 0::2] +
               norm[0::2, 1::2] + norm[1::2, 1::2]) * 0.25
        mapped[z0:z1] = np.transpose(low, (2, 1, 0)).astype(np.float16, copy=False)
        if args.progress:
            atomic_json(Path(args.progress), {"epoch_or_step": f"z={z1}/{shape[2]}",
                                               "checkpoint_path": str(output),
                                               "source": str(source)})
    mapped.flush()
    del mapped
    mean = running_sum / voxel_count
    variance = max(running_sq / voxel_count - mean * mean, 0.0)
    result = {
        "status": "COMPLETE",
        "source": str(source),
        "canonical_shape_xyz": list(shape),
        "spacing_mm": list(zooms),
        "voxel_count": voxel_count,
        "hu_clip": [-1024.0, 3071.0],
        "observed_clipped_min": raw_min,
        "observed_clipped_max": raw_max,
        "observed_clipped_mean": mean,
        "observed_clipped_sd": variance ** 0.5,
        "preprocessed_memmap": str(output),
        "preprocessed_shape_zyx": [shape[2], shape[1] // 2, shape[0] // 2],
        "elapsed_seconds": time.monotonic() - started,
    }
    atomic_json(Path(args.result), result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--progress", default="")
    return process(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
