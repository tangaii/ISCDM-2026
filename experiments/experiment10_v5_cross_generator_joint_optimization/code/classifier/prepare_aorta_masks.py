"""Project frozen V5 NCCT-only aorta priors onto the classifier input grid."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from common import ROOT, cases, drop_cache, ncct_path
from views import DHW, SPACING, native_crop

PRIOR_ROOT = ROOT / "runs/G1_generation"
OUTPUT = ROOT / "runs/G5_aorta_delta/masks"
PROTOCOL = "v5-hard-prior-native-canonical-then-e09-1p5mm-center-mask-v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_stamp(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prior_path(split: str, case_id: str) -> Path:
    root = PRIOR_ROOT / ("prior_cache_test" if split == "test" else "prior_cache")
    return root / f"{case_id}_plain_0000.npz"


def physical_mask_view(mask_xyz: np.ndarray, spacing: tuple[float, float, float]):
    crop = mask_xyz[native_crop(mask_xyz.shape, spacing)]
    factors = tuple(float(step) / SPACING for step in spacing)
    if any(abs(factor - 1.0) >= 1e-3 for factor in factors):
        size = tuple(max(1, round(n * step)) for n, step in zip(crop.shape, factors))
        crop = ndimage.zoom(crop.astype(np.uint8), tuple(k / n for k, n in zip(size, crop.shape)),
                            order=0, mode="nearest", prefilter=False)
    crop = crop.transpose(2, 1, 0)
    sizes = tuple(min(a, b) for a, b in zip(crop.shape, DHW))
    starts = tuple((a - k) // 2 for a, k in zip(crop.shape, sizes))
    bounds = tuple(((a - k) // 2, (a - k) // 2 + k) for a, k in zip(DHW, sizes))
    result = np.zeros(DHW, dtype=np.uint8)
    destination = tuple(slice(a, b) for a, b in bounds)
    source = tuple(slice(s, s + k) for s, k in zip(starts, sizes))
    result[destination] = crop[source]
    return result, bounds


def packed_mask(source: Path, prior: Path):
    with np.load(prior, allow_pickle=False) as record:
        hard = np.asarray(record["mask"], dtype=np.uint8)
        prior_affine = np.asarray(record["affine"], dtype=np.float64)
        prior_signature = str(record["signature"].item())
    image = nib.as_closest_canonical(nib.load(str(source), mmap=True))
    transform = np.linalg.solve(prior_affine, image.affine)
    native_mask = ndimage.affine_transform(
        hard,
        transform[:3, :3],
        transform[:3, 3],
        output_shape=image.shape,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    mask_view, bounds = physical_mask_view(native_mask > 0, image.header.get_zooms()[:3])
    record = {
        "protocol": PROTOCOL,
        "source_identity": source_stamp(source),
        "prior_signature": prior_signature,
        "prior_sha256": file_sha256(prior),
        "native_shape_xyz": list(image.shape),
        "native_affine": image.affine.tolist(),
        "input_dhw": list(DHW),
        "bounds_dhw": [list(pair) for pair in bounds],
        "packed_mask_sha256": hashlib.sha256(np.packbits(mask_view.reshape(-1)).tobytes()).hexdigest(),
        "covered_voxels": int(mask_view.sum()),
    }
    return np.packbits(mask_view.reshape(-1)), record


def cached_valid(destination: Path, source: Path, prior: Path) -> bool:
    """Validate a completed packed projection without repeating its native-grid resample."""
    sidecar = destination.with_suffix(".json")
    if not destination.is_file() or not sidecar.is_file():
        return False
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        source_identity = source_stamp(source)
        with np.load(prior, allow_pickle=False) as record:
            prior_signature = str(record["signature"].item())
        with np.load(destination, allow_pickle=False) as record:
            packed = record["packed"]
            shape = record["shape"].tolist()
        return (metadata.get("protocol") == PROTOCOL
                and metadata.get("source_identity") == source_identity
                and metadata.get("prior_signature") == prior_signature
                and metadata.get("prior_sha256") == file_sha256(prior)
                and metadata.get("input_dhw") == list(DHW)
                and shape == list(DHW)
                and metadata.get("packed_mask_sha256") == hashlib.sha256(packed.tobytes()).hexdigest())
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def write_case(split: str, case_id: str) -> str:
    source, prior = ncct_path(split, case_id), prior_path(split, case_id)
    if not prior.is_file():
        raise FileNotFoundError(prior)
    destination = OUTPUT / split / f"{case_id}.npz"
    if cached_valid(destination, source, prior):
        return "SKIPPED_VALID"
    sidecar = destination.with_suffix(".json")
    packed, record = packed_mask(source, prior)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp.npz")
    np.savez(temporary, packed=packed, shape=np.asarray(DHW, dtype=np.int32))
    temporary.replace(destination)
    side_tmp = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
    side_tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    side_tmp.replace(sidecar)
    drop_cache(source)
    drop_cache(prior)
    return "COMPLETE"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), required=True)
    args = parser.parse_args()
    summary = {}
    for split in args.splits:
        rows = cases(split)
        counts = {"COMPLETE": 0, "SKIPPED_VALID": 0}
        for index, row in enumerate(rows, start=1):
            counts[write_case(split, row["id"])] += 1
            if index % 25 == 0 or index == len(rows):
                print(json.dumps({"split": split, "completed": index, "expected": len(rows)}), flush=True)
        summary[split] = {"status": "COMPLETE", "cases": len(rows), "counts": counts,
                          "protocol": PROTOCOL}
    path = ROOT / "results/G5_aorta_delta/mask_preparation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
