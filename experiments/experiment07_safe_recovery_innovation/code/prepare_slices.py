#!/usr/bin/env python3
"""Create bounded disk backed CTA-GAN slice arrays one case at a time."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as torch_f


ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CACHE = EXP / "runs/G1_baseline/cache"
EXCLUDED = {"CT202202080242", "CT202208040959"}
SUFFIX = {"plain": "_plain_0000.nii.gz", "enhance": "_enhance.nii.gz"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def advise_drop_file_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def rows_for(split: str) -> list[dict[str, str]]:
    with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split and row["id"] not in EXCLUDED]
    if split == "train" and len(rows) != 158:
        raise ValueError(f"expected 158 eligible training patients, found {len(rows)}")
    if split == "val" and len(rows) != 40:
        raise ValueError(f"expected 40 validation patients, found {len(rows)}")
    return rows


def convert_case(row: dict[str, str], split: str, modality: str, force: bool = False) -> dict:
    case_id = row["id"]
    source = ROOT / "训练验证" / split / modality / f"{case_id}{SUFFIX[modality]}"
    if not source.is_file():
        raise FileNotFoundError(source)
    output = CACHE / split / modality / f"{case_id}.npy"
    metadata = output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = {"case_id": case_id, "split": split, "modality": modality,
                   "source_path": str(source.relative_to(ROOT)), "source_size_bytes": source.stat().st_size,
                   "source_mtime_ns": source.stat().st_mtime_ns, "source_sha256": sha256(source),
                   "preprocess": "canonical RAS, HU clip [-1024,3071], bilinear align_corners=False resize to 256x256, fp16",
                   "preprocess_script_sha256": sha256(Path(__file__))}
    if not force and output.is_file() and metadata.is_file():
        try:
            old = json.loads(metadata.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fingerprint and old.get("cache_sha256") == sha256(output):
                advise_drop_file_cache(source)
                return {"status": "SKIPPED_VALID", "case_id": case_id, "split": split, "modality": modality}
        except (OSError, json.JSONDecodeError):
            pass
    started = time.monotonic()
    image = nib.as_closest_canonical(nib.load(str(source), mmap=True))
    torch.set_num_threads(2)
    if len(image.shape) != 3 or image.shape[0] % 2 or image.shape[1] % 2:
        raise ValueError(f"unexpected volume geometry for {case_id}: {image.shape}")
    shape = tuple(int(v) for v in image.shape)
    low = np.lib.format.open_memmap(output.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16,
                                    shape=(shape[2], 256, 256))
    for z0 in range(0, shape[2], 8):
        z1 = min(shape[2], z0 + 8)
        slab = np.asarray(image.dataobj[:, :, z0:z1], dtype=np.float32)
        slab = np.clip(slab, -1024.0, 3071.0)
        normalized = (slab + 1024.0) * (2.0 / 4095.0) - 1.0
        planes = torch.from_numpy(np.transpose(normalized, (2, 1, 0)).copy())[:, None]
        downsampled = torch_f.interpolate(planes, size=(256, 256), mode="bilinear", align_corners=False)
        low[z0:z1] = downsampled[:, 0].numpy().astype(np.float16, copy=False)
    low.flush()
    del low
    temporary = output.with_suffix(".tmp.npy")
    os.replace(temporary, output)
    payload = {"fingerprint": fingerprint, "cache_sha256": sha256(output), "canonical_shape_xyz": list(shape),
               "spacing_mm": [float(v) for v in image.header.get_zooms()[:3]],
               "cache_shape_zyx": [shape[2], 256, 256], "cache_dtype": "float16",
               "elapsed_seconds": time.monotonic() - started}
    atomic_json(metadata, payload)
    advise_drop_file_cache(source)
    return {"status": "COMPLETE", "case_id": case_id, "split": split, "modality": modality,
            "cache": str(output), "elapsed_seconds": payload["elapsed_seconds"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val", "both"), default="train")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--progress", default=str(EXP / "runs/G1_baseline/cache_prepare/progress.json"))
    args = parser.parse_args()
    splits = ("train", "val") if args.split == "both" else (args.split,)
    CACHE.mkdir(parents=True, exist_ok=True)
    total = sum(len(rows_for(split)) * 2 for split in splits)
    done = 0
    for split in splits:
        for row in rows_for(split):
            for modality in ("plain", "enhance"):
                result = convert_case(row, split, modality, args.force)
                done += 1
                if result["status"] == "COMPLETE":
                    with (CACHE / "prepare.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                        stream.flush()
                if done % 10 == 0 or done == total:
                    print(f"slice cache {done}/{total} {split} {row['id']} {modality} {result['status']}", flush=True)
                atomic_json(Path(args.progress), {"epoch_or_step": f"cache={done}/{total},case={row['id']},modality={modality}",
                                                   "checkpoint_path": str(CACHE / "complete.json"),
                                                   "completed_items": done, "total_items": total})
    manifest = {"status": "COMPLETE", "splits": splits, "excluded_ids": sorted(EXCLUDED),
                "patient_counts": {split: len(rows_for(split)) for split in splits},
                "created_at": time.time(), "protocol": "canonical RAS, HU [-1024,3071], bilinear 256x256, fp16 disk cache",
                "cache_root": str(CACHE)}
    atomic_json(CACHE / "complete.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
