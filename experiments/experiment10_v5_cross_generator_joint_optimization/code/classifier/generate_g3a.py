"""Generate an E09 G3-A sCTA from an arbitrary NCCT input, in an isolated process."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
PROJECT = ROOT.parent.parent
E07 = PROJECT / "experiments/experiment07_safe_recovery_innovation"
E08 = PROJECT / "experiments/experiment08_aorta_fidelity_robust_diagnosis"
E09 = PROJECT / "experiments/experiment09_aorta_refinement_ensemble"
sys.path.insert(0, str(E09 / "code"))

from common import G1, REFINERS, drop_cache, torch_runtime
from evaluate_generation import native_export
from generation import GeneratorPipeline, load_volume, prepare_low, restore, sha256


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identifier(path: Path) -> str:
    name = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem
    return name.removesuffix("_plain_0000")


def output_path(path: Path, directory: Path) -> Path:
    return directory / f"{identifier(path)}_enhance.nii.gz"


def source_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def generate(source: Path, destination: Path, device: torch.device, work: Path) -> dict:
    original, canonical, volume, spacing = load_volume(source)
    pipeline = GeneratorPipeline(device, generator_path=G1)
    coarse = pipeline.coarse(volume, work)
    low_ncct = prepare_low(volume, spacing, device)
    low_coarse = prepare_low(coarse, spacing, device, low_ncct.shape)
    refiner = REFINERS["G3-A"]
    refined = pipeline.refine(refiner, low_ncct, low_coarse)
    prediction = restore(refined, low_coarse, coarse, volume.shape, device, mode="full")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp.nii.gz")
    native_export(original, prediction, temporary)
    os.replace(temporary, destination)
    record = {"status": "COMPLETE", "source": source_identity(source),
              "generator_sha256": sha256(G1), "refiner_sha256": sha256(refiner),
              "native_shape_xyz": list(original.shape), "affine": original.affine.tolist(),
              "qform_code": int(original.header["qform_code"]),
              "sform_code": int(original.header["sform_code"]),
              "output_sha256": file_hash(destination), "dtype": "float32"}
    if isinstance(coarse, np.memmap):
        coarse._mmap.close()
    drop_cache(work)
    work.unlink(missing_ok=True)
    del original, canonical, volume, coarse, low_ncct, low_coarse, refined, prediction
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    sources = sorted(path for path in args.input_dir.iterdir()
                     if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    ids = [identifier(path) for path in sources]
    if len(set(ids)) != len(ids) or not sources or not 0 <= args.shard < args.shards:
        parser.error("input files must have unique case IDs and valid shard arguments")
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        parser.error("G3-A native synthesis requires a CUDA device")
    torch.cuda.set_device(device)
    torch_runtime()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in sources[args.shard::args.shards]:
        destination = output_path(source, args.output_dir)
        sidecar = destination.with_name(destination.name + ".json")
        source_record = source_identity(source)
        if destination.is_file() and sidecar.is_file():
            saved = json.loads(sidecar.read_text())
            if (saved.get("status") == "COMPLETE" and saved.get("source") == source_record
                    and saved.get("generator_sha256") == sha256(G1)
                    and saved.get("refiner_sha256") == sha256(REFINERS["G3-A"])
                    and saved.get("output_sha256") == file_hash(destination)):
                continue
        record = generate(source, destination, device, args.output_dir / f".{identifier(source)}.work.npy")
        image = nib.load(str(destination), mmap=True)
        source_image = nib.load(str(source), mmap=True)
        if (image.shape != source_image.shape or not np.allclose(image.affine, source_image.affine, atol=1e-5, rtol=0)
                or image.get_data_dtype() != np.dtype(np.float32)):
            raise ValueError(f"G3-A output geometry or HU representation invalid for {source.name}")
        temporary = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(temporary, sidecar)
        print(json.dumps({"case_id": identifier(source), "status": "COMPLETE"}), flush=True)


if __name__ == "__main__":
    main()
