"""Synthesize native-space V5 CTA from NCCT and the three frozen generators."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from aorta_v5 import (RECIPE, Refiner, bounds, correct, features, native_from_checkpoint,
                      patch_change, soft_prior)
from aorta_v5_prior import PRIOR_VERSION, load_resampled
from cta_data import SEED, axial_indices, compact_volume, load_volume
from robust_cta import FORMAT, PRECISION
from structure_cta import load_generator_weight as load_v4
from train_cta import load_checkpoint, load_generator_weight as load_v2, setup_cuda
from validate_cta import write_native_nifti


def build_case_prior(source, python, device):
    """Build or reuse a persistent NCCT-only V5 hard prior.

    The cache signature is tied to the V5 prior implementation and source NIfTI
    bytes. The cached mask remains the hard TotalSegmentator output on the V5
    2 mm RAS grid. Soft tapering is applied later by the upstream refiner.
    """
    cache_root = os.environ.get("V5_PRIOR_CACHE")
    signature = json.dumps([PRIOR_VERSION, source.stat().st_size, source.stat().st_mtime_ns])
    if cache_root:
        root = Path(cache_root)
        root.mkdir(parents=True, exist_ok=True)
        key = source.name[:-7] if source.name.lower().endswith(".nii.gz") else source.stem
        persistent = root / f"{key}.npz"
        if persistent.is_file():
            try:
                with np.load(persistent, allow_pickle=False) as data:
                    if data["signature"].item() == signature:
                        return data["plain"].copy(), data["mask"].copy(), data["affine"].copy()
            except (OSError, ValueError, KeyError):
                persistent.unlink(missing_ok=True)
    script = Path(__file__).with_name("aorta_v5_prior.py")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    # The TotalSegmentator package is staged on the server rather than installed
    # into the base interpreter.  Propagate that explicit module path to the
    # child prior process for every resumed shard.
    totalseg_pythonpath = env.get("TOTALSEG_PYTHONPATH")
    if totalseg_pythonpath:
        env["PYTHONPATH"] = totalseg_pythonpath + os.pathsep + env.get("PYTHONPATH", "")
    home = Path(env.get("TOTALSEG_HOME_DIR", Path.home() / ".totalsegmentator"))
    env.setdefault("TOTALSEG_WEIGHTS_PATH", str(home / "nnunet" / "results"))
    with TemporaryDirectory(prefix="v5-prior-") as directory:
        # Private config per child; the downloaded model weights are shared.
        env["TOTALSEG_HOME_DIR"] = directory
        cache = Path(directory) / "prior.npz"
        subprocess.run([python, str(script), "--input-file", str(source), "--output-cache", str(cache),
                        "--device", f"gpu:{device.index}"], check=True, env=env)
        with np.load(cache, allow_pickle=False) as data:
            plain, mask, affine = (data["plain"].copy(), data["mask"].copy(), data["affine"].copy())
    if cache_root:
        temporary = persistent.with_name(f".{persistent.name}.{os.getpid()}.tmp.npz")
        np.savez(temporary, signature=signature, plain=plain, mask=mask, affine=affine)
        temporary.replace(persistent)
    return plain, mask, affine


def synthesize_case(source, destination, v2, v4, refiner, gain, device, totalseg_python):
    plain_roi, mask, roi_affine = build_case_prior(source, totalseg_python, device)
    native_ncct, header = load_volume(source)
    compact = compact_volume(native_ncct, axial_indices(header, len(native_ncct)))
    base = native_from_checkpoint(v4, PRECISION, FORMAT, native_ncct, header, compact,
                                  device=device, canonical=False)
    if mask.any():
        auxiliary = native_from_checkpoint(*v2, native_ncct, header, compact, device=device, canonical=False)
        base_roi = load_resampled(nib.as_closest_canonical(base), mask.shape, roi_affine)
        auxiliary_roi = load_resampled(nib.as_closest_canonical(auxiliary), mask.shape, roi_affine)
        del auxiliary
        prior_weight = soft_prior(ndimage.distance_transform_edt(~mask))
        residual = correct(refiner, features(plain_roi, base_roi, auxiliary_roi, prior_weight), device=device)
        box, local_affine = bounds(mask.shape, roi_affine, base.shape, base.affine)
        native_hu = np.asanyarray(base.dataobj)
        native_hu[box] = patch_change(native_hu[box], local_affine, residual, roi_affine, gain)
    write_native_nifti(destination, base)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_name(path):
    name = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.name[:-4]
    return name.removesuffix("_plain_0000") + "_enhance.nii.gz"


def input_identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def drop_file_cache(path):
    """Release this worker's large NIfTI page-cache footprint after each case."""
    try:
        with Path(path).open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def validate_output(source, destination, hashes, allow_missing_record=False):
    record_path = destination.with_name(destination.name + ".json")
    if not destination.is_file():
        return False
    source_id = input_identity(source)
    output_sha = sha256_file(destination)
    try:
        image = nib.load(str(destination), mmap=True)
        source_image = nib.load(str(source), mmap=True)
        valid_geometry = (image.shape == source_image.shape and
                          np.allclose(image.affine, source_image.affine, atol=1e-5, rtol=0))
        values = np.asanyarray(image.dataobj)
        valid_values = (image.get_data_dtype() == np.dtype(np.int16) and
                        np.isfinite(values).all() and values.ndim == 3)
        if not valid_geometry or not valid_values:
            return False
        record = {
            "status": "COMPLETE", "source": source_id, "weights_sha256": hashes,
            "recipe": RECIPE, "precision": "bf16", "channels_last_3d": True,
            "compact_batch_size": 96, "native_reconstruction_batch_size": 24,
            "shape_xyz": list(image.shape), "affine": image.affine.tolist(),
            "qform_code": int(image.header["qform_code"]),
            "sform_code": int(image.header["sform_code"]),
            "dtype": str(image.get_data_dtype()), "hu_min": float(values.min()),
            "hu_max": float(values.max()), "output_sha256": output_sha,
        }
        if record_path.is_file():
            saved = json.loads(record_path.read_text(encoding="utf-8"))
            return saved == record
        if allow_missing_record:
            temporary = record_path.with_name(f".{record_path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(record_path)
            return True
        return False
    except (OSError, ValueError, KeyError, nib.filebasedimages.ImageFileError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--v2-weight", type=Path, required=True)
    parser.add_argument("--v4-weight", type=Path, required=True)
    parser.add_argument("--v5-weight", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="CUDA device such as cuda:0 or cuda:1")
    parser.add_argument("--totalseg-python", default=sys.executable, help="Python in the optional separate TotalSegmentator environment")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("--device must name an available CUDA device, such as cuda:0")
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if not args.input_dir.is_dir() or args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Use an existing input directory and a separate output directory")
    sources = sorted(path for path in args.input_dir.iterdir()
                     if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    names = [output_name(path) for path in sources]
    if not sources or len(set(names)) != len(names):
        parser.error("Use at least one NCCT NIfTI and unique output names")

    torch.cuda.set_device(device)
    setup_cuda(SEED, device=device)
    v2 = load_v2(args.v2_weight, device=device)
    v4 = load_v4(args.v4_weight, device=device)
    state = load_checkpoint(args.v5_weight)
    if state["recipe"] != RECIPE:
        raise ValueError(f"Unsupported V5 recipe: {state['recipe']}")
    refiner = Refiner().to(device, memory_format=torch.channels_last_3d).eval()
    refiner.load_state_dict(state["model"])
    gain = float(state["gain"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    weight_hashes = {"v2": sha256_file(args.v2_weight), "v4": sha256_file(args.v4_weight),
                     "v5_refiner": sha256_file(args.v5_weight)}
    for source, name in zip(sources[args.shard::args.shards], names[args.shard::args.shards]):
        destination = args.output_dir / name
        if validate_output(source, destination, weight_hashes, allow_missing_record=True):
            print(f"Verified existing {destination}", flush=True)
            continue
        synthesize_case(source, destination, v2, v4, refiner, gain, device, args.totalseg_python)
        if not validate_output(source, destination, weight_hashes, allow_missing_record=True):
            raise RuntimeError(f"Output did not pass geometry, HU, and provenance validation: {destination}")
        drop_file_cache(source)
        drop_file_cache(destination)
        print(f"Saved and verified {destination}", flush=True)


if __name__ == "__main__":
    main()
