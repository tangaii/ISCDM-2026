"""Generate the frozen V4 blend once per patient, then immediately evaluate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import monotonic, time

import nibabel as nib
import torch

from evaluate_native import (ROOT, VENDOR, aggregate, cached_case, drop_file_cache,
                             finish_case, manifest, native_check, reference, score, sha256)

sys.path.insert(0, str(ROOT / "code/v5"))
from aorta_v5 import native_from_checkpoint
from cta_data import SEED, axial_indices, compact_volume, load_volume
from robust_cta import FORMAT, PRECISION
from structure_cta import load_generator_weight
from train_cta import setup_cuda

WEIGHT = VENDOR / "runs/cta_structure_v4/generator_blend.pt"
WEIGHT_SHA = "a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233"
CANDIDATE = "G1-B"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    directory = ROOT / "results/G1_V4" / args.split
    if args.aggregate:
        aggregate("V4 frozen native", args.split, directory, [CANDIDATE])
        return
    weight_sha = sha256(WEIGHT)
    if weight_sha != WEIGHT_SHA or not 0 <= args.shard < args.shards:
        raise ValueError("V4 identity or shard parameters differ")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    setup_cuda(SEED, device=device)
    model = load_generator_weight(WEIGHT, device=device)
    signature = {"v4": weight_sha, "batch": 96, "reconstruction_batch": 24, "precision": PRECISION,
                 "proxy_full": True, "proxy_4mm": True}
    rows = manifest(args.split)[args.shard::args.shards]
    for i, row in enumerate(rows, 1):
        if time() >= 1796389200:
            raise TimeoutError("experiment 10 deadline")
        source_path = Path(row["source_ncct"])
        path, identity, cached = cached_case(directory, row, signature, ())
        if cached is not None:
            continue
        started = monotonic()
        source = nib.load(str(source_path), mmap=True)
        native, header = load_volume(source_path)
        compact = compact_volume(native, axial_indices(header, len(native)))
        prediction = native_from_checkpoint(model, PRECISION, FORMAT, native, header, compact,
                                            device=device, canonical=False)
        native_check(source, prediction)
        del native, compact
        context = reference(row, source, full=True, expand=True)
        scores = score(nib.as_closest_canonical(prediction), context)
        finish_case(path, identity, row, {CANDIDATE: scores}, started)
        drop_file_cache(source_path)
        del prediction, context
        print(json.dumps({"case": row["id"], "index": i, "n": len(rows), "seconds": monotonic() - started}),
              flush=True)


if __name__ == "__main__":
    main()
