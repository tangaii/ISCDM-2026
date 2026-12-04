"""Evaluate selected E08 end-to-end checkpoints on old-Test200, one at a time."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from common import G1, REFINERS, atomic_json, torch_runtime, write_csv
from ctagan_core import sha256
from prepare_classifier import lineage
from train_classifier import calculate, predict, samples
from delta_fusion import load_local
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidate", action="append", nargs=3,
                        metavar=("NAME", "VARIANT", "CHECKPOINT"), required=True)
    args = parser.parse_args()
    if len(args.candidate) > 4:
        parser.error("evaluate at most four classifiers in one pass")
    torch_runtime()
    device = torch.device(args.device)
    for name, variant, checkpoint_arg in args.candidate:
        checkpoint = Path(checkpoint_arg).resolve()
        refiner = REFINERS[variant]
        signature = lineage(variant, sha256(G1),
                            sha256(refiner) if refiner else None)
        model, _ = load_local(checkpoint, device, signature)
        started = time.monotonic()
        rows = predict(model, samples("test", variant, signature), device)
        destination = checkpoint.parent
        write_csv(destination / "test_predictions.csv", rows)
        metrics = calculate(rows)
        atomic_json(destination / "test_metrics.json", {
            "status": "COMPLETE", "evaluation_role": "permitted old-Test200 development tuning",
            "variant": variant, "checkpoint": str(checkpoint), "lineage": signature,
            "seconds": time.monotonic() - started, "metrics": metrics})
        print({"candidate": name, "variant": variant, "seconds": time.monotonic() - started,
               "metrics": metrics}, flush=True)
        del model, rows
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
