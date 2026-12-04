"""Evaluate an existing E09 classifier directly on the V5 cache as G2-B."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from common import G1, REFINERS, atomic_json, torch_runtime, write_csv
from classification_metrics import metrics
from delta_fusion import DeltaFusionClassifier
from train_classifier import predict, samples
from prepare_classifier import lineage
from ctagan_core import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch_runtime()
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DeltaFusionClassifier(pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    # The cache is intentionally V5 while the checkpoint retains its E09
    # lineage.  This entry point is the explicitly labelled cross-lineage
    # transfer control and therefore skips the production lineage gate.
    v5_signature = lineage("V5", sha256(G1), sha256(REFINERS["V5"]))
    data = samples(args.split, "V5", v5_signature)
    rows = predict(model, data, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / f"{args.split}_predictions.csv", rows)
    atomic_json(args.output_dir / f"{args.split}_metrics.json", {
        "status": "COMPLETE", "group": "G2-B", "split": args.split,
        "checkpoint": str(args.checkpoint), "checkpoint_lineage": state["signature"]["lineage"],
        "input_lineage": "V5", "metrics": metrics([x["label"] for x in rows], [x["probability"] for x in rows])
    })


if __name__ == "__main__":
    main()
