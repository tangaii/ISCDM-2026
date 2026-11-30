"""Train the frozen-protocol final FlexiCT classifier on all eligible development cases."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiment import CACHE, RUNS, dev_cases, save_checkpoint, sha256, write_json
from flexict_cv import autocast_context
from train_classifier import FusionDataset, ArrayDataset, model_for


def train(mode: str, device: torch.device, epochs: int, batch_size: int, workers: int, seed: int) -> Path:
    cases = dev_cases()
    ids = sorted(cases)
    cache = CACHE / "G5_final_external"
    scta = cache / "classifier"
    ncct = CACHE / "classifier_ncct"
    metadata = scta / "metadata.json"
    if not metadata.is_file():
        raise RuntimeError(f"missing frozen generator cache {metadata}")
    if mode == "scta":
        dataset = ArrayDataset(scta, ids, cases, True, seed)
    else:
        dataset = FusionDataset(ncct, scta, ids, cases, True, seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
                        generator=torch.Generator().manual_seed(seed))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(seed)
    model = model_for(mode).to(device)
    extra = []
    if mode == "fusion":
        extra.extend(model.delta_projection.parameters())
        extra.extend(model.delta_gate.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": 8e-6},
         {"params": list(model.head.parameters()) + extra, "lr": 2e-4}],
        weight_decay=0.05,
    )
    output = RUNS / "G5_final_external" / f"classifier_{mode}"
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = []
    for epoch in range(1, epochs + 1):
        dataset.seed = seed + epoch * 100003
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if mode == "scta":
                x, y = batch
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast_context(device):
                    logits = model(x)
            else:
                x, z, delta, y = (value.to(device, non_blocking=True) for value in batch)
                with autocast_context(device):
                    logits = model(x, z, delta)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().float().cpu()))
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.monotonic() - started}
        rows.append(row)
        with (output / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps({"mode": mode, **row}), flush=True)
    checkpoint = output / "final.pt"
    save_checkpoint(checkpoint, {
        "epoch": epochs,
        "model": model.state_dict(),
        "mode": mode,
        "ids": ids,
        "cache_metadata_sha256": sha256(metadata),
        "training_seconds": time.monotonic() - started,
    })
    write_json(output / "training.json", {
        "status": "COMPLETE", "mode": mode, "epochs": epochs, "batch_size": batch_size,
        "workers": workers, "seed": seed, "n": len(ids), "ids": ids,
        "physical_ppu": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        "training_seconds": time.monotonic() - started, "checkpoint_sha256": sha256(checkpoint),
        "cache_metadata_sha256": sha256(metadata), "epochs_log": rows,
    })
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("scta", "fusion"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=503)
    args = parser.parse_args()
    train(args.mode, torch.device(args.device), args.epochs, args.batch_size, args.workers, args.seed)


if __name__ == "__main__":
    main()
