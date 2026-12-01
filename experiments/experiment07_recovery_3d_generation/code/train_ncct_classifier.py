"""Train the NCCT-only FlexiCT baseline on the fixed development split."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiment import CACHE, RUNS, dev_cases, save_checkpoint, sha256, write_json
from flexict_cv import autocast_context, classification_metrics
from scta_classify import SctaClassifier, build_backbone
from train_classifier import ArrayDataset


def run(device: torch.device, epochs: int, batch_size: int, workers: int, seed: int) -> Path:
    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    cache = CACHE / "classifier_ncct"
    if not (cache / "metadata.json").is_file():
        raise FileNotFoundError(f"NCCT classifier cache is incomplete: {cache / 'metadata.json'}")

    train_data = ArrayDataset(cache, train_ids, cases, True, seed)
    val_data = ArrayDataset(cache, val_ids, cases, False, seed + 1)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_data, batch_size=max(1, batch_size * 2), shuffle=False, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(seed)
    model = SctaClassifier(build_backbone()).to(device)
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": 8e-6},
         {"params": model.head.parameters(), "lr": 2e-4}],
        weight_decay=0.05,
    )
    out = RUNS / "G0_restore" / "ncct_classifier"
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "status": "RUNNING", "method": "FlexiCT-3D NCCT-only", "train_n": len(train_ids),
        "val_n": len(val_ids), "epochs": epochs, "batch_size": batch_size,
        "workers": workers, "seed": seed, "device": str(device),
        "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pretrained_checkpoint": str(build_backbone.__globals__["OFFICIAL_CHECKPOINT"]),
        "pretrained_sha256": sha256(build_backbone.__globals__["OFFICIAL_CHECKPOINT"]),
        "cache_metadata_sha256": sha256(cache / "metadata.json"),
        "selection": "minimum validation BCE, validation split fixed at 40 cases",
    }
    write_json(out / "config.json", config)
    started = time.monotonic()
    best_bce = float("inf")
    best_path = out / "classifier_best.pt"
    latest_path = out / "latest.pt"
    history = []
    for epoch in range(1, epochs + 1):
        train_data.seed = seed + epoch * 100003
        model.train()
        train_losses = []
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                logits = model(inputs)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().float().cpu()))

        model.eval()
        probabilities, labels_all, val_losses = [], [], []
        with torch.inference_mode():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast_context(device):
                    logits = model(inputs)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
                val_losses.append(float(loss.cpu()))
                probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
                labels_all.extend(labels.cpu().numpy().tolist())
        val_bce = float(np.mean(val_losses))
        record = {
            "epoch": epoch, "train_bce": float(np.mean(train_losses)),
            "val_bce": val_bce,
            "val_metrics": classification_metrics(np.asarray(labels_all, dtype=np.int64), np.asarray(probabilities), 0.5),
            "seconds": time.monotonic() - started,
        }
        history.append(record)
        with (out / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        state = {
            "epoch": epoch, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer": optimizer.state_dict(), "config": config,
        }
        save_checkpoint(latest_path, state)
        if val_bce < best_bce:
            best_bce = val_bce
            save_checkpoint(best_path, state)
            write_json(out / "best_metrics.json", record)
            write_json(out / "best_checkpoint.json", {"epoch": epoch, "sha256": sha256(best_path)})
        print(json.dumps(record, ensure_ascii=False), flush=True)
    final = {
        **config, "status": "COMPLETE", "completed_epochs": epochs,
        "training_seconds": time.monotonic() - started,
        "best_epoch": json.loads((out / "best_checkpoint.json").read_text())["epoch"],
        "checkpoint": str(best_path), "checkpoint_sha256": sha256(best_path),
        "epochs_log": history,
    }
    write_json(out / "training.json", final)
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=703)
    args = parser.parse_args()
    run(torch.device(args.device), args.epochs, args.batch_size, args.workers, args.seed)


if __name__ == "__main__":
    main()
