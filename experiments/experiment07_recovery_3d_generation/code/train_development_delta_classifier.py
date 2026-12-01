"""Train matched NCCT+sCTA DeltaFusion on train158 and select on val40."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiment import CACHE, OFFICIAL_FLEXICT, RUNS, dev_cases, save_checkpoint, sha256, write_json
from flexict_cv import autocast_context, classification_metrics
from train_classifier import FusionDataset, model_for


def run(device: torch.device, epochs: int, batch_size: int, workers: int, seed: int,
        cache_name: str, output_dir: Path | None = None) -> Path:
    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    cache = CACHE / cache_name
    scta = cache / "classifier"
    metadata_path = scta / "metadata.json"
    ncct_cache = CACHE / "classifier_ncct"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"matched generator cache is incomplete: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "COMPLETE" or set(metadata.get("ids", [])) != set(cases):
        raise RuntimeError("generator cache does not cover exactly the audited development cohort")

    train_data = FusionDataset(ncct_cache, scta, train_ids, cases, True, seed)
    val_data = FusionDataset(ncct_cache, scta, val_ids, cases, False, seed + 10000)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers,
                              pin_memory=device.type == "cuda", persistent_workers=workers > 0,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_data, batch_size=max(1, batch_size * 2), shuffle=False, num_workers=workers,
                            pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_for("fusion").to(device)
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": 8e-6},
         {"params": list(model.head.parameters()) + list(model.delta_projection.parameters()) + list(model.delta_gate.parameters()),
          "lr": 2e-4}],
        weight_decay=0.05,
    )
    output = output_dir or RUNS / "G0_restore" / "delta_fusion"
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "status": "RUNNING", "method": "FlexiCT-3D matched NCCT+sCTA DeltaFusion",
        "train_n": len(train_ids), "val_n": len(val_ids), "epochs": epochs,
        "batch_size": batch_size, "workers": workers, "seed": seed,
        "device": str(device), "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pretrained_checkpoint": str(OFFICIAL_FLEXICT),
        "pretrained_sha256": sha256(OFFICIAL_FLEXICT),
        "generator_cache": str(scta), "generator_cache_metadata_sha256": sha256(metadata_path),
        "ncct_cache_metadata_sha256": sha256(ncct_cache / "metadata.json"),
        "delta_definition": "clip((scta_raw_hu - ncct_raw_hu) / 2000, -2, 2)",
        "selection": "minimum validation BCE on fixed val40, threshold 0.5 metrics reported",
    }
    write_json(output / "config.json", config)
    best_bce = float("inf")
    best_path = output / "classifier_best.pt"
    latest_path = output / "latest.pt"
    history = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        train_data.seed = seed + epoch * 100003
        model.train()
        train_losses = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for ncct, scta_batch, delta, labels in train_loader:
            ncct = ncct.to(device, non_blocking=True)
            scta_batch = scta_batch.to(device, non_blocking=True)
            delta = delta.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                logits = model(ncct, scta_batch, delta)
            loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().float().cpu()))

        model.eval()
        probabilities, labels_all, val_losses = [], [], []
        with torch.inference_mode():
            for ncct, scta_batch, delta, labels in val_loader:
                ncct = ncct.to(device, non_blocking=True)
                scta_batch = scta_batch.to(device, non_blocking=True)
                delta = delta.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast_context(device):
                    logits = model(ncct, scta_batch, delta)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
                val_losses.append(float(loss.cpu()))
                probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
                labels_all.extend(labels.cpu().numpy().tolist())
        val_bce = float(np.mean(val_losses))
        labels_array = np.asarray(labels_all, dtype=np.int64)
        probabilities_array = np.asarray(probabilities, dtype=np.float64)
        record = {
            "epoch": epoch, "train_bce": float(np.mean(train_losses)), "val_bce": val_bce,
            "val_metrics": classification_metrics(labels_array, probabilities_array, 0.5),
            "val_auroc": float(roc_auc_score(labels_array, probabilities_array)),
            "val_auprc": float(average_precision_score(labels_array, probabilities_array)),
            "seconds": time.monotonic() - started,
            "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
        }
        history.append(record)
        with (output / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        state = {"epoch": epoch, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                 "optimizer": optimizer.state_dict(), "config": config}
        save_checkpoint(latest_path, state)
        if val_bce < best_bce:
            best_bce = val_bce
            save_checkpoint(best_path, state)
            write_json(output / "best_metrics.json", record)
            write_json(output / "best_checkpoint.json", {"epoch": epoch, "sha256": sha256(best_path)})
        print(json.dumps(record, ensure_ascii=False), flush=True)

    result = {**config, "status": "COMPLETE", "completed_epochs": epochs,
              "training_seconds": time.monotonic() - started,
              "best_epoch": json.loads((output / "best_checkpoint.json").read_text())["epoch"],
              "checkpoint": str(best_path), "checkpoint_sha256": sha256(best_path),
              "epochs_log": history}
    write_json(output / "training.json", result)
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=704)
    parser.add_argument("--cache-name", default="E07_P0_ctagan")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(torch.device(args.device), args.epochs, args.batch_size, args.workers,
        args.seed, args.cache_name, args.output_dir)


if __name__ == "__main__":
    main()
