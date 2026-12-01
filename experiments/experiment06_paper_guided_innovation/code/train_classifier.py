"""Fold-isolated FlexiCT training with synchronized delta augmentation."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiment import CACHE, E03, PROTOCOL, RUNS, dev_cases, folds, read_json, save_checkpoint, sha256, write_json
from flexict_cv import autocast_context, classification_metrics
from scta_classify import SctaClassifier, build_backbone


class DeltaFusionClassifier(torch.nn.Module):
    """FlexiCT shared encoder with a gated pooled enhancement-delta branch."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.delta_pool = torch.nn.AdaptiveAvgPool3d((4, 4, 4))
        self.delta_projection = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Dropout(0.15))
        self.delta_gate = torch.nn.Sequential(torch.nn.Linear(1728, 64), torch.nn.Sigmoid())
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(1792), torch.nn.Linear(1792, 256), torch.nn.GELU(), torch.nn.Dropout(0.35), torch.nn.Linear(256, 1))

    def forward(self, ncct, scta, delta):
        ncct_features = self.backbone(ncct)["cls_token"]
        scta_features = self.backbone(scta)["cls_token"]
        base = torch.cat((ncct_features, scta_features), dim=1)
        pooled_delta = self.delta_pool(delta).flatten(1)
        residual = self.delta_projection(pooled_delta) * self.delta_gate(base)
        return self.head(torch.cat((base, residual), dim=1)).squeeze(1)


class NcctClassifier(SctaClassifier):
    """Same FlexiCT head used by the matched NCCT-only control."""


def domain_augment(volumes, generator):
    """Apply synchronized acquisition perturbations to already resampled volumes."""
    transformed = list(volumes)
    if torch.rand((), generator=generator) < 0.35:
        # Simulate thicker axial acquisition with anti-aliasing before returning
        # to the classifier's fixed physical grid.
        factor = 0.70 if torch.rand((), generator=generator) < 0.5 else 1.35
        depth = transformed[0].shape[0]
        target_depth = max(8, int(round(depth * factor)))
        resampled = []
        for volume in transformed:
            work = volume[None, None]
            if target_depth < depth:
                work = F.avg_pool3d(work, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
            work = F.interpolate(work, size=(target_depth, volume.shape[1], volume.shape[2]), mode="trilinear", align_corners=False)
            work = F.interpolate(work, size=(depth, volume.shape[1], volume.shape[2]), mode="trilinear", align_corners=False)
            resampled.append(work[0, 0])
        transformed = resampled
    if torch.rand((), generator=generator) < 0.35:
        transformed = [F.avg_pool3d(volume[None, None], kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0] for volume in transformed]
    if torch.rand((), generator=generator) < 0.60:
        gain = 1.0 + (torch.rand((), generator=generator) - 0.5) * 0.20
        offset = (torch.rand((), generator=generator) - 0.5) * 0.16
        transformed = [(volume * gain + offset).clamp(-4.0, 4.0) for volume in transformed]
    if torch.rand((), generator=generator) < 0.45:
        noise_scale = 0.015 + float(torch.rand((), generator=generator)) * 0.025
        # Acquisition noise is shared between paired modalities so their
        # difference remains physically coherent after augmentation.
        noise = torch.randn(transformed[0].shape, generator=generator) * noise_scale
        transformed = [volume + noise for volume in transformed]
    return transformed


class ArrayDataset(Dataset):
    def __init__(self, path, ids, cases, augment, seed):
        self.path = path
        self.ids = ids
        self.cases = cases
        self.labels = np.asarray([cases[i]["label"] for i in ids], dtype=np.float32)
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        values = np.load(self.path / (self.ids[index] + ".npy"), mmap_mode="r")
        # cache layout [norm, raw] and only normalized values enter the network
        scta = torch.from_numpy(np.array(values[0], dtype=np.float32, order="C", copy=True))
        label = torch.tensor(self.labels[index])
        if self.path.name == "classifier":
            # no-op branch reserves a clear layout contract
            pass
        if self.augment:
            generator = torch.Generator().manual_seed(self.seed + index)
            if torch.rand((), generator=generator) < 0.5:
                scta = scta.flip(-1)
            if torch.rand((), generator=generator) < 0.5:
                scta = scta.flip(-2)
            scta = domain_augment([scta], generator)[0]
        return scta.unsqueeze(0), label


class FusionDataset(Dataset):
    def __init__(self, ncct, scta, ids, cases, augment, seed):
        self.ncct, self.scta, self.ids, self.cases = ncct, scta, ids, cases
        self.augment, self.seed = augment, seed

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        ncct_views = np.load(self.ncct / (self.ids[index] + ".npy"), mmap_mode="r")
        scta_views = np.load(self.scta / (self.ids[index] + ".npy"), mmap_mode="r")
        a = torch.from_numpy(np.array(ncct_views[0], dtype=np.float32, order="C", copy=True))
        b = torch.from_numpy(np.array(scta_views[0], dtype=np.float32, order="C", copy=True))
        raw_delta = torch.from_numpy(np.array((scta_views[1].astype(np.float32) - ncct_views[1].astype(np.float32)) / 2000.0, dtype=np.float32, order="C", copy=True)).clamp(-2.0, 2.0)
        delta = raw_delta
        y = torch.tensor(float(self.cases[self.ids[index]]["label"]))
        if self.augment:
            generator = torch.Generator().manual_seed(self.seed + index)
            if torch.rand((), generator=generator) < 0.5:
                a, b, delta = a.flip(-1), b.flip(-1), delta.flip(-1)
            if torch.rand((), generator=generator) < 0.5:
                a, b, delta = a.flip(-2), b.flip(-2), delta.flip(-2)
            # Transform NCCT and sCTA together, then recompute delta from the
            # transformed pair.  This prevents a stale independently warped
            # delta from violating sCTA-NCCT consistency.
            a, b = domain_augment([a, b], generator)
            delta = ((b - a) * 0.5).clamp(-2.0, 2.0)
        return a.unsqueeze(0), b.unsqueeze(0), delta.unsqueeze(0), y


def model_for(mode):
    backbone = build_backbone()
    return SctaClassifier(backbone) if mode in {"scta", "ncct"} else DeltaFusionClassifier(backbone)


def predict(model, loader, mode, device):
    model.eval()
    values = []
    with torch.inference_mode():
        for batch in loader:
            if mode == "scta":
                scta, _ = batch
                logits = model(scta.to(device, non_blocking=True))
            elif mode == "ncct":
                ncct, _ = batch
                logits = model(ncct.to(device, non_blocking=True))
            else:
                ncct, scta, delta, _ = batch
                logits = model(ncct.to(device, non_blocking=True), scta.to(device, non_blocking=True), delta.to(device, non_blocking=True))
            values.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return np.asarray(values, dtype=np.float64)


def train_one(mode, fold_number, train_ids, held_ids, cases, device, epochs=20, seed=503, cache_name="G2_domain_flexict", out_root=None, batch_size=4, workers=2):
    cache = CACHE / cache_name / f"fold{fold_number}"
    scta = cache / "classifier"
    ncct = CACHE / "classifier_ncct"
    out = (out_root or RUNS / cache_name) / f"fold{fold_number}" / ("ncct_only" if mode == "ncct" else "scta_only" if mode == "scta" else "fusion")
    out.mkdir(parents=True, exist_ok=True)
    single_path = scta if mode == "scta" else ncct
    train_dataset = ArrayDataset(single_path, train_ids, cases, True, seed)
    held_dataset = ArrayDataset(single_path, held_ids, cases, False, seed + 10000) if mode in {"scta", "ncct"} else FusionDataset(ncct, scta, held_ids, cases, False, seed + 10000)
    train_dataset = train_dataset if mode in {"scta", "ncct"} else FusionDataset(ncct, scta, train_ids, cases, True, seed)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, persistent_workers=False, generator=torch.Generator().manual_seed(seed))
    held_loader = DataLoader(held_dataset, batch_size=max(2, batch_size), shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=False)
    model = model_for(mode).to(device)
    backbone_lr, head_lr = 8e-6, 2e-4
    extra_parameters = []
    if mode == "fusion":
        extra_parameters.extend(model.delta_projection.parameters())
        extra_parameters.extend(model.delta_gate.parameters())
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": backbone_lr}, {"params": list(model.head.parameters()) + extra_parameters, "lr": head_lr}], weight_decay=0.05)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    log_path = out / "train.jsonl"
    started = time.monotonic()
    peak_gib = 0.0
    best = None
    for epoch in range(1, epochs + 1):
        train_dataset.seed = seed + epoch * 100003
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if mode == "scta":
                x, y = batch
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast_context(device):
                    logits = model(x)
            elif mode == "ncct":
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
        epoch_peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        if epoch_peak is not None:
            peak_gib = max(peak_gib, epoch_peak)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.monotonic() - started,
               "peak_gib": epoch_peak, "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES")}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"{cache_name} fold={fold_number} mode={mode} epoch={epoch}/{epochs} loss={row['loss']:.6f}", flush=True)
    checkpoint = out / "final.pt"
    save_checkpoint(checkpoint, {"epoch": epochs, "model": model.state_dict(), "cache_metadata_sha256": sha256(cache / "classifier/metadata.json"), "train_ids": train_ids, "held_ids": held_ids, "mode": mode})
    probability = predict(model, held_loader, mode, device)
    labels = np.asarray([cases[i]["label"] for i in held_ids], dtype=np.int64)
    records = [{"id": i, "patient_group": cases[i]["patient_group"], "label": int(cases[i]["label"]), "equipment": cases[i]["equipment"], "spacing_z_nifti": cases[i]["plain"]["canonical_spacing_mm"][2], "probability": float(p)} for i, p in zip(held_ids, probability)]
    write_json(out / "metrics.json", {"status": "COMPLETE", "elapsed_seconds": time.monotonic() - started,
                                       "peak_gib": peak_gib if device.type == "cuda" else None,
                                       "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                       "metrics": classification_metrics(labels, probability), "checkpoint_sha256": sha256(checkpoint)})
    from experiment import write_csv
    write_csv(out / "test_predictions.csv", records)
    return out / "test_predictions.csv"


def run_fold(fold, mode, device, cache_name="G2_domain_flexict", out_root=None, epochs=20, batch_size=4, workers=2):
    cases = dev_cases()
    _, train_ids, held_ids = folds(cases)[fold - 1]
    cache = CACHE / cache_name / f"fold{fold}" / "classifier"
    if not (cache / "metadata.json").exists():
        raise RuntimeError(f"missing cache {cache}")
    return train_one(mode, fold, train_ids, held_ids, cases, device, epochs=epochs, cache_name=cache_name, out_root=out_root, batch_size=batch_size, workers=workers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    p.add_argument("--mode", choices=("ncct", "scta", "fusion"), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-name", default="G2_domain_flexict")
    p.add_argument("--out-root", type=Path)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    run_fold(args.fold, args.mode, torch.device(args.device), args.cache_name, args.out_root, args.epochs, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
