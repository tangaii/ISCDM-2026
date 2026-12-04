"""Matched 15-epoch continuation experiments from the E08 G3-A refiner."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from common import E07, G1, REFINERS, ROOT, STOP_TRAIN_AT, Stop, amp, atomic_json
from common import cases, drop_cache, read_json, torch_runtime
from ctagan_core import sha256
from g4_refinement import AortaResidualRefiner, PATCH_DHW, refinement_losses
from g4_refinement import predict_volume as refine_volume, sample_patch
from metrics_chunked import generation_metrics_roi_chunked
import numpy as np
import torch

PAIR_CACHE = E07 / "runs/G2_madunet/cache"
COARSE_CACHE = E07 / "runs/G4_aorta_refinement/coarse_cache"
PRIOR_CACHE = E07 / "runs/G4_aorta_refinement/aorta_prior_cache"
VALIDATION_ROI = E07 / "runs/G0_recovery/aorta_roi_cache"
SEED = 9909
TOTAL_EPOCHS = 15
STEPS_PER_EPOCH = 316
TOTAL_STEPS = STEPS_PER_EPOCH * TOTAL_EPOCHS


def bounds_for(shape, center):
    starts = [max(0, min(n - k, i - k // 2)) for n, k, i in zip(shape, PATCH_DHW, center)]
    return tuple(slice(start, min(length, start + patch))
                 for length, start, patch in zip(shape, starts, PATCH_DHW))


def padded_patch(pair, coarse, prior, bounds):
    arrays = [np.asarray(array[bounds], dtype=np.float32) for array in (pair[0], pair[1], coarse, prior)]
    padding = tuple((0, wanted - size) for wanted, size in zip(PATCH_DHW, arrays[0].shape))
    if any(after for _, after in padding):
        arrays = [np.pad(array, padding, mode="edge") for array in arrays[:3]] + [np.pad(arrays[3], padding)]
    return arrays


def sample_hard_roi_patch(pair, coarse, prior, rng):
    foreground = np.argwhere(prior > 0.25)
    if not len(foreground):
        return sample_patch(pair, coarse, rng, prior)
    candidates = []
    for _ in range(24):
        center = tuple(int(v) for v in foreground[int(rng.integers(len(foreground)))])
        bounds = bounds_for(prior.shape, center)
        mask = np.asarray(prior[bounds], dtype=np.float32)
        weight = float(mask.sum())
        if weight < 16.0:
            continue
        error = np.abs(np.asarray(pair[1][bounds], dtype=np.float32)
                       - np.asarray(coarse[bounds], dtype=np.float32))
        candidates.append((float((error * mask).sum() / weight), bounds))
    if len(candidates) < 4:
        center = tuple(int(v) for v in foreground[int(rng.integers(len(foreground)))])
        return padded_patch(pair, coarse, prior, bounds_for(prior.shape, center))
    candidates.sort(key=lambda value: value[0])
    difficult = candidates[(len(candidates) * 3) // 4:]
    _, bounds = difficult[int(rng.integers(len(difficult)))]
    return padded_patch(pair, coarse, prior, bounds)


def sample_patch_g2c(pair, coarse, prior, rng):
    shape = prior.shape
    center = tuple(int(rng.integers(size)) for size in shape)
    if rng.random() < 0.5:
        foreground = np.argwhere(prior > 0.25)
        if len(foreground):
            if rng.random() < 0.5:
                return sample_hard_roi_patch(pair, coarse, prior, rng)
            center = tuple(int(v) for v in foreground[int(rng.integers(len(foreground)))])
    elif rng.random() < 0.5:
        candidates = [tuple(int(rng.integers(size)) for size in shape) for _ in range(24)]
        center = max(candidates, key=lambda point: abs(float(pair[1][point]) - float(pair[0][point])))
    return padded_patch(pair, coarse, prior, bounds_for(shape, center))


def roi_loss(prediction, target, prior):
    weight = prior.float().clamp(0, 1)
    denominator = weight.sum()
    if float(denominator.detach()) <= 1e-6:
        return prediction.new_zeros(())
    return (weight * (prediction.float() - target.float()).abs()).sum() / denominator


def save(path, payload):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    drop_cache(path)


def validate(model, device):
    rows = []
    model.eval()
    with torch.inference_mode():
        for row in cases("val"):
            key = row["id"] + ".npy"
            paths = (PAIR_CACHE / "val" / key, COARSE_CACHE / "val" / key,
                     VALIDATION_ROI / "val" / key)
            pair, coarse, roi = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
            prediction = refine_volume(model, pair[0], coarse, device)
            target = np.asarray(pair[1], dtype=np.float32)
            mask = np.asarray(roi) > 0.5
            if not mask.any():
                raise ValueError(f"empty fixed validation ROI for {row['id']}")
            rows.append(float(np.abs(target[mask] - prediction[mask]).mean() * 4000.0))
            del pair, coarse, roi, prediction, target, mask
            for path in paths:
                drop_cache(path)
    return {"val40_roi_mae_hu": float(np.mean(rows)), "n": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("A", "B", "C"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=TOTAL_EPOCHS)
    args = parser.parse_args()
    if args.epochs != TOTAL_EPOCHS:
        raise ValueError("formal E09 refiner groups require all 15 epochs")
    torch_runtime()
    device = torch.device(args.device)
    group = f"G2-{args.variant}"
    output = ROOT / "runs/G2_generator_refinement" / group
    output.mkdir(parents=True, exist_ok=True)
    train = cases("train")
    prior_manifest = read_json(PRIOR_CACHE / "train/complete.json")
    if (prior_manifest["status"] != "COMPLETE" or prior_manifest["reference_only"] is not False or
            {row["case_id"] for row in prior_manifest["cases"]} != {row["id"] for row in train}):
        raise ValueError("NCCT-derived soft-prior manifest differs from Train158")
    initial_path = REFINERS["G3-A"]
    initial = torch.load(initial_path, map_location="cpu", weights_only=False)
    initial_epoch, initial_steps = int(initial["epoch"]), int(initial["steps"])
    if initial["signature"]["generator_checkpoint_sha256"] != sha256(G1):
        raise ValueError("initial G3-A refiner and fixed CTA-GAN lineage differ")
    signature = {
        "group": group, "train_ids": [row["id"] for row in train], "init": str(initial_path),
        "init_sha256": sha256(initial_path), "init_best_epoch": initial_epoch,
        "init_cumulative_steps": initial_steps, "generator_sha256": sha256(G1),
        "patch_dhw": list(PATCH_DHW), "patches_per_patient_epoch": 2,
        "epochs": args.epochs, "additional_steps": TOTAL_STEPS, "batch_size": 1,
        "optimizer": "AdamW", "lr_initial": 5e-5, "lr_schedule": "cosine over 4740 updates",
        "weight_decay": 1e-4, "gradient_clip": 1.0, "precision": "bf16 autocast when supported",
        "sample_seed": SEED, "augmentation_seed": SEED + 100000,
        "sampling": "E07 matched sampler" if args.variant in ("A", "B") else
                    "50% ROI split equally between random and coarse-error hard patches; 25% enhancement-change candidates; 25% random",
        "objective": "E07 G4-B objective" if args.variant in ("A", "C") else
                     "E07 G4-B objective + 0.15 * normalized independent soft-ROI L1",
        "extra_roi_weight": 0.15 if args.variant == "B" else 0.0,
        "pair_cache": str(PAIR_CACHE), "prior_cache": str(PRIOR_CACHE),
    }
    atomic_json(output / "config.json", signature)
    model = AortaResidualRefiner().to(device)
    model.load_state_dict(initial["model"], strict=True)
    del initial
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    stop = Stop(STOP_TRAIN_AT)
    started = time.monotonic()
    val0 = validate(model, device)
    best = {"epoch": 0, "steps": 0, "metrics": val0}
    save(output / "best.pt", {"signature": signature, "model": model.state_dict(),
                               "epoch": 0, "steps": 0, "evaluation": val0})
    history = [{"epoch": 0, "steps": 0, "metrics": val0}]
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(SEED + epoch).permutation(len(train))
        losses = []
        for index, row_index in enumerate(order):
            row = train[row_index]
            key = row["id"] + ".npy"
            paths = (PAIR_CACHE / "train" / key, COARSE_CACHE / "train" / key,
                     PRIOR_CACHE / "train" / key)
            pair, coarse, prior = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
            if pair.shape[1:] != coarse.shape or prior.shape != coarse.shape:
                raise ValueError(f"unaligned training arrays for {row['id']}")
            for patch_number in range(2):
                if stop:
                    save(output / "latest.pt", {"signature": signature, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "epoch": epoch, "next_position": index * 2 + patch_number,
                        "steps": step, "history": history, "status": "PARTIAL"})
                    atomic_json(output / "training.json", {"status": "PARTIAL", "steps": step,
                        "epochs_completed": epoch - 1, "seconds": time.monotonic() - started})
                    return
                sample_rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch, index, patch_number]))
                augment_rng = np.random.default_rng(np.random.SeedSequence([SEED + 100000, epoch, index, patch_number]))
                if args.variant == "C":
                    patch = sample_patch_g2c(pair, coarse, prior, sample_rng)
                else:
                    patch = sample_patch(pair, coarse, sample_rng, prior)
                flips = tuple(axis for axis in range(3) if augment_rng.random() < 0.5)
                arrays = [np.ascontiguousarray(np.flip(value, flips)) for value in patch]
                n, target, c, m = [torch.from_numpy(value)[None, None].to(device) for value in arrays]
                progress = (step + 1) / TOTAL_STEPS
                lr = 5e-5 * 0.5 * (1.0 + np.cos(np.pi * progress))
                for group_params in optimizer.param_groups:
                    group_params["lr"] = float(lr)
                optimizer.zero_grad(set_to_none=True)
                with amp(device):
                    prediction = model(n, c)
                original_loss, _ = refinement_losses(prediction, target, n, m)
                loss = original_loss + 0.15 * roi_loss(prediction, target, m) if args.variant == "B" else original_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                losses.append(float(loss.detach()))
            del pair, coarse, prior
            for path in paths:
                drop_cache(path)
        if epoch in (5, 10, 15):
            metrics = validate(model, device)
            record = {"epoch": epoch, "steps": step, "metrics": metrics,
                      "mean_loss": float(np.mean(losses)), "lr_next": 5e-5 * 0.5 *
                      (1.0 + np.cos(np.pi * step / TOTAL_STEPS))}
            history.append(record)
            if metrics["val40_roi_mae_hu"] < best["metrics"]["val40_roi_mae_hu"]:
                best = {"epoch": epoch, "steps": step, "metrics": metrics}
                save(output / "best.pt", {"signature": signature, "model": model.state_dict(),
                                           "epoch": epoch, "steps": step, "evaluation": metrics})
            atomic_json(output / "progress.json", {"status": "TRAINING", **record,
                "best": best, "seconds": time.monotonic() - started,
                "ppu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30})
            print({"group": group, "epoch": epoch, "steps": step, "val": metrics,
                   "best": best["epoch"], "seconds": time.monotonic() - started}, flush=True)
        save(output / "latest.pt", {"signature": signature, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "next_position": 0,
            "steps": step, "history": history, "best": best, "status": "RUNNING"})
    summary = {"status": "COMPLETE", "group": group, "train_n": len(train),
        "epochs": args.epochs, "steps": step, "best": best, "history": history,
        "seconds": time.monotonic() - started,
        "ppu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
    atomic_json(output / "training.json", summary)


if __name__ == "__main__":
    main()
