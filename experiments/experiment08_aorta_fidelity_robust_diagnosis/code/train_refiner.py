"""Matched E08 G3 continuation on inherited 2 mm caches."""
from __future__ import annotations

import argparse
import time

from common import E07, G1, G4, REFINERS, ROOT, Stop, STOP_TRAIN_AT, amp, atomic_json, cases
from common import drop_cache, read_json, torch_runtime
from ctagan_core import sha256, set_seed
from g4_refinement import AortaResidualRefiner, PATCH_DHW, refinement_losses, sample_patch
from g4_refinement import predict_volume as refine_volume
from metrics_chunked import generation_metrics_roi_chunked
import numpy as np
import torch


PAIR_CACHE = E07 / "runs/G2_madunet/cache"
COARSE_CACHE = G4 / "coarse_cache"
PRIOR_CACHE = G4 / "aorta_prior_cache"
VALIDATION_ROI = E07 / "runs/G0_recovery/aorta_roi_cache"
SEED = 703


def roi_patch(pair, coarse, prior, rng):
    center = None
    if rng.random() < 0.70:
        foreground = np.flatnonzero(prior > 0.25)
        if foreground.size:
            center = np.unravel_index(int(rng.choice(foreground)), prior.shape)
    if center is None:
        center = tuple(rng.integers(n) for n in prior.shape)
    starts = [max(0, min(n - k, i - k // 2)) for n, k, i in zip(prior.shape, PATCH_DHW, center)]
    bounds = tuple(slice(i, i + k) for i, k in zip(starts, PATCH_DHW))
    arrays = [array[bounds].astype(np.float32) for array in (pair[0], pair[1], coarse, prior)]
    pad = tuple((0, wanted - size) for wanted, size in zip(PATCH_DHW, arrays[0].shape))
    if any(end for _, end in pad):
        arrays = [np.pad(a, pad, mode="edge") for a in arrays[:3]] + [np.pad(arrays[3], pad)]
    return arrays


def roi_loss(prediction, target, ncct, prior):
    error = prediction.float() - target
    absolute = error.abs()
    prior = prior.clamp(0, 1)
    roi = (prior * absolute).sum() / prior.sum().clamp_min(1e-6)
    tissue = (ncct > 0.025) | (target > 0.025)
    enhanced = ((target - ncct).abs() * (4000 / 240)).clamp(0, 1) * tissue
    enhancement = (absolute * enhanced).sum() / enhanced.sum().clamp_min(1e-6)
    gradient = []
    for axis in (2, 3, 4):
        a = prior.narrow(axis, 0, prior.size(axis) - 1)
        b = prior.narrow(axis, 1, prior.size(axis) - 1)
        weight = (a + b) * 0.5
        diff = torch.diff(error, dim=axis).abs()
        gradient.append((diff * weight).sum() / (2.0 * weight.sum().clamp_min(1e-6)))
    return absolute.mean() + roi + 0.5 * enhancement + 0.2 * torch.stack(gradient).mean()


def checkpoint(path, payload):
    import os

    temporary = path.with_name("." + path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    drop_cache(path)


def validate(model, device, full, stop):
    rows = []
    for row in cases("val"):
        if stop:
            return None
        key = row["id"] + ".npy"
        paths = (PAIR_CACHE / "val" / key, COARSE_CACHE / "val" / key, VALIDATION_ROI / "val" / key)
        pair, coarse, roi = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
        pred = refine_volume(model, pair[0], coarse, device) * 4000 - 1000
        target = np.asarray(pair[1], dtype=np.float32) * 4000 - 1000
        if full:
            row_metrics = generation_metrics_roi_chunked(target, pred, roi, chunk_depth=24)
        else:
            mask = roi > 0.5
            row_metrics = {"roi_mae_hu": float(np.abs(target[mask] - pred[mask]).mean())}
        rows.append(row_metrics)
        del pair, coarse, roi, pred, target
        for path in paths:
            drop_cache(path)
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0] if not name.endswith(("count", "centres"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("A", "B"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    torch_runtime()
    set_seed(SEED)
    stop = Stop(STOP_TRAIN_AT)
    device = torch.device(args.device)
    out = ROOT / "runs/G3_roi_refinement" / args.variant
    out.mkdir(parents=True, exist_ok=True)
    train = cases("train")
    prior_manifest = read_json(PRIOR_CACHE / "train/complete.json")
    if (prior_manifest["status"] != "COMPLETE" or prior_manifest["reference_only"] is not False or
            {r["case_id"] for r in prior_manifest["cases"]} != {r["id"] for r in train}):
        raise ValueError("NCCT-derived prior manifest does not match Train158")
    signature = {"generator_checkpoint_sha256": sha256(G1),
                 "initial_refiner_sha256": sha256(REFINERS["C"]), "initial_refiner": str(REFINERS["C"]),
                 "variant": args.variant, "train_n": len(train), "patch_dhw": list(PATCH_DHW),
                 "patches_per_patient": 2, "batch": 1, "lr": 1e-4, "weight_decay": 1e-4,
                 "seed": SEED, "epochs": args.epochs,
                 "objective": "E07 prior-weighted objective" if args.variant == "A"
                 else "global L1 + normalized ROI L1 + 0.5 enhancement-weighted L1 + 0.2 normalized physical ROI gradient",
                 "prior_manifest": str(PRIOR_CACHE / "train/complete.json"),
                 "coarse_cache": str(COARSE_CACHE), "pair_cache": str(PAIR_CACHE)}
    atomic_json(out / "config.json", signature)
    init = torch.load(REFINERS["C"], map_location="cpu", weights_only=False)
    model = AortaResidualRefiner().to(device)
    model.load_state_dict(init["model"], strict=True)
    del init
    opt = torch.optim.AdamW(model.parameters(), lr=signature["lr"], weight_decay=signature["weight_decay"])
    epoch0, steps, position0, best, history, elapsed = 1, 0, 0, None, [], 0
    latest_path = out / "latest.pt"
    if latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("refiner checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch0, position0, steps, best, history, elapsed = (
            state[k] for k in ("next_epoch", "next_position", "steps", "best", "history", "seconds"))
        del state
    started = time.monotonic()

    def snapshot(epoch, position):
        return {"signature": signature, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "next_epoch": epoch, "next_position": position, "steps": steps, "best": best,
                "history": history, "seconds": elapsed + time.monotonic() - started}

    for epoch in range(epoch0, args.epochs + 1):
        model.train()
        order = np.random.default_rng(SEED + epoch).permutation(len(train))
        losses = []
        for index, row_index in enumerate(order):
            if (index + 1) * 2 <= (position0 if epoch == epoch0 else 0):
                continue
            key = train[row_index]["id"] + ".npy"
            paths = (PAIR_CACHE / "train" / key, COARSE_CACHE / "train" / key, PRIOR_CACHE / "train" / key)
            pair, coarse, prior = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
            if pair.shape[1:] != coarse.shape or prior.shape != coarse.shape:
                raise ValueError("unaligned E07 refiner cache grids")
            for patch_number in range(2):
                position = index * 2 + patch_number
                if position < (position0 if epoch == epoch0 else 0):
                    continue
                if stop:
                    checkpoint(latest_path, snapshot(epoch, position))
                    return 0
                rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch, index, patch_number]))
                patch = (sample_patch(pair, coarse, rng, prior) if args.variant == "A"
                         else roi_patch(pair, coarse, prior, rng))
                flips = tuple(axis for axis in range(3) if rng.random() < 0.5)
                n, target, c, m = [torch.from_numpy(np.ascontiguousarray(np.flip(a, flips)))[None, None].to(device)
                                    for a in patch]
                opt.zero_grad(set_to_none=True)
                with amp(device):
                    prediction = model(n, c)
                loss = refinement_losses(prediction, target, n, m)[0] if args.variant == "A" else roi_loss(prediction, target, n, m)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.detach())
                steps += 1
                if steps % 40 == 0:
                    tick = elapsed + time.monotonic() - started
                    mean_loss = float(torch.stack(losses[-40:]).mean().cpu())
                    if not np.isfinite(mean_loss):
                        raise ValueError("nonfinite refiner loss")
                    progress = {"epoch_or_step": f"epoch {epoch}, step {steps}", "steps": steps,
                                "last_loss": mean_loss, "seconds": tick}
                    atomic_json(out / "progress.json", progress)
                    print(progress, flush=True)
            del pair, coarse, prior
            for path in paths:
                drop_cache(path)
        if epoch in {3, args.epochs}:
            metrics = validate(model, device, full=epoch == args.epochs, stop=stop)
            if metrics is None:
                checkpoint(latest_path, snapshot(epoch, len(train) * 2))
                return 0
            record = {"epoch": epoch, "steps": steps, "val_2mm_internal": metrics}
            history.append(record)
            if best is None or metrics["roi_mae_hu"] < best["val_2mm_internal"]["roi_mae_hu"]:
                best = record
                checkpoint(out / "best.pt", {"signature": signature, "model": model.state_dict(),
                                            "epoch": epoch, "steps": steps, "evaluation": metrics})
        checkpoint(latest_path, snapshot(epoch + 1, 0))
    atomic_json(out / "training.json", {"status": "COMPLETE", "train_n": len(train),
                                       "epochs": args.epochs, "steps": steps, "best": best,
                                       "history": history, "seconds": elapsed + time.monotonic() - started,
                                       "ppu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None})


if __name__ == "__main__":
    main()
