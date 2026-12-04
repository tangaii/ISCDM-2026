"""Train E08 DeltaFusion from one generator lineage and read-only disk views."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

from common import FLEXICT, G1, REFINERS, ROOT, STOP_TRAIN_AT, Stop, amp, atomic_json, cases
from common import read_json, torch_runtime, write_csv, drop_cache
from classification_metrics import metrics, score
from delta_fusion import DeltaFusionClassifier, load_local
from ctagan_core import sha256
from prepare_classifier import cache_path, lineage
from views import DHW, prepare_pair
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import expit

DEFAULT_SEED = 503
VALIDATE = (5, 10, 15, 20)
EFFECTIVE_BATCH = 4


def samples(split, variant, signature):
    samples_ = []
    for row in cases(split):
        case_id = row["id"]
        n = cache_path(split, "NCCT", case_id)
        s = cache_path(split, variant, case_id)
        nm = read_json(n.with_suffix(".json"))
        sm = read_json(s.with_suffix(".json"))
        if (not n.is_file() or not s.is_file() or
                any(sm.get(k) != v for k, v in signature.items()) or
                any(nm[k] != sm[k] for k in ("source_stamp", "bounds_dhw")) or
                nm["shape_dhw"] != list(DHW) or sm["shape_dhw"] != list(DHW)):
            raise ValueError(f"invalid classifier cache pair {split}/{variant}/{case_id}")
        samples_.append((row, n, s, nm["bounds_dhw"], nm["spacing_xyz"][2]))
    return samples_


def model_inputs(sample, device, seed=None):
    _, n_path, s_path, bounds, spacing_z = sample
    n = np.load(n_path, mmap_mode="r", allow_pickle=False)
    s = np.load(s_path, mmap_mode="r", allow_pickle=False)
    tensor = prepare_pair(n, s, bounds, device, seed, spacing_z)
    del n, s
    drop_cache(n_path)
    drop_cache(s_path)
    return tensor


@torch.inference_mode()
def predict(model, data, device):
    model.eval()
    output = []
    for sample in data:
        inp = model_inputs(sample, device)
        with amp(device):
            logit = model(*(v[None] for v in inp)).float()
        logit_value = float(logit.item())
        p = float(expit(np.float64(logit_value)))
        row = sample[0]
        output.append({"case_id": row["id"], "label": int(row["label"]), "probability": p,
                       "predicted_label_0_5": int(p >= 0.5),
                       "logit": logit_value, "equipment": row["equipment"],
                       "hospital": row["hospital"], "spacing_z_mm": sample[4]})
    return output


def calculate(rows):
    return metrics([row["label"] for row in rows], [row["probability"] for row in rows])


def save_checkpoint(path, payload):
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    drop_cache(path)


def train(args, output, device, refiner, signature):
    stop = Stop(STOP_TRAIN_AT)
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    base = samples("train", args.variant, signature)
    val = samples("val", args.variant, signature)
    fit = base + val if args.dev198 else base
    settings = {"lineage": signature, "input_dhw": list(DHW), "spacing_mm": 1.5,
                "pretrained": str(FLEXICT), "pretrained_sha256": sha256(FLEXICT),
                "refiner": str(refiner) if refiner else None, "backbone_lr": 8e-6, "head_lr": 2e-4,
                "weight_decay": 0.05, "epochs": args.epochs,
                "seed": seed, "effective_batch": EFFECTIVE_BATCH, "microbatch": args.microbatch,
                "training_cohort": "Dev198" if args.dev198 else "Train158",
                "checkpoint_steps": list(args.checkpoint_steps),
                "num_workers": 0, "precision": "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"}
    atomic_json(output / "config.json", settings)
    latest = output / "latest.pt"
    model = DeltaFusionClassifier(pretrained=not latest.is_file()).to(device)
    head_params = [*model.head.parameters(), *model.delta_projection.parameters(), *model.delta_gate.parameters()]
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 8e-6},
                             {"params": head_params, "lr": 2e-4}], weight_decay=0.05)
    tracked = model.backbone.blocks[0].attn.qkv.weight
    initial = tracked.detach().flatten()[::4096].float().cpu().clone()
    pos0, start_epoch, global_step, earlier_seconds, history, best = 0, 1, 0, 0, [], None
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["signature"] != settings:
            raise ValueError("classifier resume settings differ")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch, pos0, global_step, earlier_seconds, history, best, initial = (
            state[k] for k in ("epoch", "next_position", "steps", "seconds", "history", "best", "initial"))
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng_ppu"], device)
        del state

    start = time.monotonic()

    def elapsed():
        return earlier_seconds + time.monotonic() - start

    def snapshot(epoch, position):
        save_checkpoint(latest, {"signature": settings, "model": model.state_dict(),
                                 "optimizer": opt.state_dict(), "epoch": epoch, "next_position": position,
                                 "steps": global_step, "history": history, "best": best, "seconds": elapsed(),
                                 "initial": initial, "rng": torch.get_rng_state(),
                                 "rng_ppu": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})

    def progress(epoch, status, **extra):
        row = {"status": status, "epoch_or_step": f"epoch={epoch} step={global_step}",
               "epoch": epoch, "steps": global_step, "seconds": elapsed(),
               "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
               "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None,
               **extra}
        atomic_json(output / "progress.json", row)
        print(row, flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        order = np.random.default_rng(seed + 100003 * epoch).permutation(len(fit))
        losses = []
        for start_position in range(pos0 if epoch == start_epoch else 0, len(fit), EFFECTIVE_BATCH):
            if stop:
                snapshot(epoch, start_position)
                progress(epoch, "PARTIAL")
                return
            batch = order[start_position:start_position + EFFECTIVE_BATCH]
            opt.zero_grad(set_to_none=True)
            for start_micro in range(0, len(batch), args.microbatch):
                micro = batch[start_micro:start_micro + args.microbatch]
                inputs = torch.stack([model_inputs(fit[i], device, seed + 100003 * epoch + int(i)) for i in micro], dim=1)
                labels = torch.tensor([float(fit[i][0]["label"]) for i in micro], device=device)
                with amp(device):
                    logits = model(*inputs)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels, reduction="sum") / len(batch)
                loss.backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            global_step += 1
            if global_step in args.checkpoint_steps:
                save_checkpoint(output / f"candidate_{global_step:04d}.pt",
                                {"signature": settings, "model": model.state_dict(),
                                 "candidate_step": global_step, "cohort": settings["training_cohort"]})
            if global_step % 10 == 0:
                progress(epoch, "TRAINING", loss_per_update=float(torch.stack(losses).sum().item() /
                                                                 ((start_position // EFFECTIVE_BATCH) + 1)))
        epoch_row = {"epoch": epoch, "steps": global_step, "seconds": elapsed(),
                     "loss": float(torch.stack(losses).sum().item() / max(1, len(fit) // EFFECTIVE_BATCH)) if losses else None}
        validate = not args.dev198 and (epoch in VALIDATE or epoch == args.epochs)
        if validate:
            val_rows = predict(model, val, device)
            val_metrics = calculate(val_rows)
            epoch_row["val40"] = val_metrics
            progress(epoch, "VALIDATED", val40=val_metrics)
            if best is None or score(val_metrics) > best["score"]:
                best = {"epoch": epoch, "steps": global_step, "score": score(val_metrics), "metrics": val_metrics}
                write_csv(output / "val_predictions.csv", val_rows)
                save_checkpoint(output / "best.pt", {"signature": settings, "model": model.state_dict(), "best": best})
        if args.dev198 and epoch == args.epochs:
            best = {"epoch": epoch, "steps": global_step}
            save_checkpoint(output / "best.pt", {"signature": settings, "model": model.state_dict(), "best": best})
        history.append(epoch_row)
        if epoch % 5 == 0 or epoch == args.epochs or stop:
            snapshot(epoch + 1, 0)
        drift = float((tracked.detach().flatten()[::4096].float().cpu() - initial).norm().item())
        progress(epoch, "TRAINING", encoder_weight_delta_l2=drift)
        atomic_json(output / "epoch_metrics.json", history)
    summary = {"status": "COMPLETE", "fit_n": len(fit), "epochs": args.epochs, "steps": global_step,
               "seconds": elapsed(), "best": best, "history": history,
               "encoder_weight_delta_l2": drift if start_epoch <= args.epochs else None,
               "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None}
    atomic_json(output / "training.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--refiner", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--microbatch", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dev198", action="store_true")
    parser.add_argument("--evaluate", choices=("val", "test"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*", default=[])
    args = parser.parse_args()
    torch_runtime()
    device = torch.device(args.device)
    refiner = args.refiner or REFINERS.get(args.variant)
    signature = lineage(args.variant, sha256(G1), sha256(refiner) if refiner else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        tick = time.monotonic()
        checkpoint = args.checkpoint or args.output_dir / "best.pt"
        model, _ = load_local(checkpoint, device, signature)
        data = samples(args.evaluate, args.variant, signature)
        rows = predict(model, data, device)
        write_csv(args.output_dir / f"{args.evaluate}_predictions.csv", rows)
        atomic_json(args.output_dir / f"{args.evaluate}_metrics.json",
                    {"status": "COMPLETE", "metrics": calculate(rows), "seconds": time.monotonic() - tick,
                     "checkpoint": str(checkpoint), "lineage": signature})
    else:
        train(args, args.output_dir, device, refiner, signature)


if __name__ == "__main__":
    main()
