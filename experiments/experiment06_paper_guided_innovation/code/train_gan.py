"""Continue official CTA-GAN with historical losses and patient-balanced slices."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vendor/cta_gan"))

from experiment import BASE_GEN, CACHE, OFFICIAL_GEN, PROTOCOL, RUNS, dev_cases, folds, log_json, read_json, save_checkpoint, sha256, write_json
from pipeline import autocast, checkpoint_state, Generator
from Model.HdGan import Discriminator
from trainer.reg import Reg
from trainer.transformer import Transformer_2D
from ctagan_refine import focus_l1_loss, seed_everything, smoothness_loss
from prepare import native


class PatientSlices(Dataset):
    def __init__(self, ids, step, per_patient, epoch, seed, sparse, roi_masks=None):
        rng = np.random.default_rng(seed + epoch)
        self.arrays = [(native(case_id, "plain", low=True), native(case_id, "enhance", low=True)) for case_id in ids]
        self.roi = [np.load(roi_masks / (case_id + ".npy"), mmap_mode="r") for case_id in ids] if roi_masks else None
        self.index = []
        for i, (source, _) in enumerate(self.arrays):
            depth = len(source)
            if sparse:
                selected = np.unique(np.r_[np.arange(0, depth, step), depth - 1])
            else:
                starts = np.arange(0, depth, step)
                centers = starts + np.minimum(step, depth - starts) // 2
                phase = int(rng.integers(-step // 2, step // 2 + 1))
                centers = np.clip(centers + phase, 0, depth - 1)
                positions = (np.arange(per_patient) + rng.random()) * len(centers) / per_patient
                selected = centers[positions.astype(int).clip(0, len(centers) - 1)]
                if len(centers) < per_patient:
                    jitter = rng.integers(-step // 4, step // 4 + 1, size=per_patient)
                    selected = (selected + jitter).clip(0, depth - 1)
            self.index.extend((i, int(z)) for z in selected)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        i, z = self.index[index]
        source, target = self.arrays[i]
        planes = [source[z].T, target[z].T]
        if self.roi is not None:
            planes.append(self.roi[i][z].T)
        return torch.from_numpy(np.stack(planes))


class RegistrationWarp(Transformer_2D):
    """The original registration warp, with an on-device cached coordinate grid."""
    def __init__(self, size):
        super().__init__()
        height, width = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        self.register_buffer("grid", torch.stack((height, width)).float()[None], persistent=False)
        self.size = size

    def forward(self, source, flow):
        locations = (self.grid + flow.float()) * (2.0 / (self.size - 1)) - 1.0
        return F.grid_sample(source.float(), locations.flip(1).permute(0, 2, 3, 1), padding_mode="border", align_corners=True)


def train_batch(batch, networks, optimizers, amp, roi_weight, dense, channels_last):
    generator, discriminator, registration, spatial = networks
    opt_g, opt_d = optimizers
    device = next(generator.parameters()).device
    data = batch.to(device, dtype=torch.float32, non_blocking=True)
    flags = torch.rand((len(data), 1, 1, 1), device=device) < 0.5
    data = torch.where(flags, data.flip(-2), data)
    if dense:
        affine = torch.eye(2, 3, device=device).expand(len(data), -1, -1).clone()
        affine[:, :, 2] = torch.rand((len(data), 2), device=device) * 0.045 - 0.0225
        data = F.grid_sample(data, F.affine_grid(affine, data.shape, align_corners=False), padding_mode="reflection", align_corners=False)
        gain = (torch.rand((len(data), 1, 1, 1), device=device) - 0.5) * 0.04 + 1.0
        data[:, :2] = ((data[:, :2] + 1.0) * gain - 1.0).clamp_(-1.0, 1.0)
    source, target = data[:, :1], data[:, 1:2]
    if channels_last:
        source = source.contiguous(memory_format=torch.channels_last)
        target = target.contiguous(memory_format=torch.channels_last)
    opt_g.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    with autocast(device, amp):
        fake = generator(source)
        flow = registration(fake, target)
        reg_loss = F.l1_loss(spatial(fake, flow), target)
        smooth = smoothness_loss(flow.float())
        score = discriminator(fake)
        adv = F.mse_loss(score, torch.ones_like(score))
        direct = F.l1_loss(fake, target)
        focus, _ = focus_l1_loss(fake, target, source, 2.0)
        total = 20.0 * reg_loss + 10.0 * smooth + adv + 10.0 * direct + 10.0 * focus
        if roi_weight:
            weights = data[:, 2:3].clamp_min(0)
            total = total + roi_weight * ((fake.float() - target).abs() * weights).sum() / weights.sum().clamp_min(1)
    total.backward()
    opt_g.step()
    discriminator.requires_grad_(True)
    opt_d.zero_grad(set_to_none=True)
    with autocast(device, amp):
        scored = discriminator(torch.cat((fake.detach().float(), target)))
        fake_score, real_score = scored.chunk(2)
        loss_d = 0.5 * (F.mse_loss(fake_score, torch.zeros_like(fake_score)) + F.mse_loss(real_score, torch.ones_like(real_score)))
    loss_d.backward()
    opt_d.step()
    return torch.stack(tuple(t.detach().float() for t in (total, loss_d, reg_loss, smooth, adv, direct, focus)))


def new_state(initial, networks):
    generator, discriminator, registration, _ = networks
    # The matching historical E03 checkpoint includes NumPy RNG state.
    state = torch.load(initial, map_location="cpu", weights_only=False)
    generator.load_state_dict(state.get("generator", state.get("state_dict", state)), strict=True)
    if "discriminator" in state and "registration" in state:
        registration.load_state_dict(state["registration"], strict=True)
        discriminator.load_state_dict(state["discriminator"], strict=True)
    elif "generator" in state:
        # G1 selection stores only the generator. Keep the matched E03 auxiliary
        # networks when continuing that selected generator for final training.
        auxiliary = torch.load(BASE_GEN, map_location="cpu", weights_only=False)
        registration.load_state_dict(auxiliary["registration"], strict=True)
        discriminator.load_state_dict(auxiliary["discriminator"], strict=True)


def benchmark(dataset, networks, optimizers, amp):
    device = next(networks[0].parameters()).device
    scores = []
    for workers, batch, precision in [(0, 8, amp), (2, 8, amp), (2, 16, amp), (2, 24, amp), (0, 8, False)]:
        torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True, shuffle=True,
                            prefetch_factor=2 if workers else None, drop_last=True)
        start = time.monotonic()
        try:
            for i, data in enumerate(loader):
                train_batch(data, networks, optimizers, precision, 0.0, True, False)
                if i == 3:
                    break
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            scores.append({"batch": batch, "workers": workers, "bf16": precision, "seconds": seconds,
                           "slices_per_second": 4 * batch / seconds, "peak_gib": torch.cuda.max_memory_allocated() / 2**30})
        except torch.cuda.OutOfMemoryError:
            scores.append({"batch": batch, "workers": workers, "bf16": precision, "status": "OOM"})
            torch.cuda.empty_cache()
    return scores


def train(ids, initial, out, epochs, *, device, sparse=False, roi_masks=None, batch_size=0, workers=2,
          validation=None, seed=103, roi_weight=0.0):
    out.mkdir(parents=True, exist_ok=True)
    config = read_json(PROTOCOL)
    density = config["dense_generator"]
    original_batch = batch_size
    if not (CACHE / "native/complete.json").exists():
        raise RuntimeError("shared development preprocessing incomplete")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    start_wall = time.monotonic()
    step = 32 if sparse else density["slice_step"]
    benchmark_path = RUNS / "G1_dense_ctagan/microbenchmark.json"
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(2)
    seed_everything(seed)
    generator = Generator(1, 1).to(device)
    discriminator = Discriminator(1).to(device)
    registration = Reg(256, 256, 1, 1).to(device)
    spatial = RegistrationWarp(256).to(device)
    networks = generator, discriminator, registration, spatial
    opt_g = torch.optim.Adam(list(generator.parameters()) + list(registration.parameters()), lr=density["lr"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=density["lr"], betas=(0.5, 0.999))
    optimizers = opt_g, opt_d
    latest = out / "latest.pt"
    status = out / "training.json"
    completed = out / "final.pt"
    if completed.exists() and status.exists() and read_json(status)["status"] == "COMPLETE":
        return completed
    initial_state = torch.load(initial, map_location="cpu", weights_only=False)
    auxiliary_sha = sha256(BASE_GEN) if "generator" in initial_state and not {"discriminator", "registration"}.issubset(initial_state) else None
    signature = {"initial_sha256": sha256(initial), "auxiliary_checkpoint_sha256": auxiliary_sha,
                 "train_ids": ids, "epochs": epochs,
                 "slice_step": step, "per_patient": None if sparse else density["slices_per_patient"],
                 "sparse": sparse, "batch_argument": original_batch, "seed": seed,
                 "amp": amp, "roi_weight": roi_weight}
    next_epoch = 1
    if latest.exists():
        state = checkpoint_state(latest)
        if state["signature"] != signature:
            raise ValueError("refusing resume with different generator training inputs")
        for name, net in zip(("generator", "discriminator", "registration"), networks):
            net.load_state_dict(state[name], strict=True)
        opt_g.load_state_dict(state["optimizer_g"])
        opt_d.load_state_dict(state["optimizer_d"])
        batch_size, workers = state["batch_size"], state["workers"]
        next_epoch = int(state["epoch"]) + 1
    else:
        new_state(initial, networks)
        if not batch_size:
            if not benchmark_path.exists():
                microset = PatientSlices(ids[:8], step, density["slices_per_patient"], 0, seed, sparse)
                scores = benchmark(microset, networks, optimizers, amp)
                write_json(benchmark_path, {"physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"), "samples": scores})
                new_state(initial, networks)
                opt_g.state.clear()
                opt_d.state.clear()
            scores = read_json(benchmark_path)["samples"]
            fastest = max((row for row in scores if row.get("bf16") == amp and "slices_per_second" in row),
                          key=lambda row: row["slices_per_second"])
            batch_size, workers = fastest["batch"], fastest["workers"]
    write_json(status, {"status": "RUNNING", **signature, "batch_size": batch_size, "workers": workers,
                        "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"), "cuda_device": str(device), "resumed_at_epoch": next_epoch})
    epoch = next_epoch - 1
    stop_reason = "fixed training budget"
    for epoch in range(next_epoch, epochs + 1):
        tick = time.monotonic()
        seed_everything(seed + epoch)
        for model in networks:
            model.train()
        data = PatientSlices(ids, step, density["slices_per_patient"], epoch, seed, sparse, roi_masks)
        loader = DataLoader(data, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=device.type == "cuda",
                            prefetch_factor=2 if workers else None, generator=torch.Generator().manual_seed(seed + epoch))
        count, data_wait = 0, 0.0
        sums = torch.zeros(7, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        waiting = time.monotonic()
        for index, batch in enumerate(loader, 1):
            data_wait += time.monotonic() - waiting
            losses = train_batch(batch, networks, optimizers, amp, roi_weight, not sparse, False)
            sums += losses * len(batch)
            count += len(batch)
            if index % 100 == 0:
                print(f"generator {out.name} epoch={epoch} slices={count}/{len(data)}", flush=True)
            waiting = time.monotonic()
        avg = (sums / count).cpu().tolist()
        if not np.isfinite(avg).all():
            raise FloatingPointError("non-finite CTA-GAN training loss")
        record = {"epoch": epoch, "seconds": time.monotonic() - tick, "loader_wait_seconds": data_wait,
                  "slices": count, "train_cases": len(ids),
                  "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
                  "loss": dict(zip(("g", "d", "reg", "smooth", "adv", "direct", "focus"), avg))}
        print(record, flush=True)
        log_json(out / "epochs.jsonl", record)
        state = {"epoch": epoch, **{name: net.state_dict() for name, net in zip(("generator", "discriminator", "registration"), networks)},
                 "optimizer_g": opt_g.state_dict(), "optimizer_d": opt_d.state_dict(),
                 "signature": signature, "batch_size": batch_size, "workers": workers}
        save_checkpoint(latest, state)
        if validation and validation(epoch, generator):
            stop_reason = "development full-volume stopping rule"
            break
    save_checkpoint(completed, {"epoch": epoch, "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                                "registration": registration.state_dict(), "signature": signature})
    write_json(status, {**read_json(status), "status": "COMPLETE", "completed_epochs": epoch, "stop_reason": stop_reason,
                        "process_seconds": time.monotonic() - start_wall, "checkpoint_sha256": sha256(completed)})
    latest.unlink(missing_ok=True)
    return completed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", choices=("dense", "sparse-fold", "fold", "final"), required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6))
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--initial", type=Path, help="optional generator checkpoint for a frozen continuation")
    p.add_argument("--output-root", type=Path, help="optional experiment-local root for fold training outputs")
    args = p.parse_args()
    cases = dev_cases()
    ids = [case_id for case_id, item in cases.items() if item["split"] == "train"]
    device = torch.device(args.device)
    validation = None
    is_sparse = args.job == "sparse-fold"
    initial = args.initial or (OFFICIAL_GEN if args.fold else BASE_GEN)
    if args.job == "dense":
        out = RUNS / "G1_dense_ctagan"
        from generation_eval import DevelopmentSelection
        validation = DevelopmentSelection(cases, out, device)
        validation.baseline()
    elif args.job == "final":
        ids = list(cases)
        out = RUNS / "G5_final_external/final_train_generator"
    else:
        _, ids, _ = folds(cases)[args.fold - 1]
        group = "G2_domain_flexict" if is_sparse else "G4_fold_safe_cv"
        out = RUNS / group / f"fold{args.fold}" / "generator"
        if args.output_root:
            out = args.output_root / f"fold{args.fold}" / "generator"
    epochs = args.epochs or (2 if is_sparse else read_json(PROTOCOL)["dense_generator"]["epochs"])
    train(ids, initial, out, epochs, device=device, sparse=is_sparse, batch_size=args.batch or (8 if is_sparse else 0),
          validation=validation, seed=0 if is_sparse else 103)


if __name__ == "__main__":
    main()
