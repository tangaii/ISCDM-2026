#!/usr/bin/env python3
"""Low-memory paired slice continuation of official CTA-GAN weights."""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ctagan_core import (EXP, HU_HIGH, HU_LOW, RegistrationWarp, autocast_context,
                        build_networks, focus_l1_loss, set_seed, sha256, smoothness_loss)


EXCLUDED = {"CT202202080242", "CT202208040959"}
CACHE = EXP / "runs/G1_baseline/cache"
OUT = EXP / "runs/G1_baseline/ctagan_official_continuation"
WEIGHTS = EXP / "recovery/official_weights/cta_gan"
SEED = 0
STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def ids_for(split: str) -> list[str]:
    import csv
    with (EXP.parents[1] / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream) if row["split"] == split and row["id"] not in EXCLUDED)


class PatientSliceDataset(Dataset):
    def __init__(self, ids: list[str], epoch: int, seed: int, slices_per_patient: int = 24):
        rng = np.random.default_rng(seed + epoch)
        self._epoch = epoch
        self.sources = [np.load(CACHE / "train/plain" / f"{case_id}.npy", mmap_mode="r", allow_pickle=False) for case_id in ids]
        self.targets = [np.load(CACHE / "train/enhance" / f"{case_id}.npy", mmap_mode="r", allow_pickle=False) for case_id in ids]
        self.samples: list[tuple[int, int]] = []
        for index, source in enumerate(self.sources):
            depth = len(source)
            centers = np.linspace(0, depth - 1, slices_per_patient, dtype=np.int64)
            jitter = rng.integers(-max(depth // (2 * slices_per_patient), 1),
                                  max(depth // (2 * slices_per_patient), 1) + 1,
                                  size=slices_per_patient)
            selected = np.clip(centers + jitter, 0, depth - 1)
            self.samples.extend((index, int(z)) for z in selected)
        rng.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> torch.Tensor:
        case_index, z = self.samples[item]
        source = np.asarray(self.sources[case_index][z].T, dtype=np.float32)
        target = np.asarray(self.targets[case_index][z].T, dtype=np.float32)
        pair = np.stack((source, target))
        rng = np.random.default_rng(SEED + self.epoch + item * 8191)
        if rng.random() < 0.5:
            pair = pair[..., ::-1]
        if rng.random() < 0.5:
            pair = pair[..., ::-1, :]
        pair = np.ascontiguousarray(pair)
        return torch.from_numpy(pair)

    @property
    def epoch(self) -> int:
        return self._epoch

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch = value


def atomic_checkpoint(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    if temporary.stat().st_size < 1024 * 1024:
        raise IOError(f"checkpoint unexpectedly small: {temporary.stat().st_size}")
    os.replace(temporary, path)
    return sha256(path)


def load_weights(initial: bool, nets, path: Path | None = None):
    generator, discriminator, registration = nets
    if path and path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        generator.load_state_dict(state["generator"], strict=True)
        discriminator.load_state_dict(state["discriminator"], strict=True)
        registration.load_state_dict(state["registration"], strict=True)
        return state
    if initial:
        generator.load_state_dict(torch.load(WEIGHTS / "generator_official.pth", map_location="cpu", weights_only=True), strict=True)
        discriminator.load_state_dict(torch.load(WEIGHTS / "discriminator_official.pth", map_location="cpu", weights_only=True), strict=True)
        registration.load_state_dict(torch.load(WEIGHTS / "registration_official.pth", map_location="cpu", weights_only=True), strict=True)
    return None


@torch.inference_mode()
def validation_slice_mae(model, ids, device, slices_per_case: int = 16) -> float:
    model.eval()
    absolute, count = 0.0, 0
    for case_id in ids:
        source = np.load(CACHE / "val/plain" / f"{case_id}.npy", mmap_mode="r", allow_pickle=False)
        target = np.load(CACHE / "val/enhance" / f"{case_id}.npy", mmap_mode="r", allow_pickle=False)
        positions = np.linspace(0, len(source) - 1, min(slices_per_case, len(source)), dtype=np.int64)
        for z in positions:
            x = torch.from_numpy(np.ascontiguousarray(source[z].T, dtype=np.float32))[None, None].to(device)
            y = torch.from_numpy(np.ascontiguousarray(target[z].T, dtype=np.float32))[None, None]
            with autocast_context(device):
                pred = model(x).float()
            absolute += float(torch.abs(pred.cpu() - y).sum())
            count += int(y.numel())
    return absolute / max(count, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--slices-per-patient", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    if not (CACHE / "complete.json").is_file():
        raise RuntimeError("paired train and validation slice caches are incomplete")
    cache_manifest = json.loads((CACHE / "complete.json").read_text())
    if cache_manifest.get("patient_counts") != {"train": 158, "val": 40}:
        raise RuntimeError(f"unexpected cache patient counts: {cache_manifest.get('patient_counts')}")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    set_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    generator, discriminator, registration = build_networks(device)
    spatial = RegistrationWarp().to(device)
    optimizer_g = torch.optim.Adam(list(generator.parameters()) + list(registration.parameters()), lr=args.lr, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    latest = OUT / "latest.pt"
    best_path = OUT / "best.pt"
    signature = {"initial_generator_sha256": sha256(WEIGHTS / "generator_official.pth"),
                 "initial_discriminator_sha256": sha256(WEIGHTS / "discriminator_official.pth"),
                 "initial_registration_sha256": sha256(WEIGHTS / "registration_official.pth"),
                 "train_ids": ids_for("train"), "validation_ids": ids_for("val"),
                 "excluded_ids": sorted(EXCLUDED), "seed": SEED, "hu_window": [HU_LOW, HU_HIGH],
                 "cache_shape": [256, 256], "batch_size": args.batch_size,
                 "slices_per_patient_per_epoch": args.slices_per_patient, "num_workers": 0,
                 "persistent_workers": False, "pin_memory": False,
                 "autocast": device.type == "cuda" and torch.cuda.is_bf16_supported(),
                 "learning_rate": args.lr, "loss_weights": {"reg": 20, "smooth": 10, "adversarial": 1, "direct": 10, "focus": 10}}
    start_epoch, start_step, global_step, best_mae = 1, 0, 0, float("inf")
    if latest.exists():
        state = load_weights(False, (generator, discriminator, registration), latest)
        if state["signature"] != signature:
            raise ValueError("checkpoint signature differs from this training request")
        optimizer_g.load_state_dict(state["optimizer_g"])
        optimizer_d.load_state_dict(state["optimizer_d"])
        start_epoch = int(state["epoch"]) + (1 if state.get("epoch_complete", True) else 0)
        start_step = int(state.get("step", 0)) if not state.get("epoch_complete", True) else 0
        global_step = int(state["global_step"])
        best_mae = float(state["best_val_slice_mae"])
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        if device.type == "cuda" and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], device)
    else:
        load_weights(True, (generator, discriminator, registration))
    train_ids, val_ids = ids_for("train"), ids_for("val")
    started = time.monotonic()
    last_save = started
    progress_path = OUT / "progress.json"
    status_path = OUT / "training.json"
    status = {"status": "RUNNING", "signature": signature, "device": str(device),
              "physical_ppu": os.environ.get("PPU_DEVICE"), "started_at": time.time(),
              "completed_epochs": start_epoch - 1, "global_step": global_step}
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        if epoch != start_epoch or start_step == 0:
            set_seed(SEED + epoch)
        dataset = PatientSliceDataset(train_ids, epoch, SEED, args.slices_per_patient)
        dataset.epoch = epoch
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                            pin_memory=False, persistent_workers=False, drop_last=True,
                            generator=torch.Generator().manual_seed(SEED + epoch))
        generator.train()
        discriminator.train()
        registration.train()
        losses = np.zeros(7, dtype=np.float64)
        samples = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for step, pair in enumerate(loader, 1):
            if epoch == start_epoch and step <= start_step:
                continue
            data = pair.to(device, dtype=torch.float32)
            augmentation_rng = torch.Generator(device=device).manual_seed(SEED + epoch * 1_000_003 + step)
            if torch.rand((), generator=augmentation_rng, device=device).item() < 0.5:
                data = data.flip(-1)
            if torch.rand((), generator=augmentation_rng, device=device).item() < 0.5:
                data = data.flip(-2)
            # Shared low amplitude gain preserves the pairwise geometric alignment.
            gain = 1.0 + (torch.rand((len(data), 1, 1, 1), generator=augmentation_rng, device=device) - 0.5) * 0.04
            data = ((data + 1.0) * gain - 1.0).clamp(-1.0, 1.0)
            source, target = data[:, :1], data[:, 1:2]
            optimizer_g.zero_grad(set_to_none=True)
            discriminator.requires_grad_(False)
            with autocast_context(device):
                fake = generator(source)
                flow = registration(fake, target)
                aligned = spatial(fake.float(), flow)
                reg_loss = F.l1_loss(aligned, target.float())
                smooth = smoothness_loss(flow.float())
                score = discriminator(fake)
                adv = F.mse_loss(score.float(), torch.ones_like(score.float()))
                direct = F.l1_loss(fake.float(), target.float())
                focus = focus_l1_loss(fake, target, source)
                loss_g = 20.0 * reg_loss + 10.0 * smooth + adv + 10.0 * direct + 10.0 * focus
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(generator.parameters()) + list(registration.parameters()), 5.0)
            optimizer_g.step()
            discriminator.requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            with autocast_context(device):
                fake_score = discriminator(fake.detach())
                real_score = discriminator(target)
                loss_d = 0.5 * (F.mse_loss(fake_score.float(), torch.zeros_like(fake_score.float())) +
                                F.mse_loss(real_score.float(), torch.ones_like(real_score.float())))
            loss_d.backward()
            optimizer_d.step()
            current_losses = torch.stack((loss_g.detach().float(), loss_d.detach().float(), reg_loss.detach().float(),
                                          smooth.detach().float(), adv.detach().float(), direct.detach().float(),
                                          focus.detach().float())).cpu().numpy()
            losses += current_losses * len(data)
            samples += len(data)
            global_step += 1
            now = time.monotonic()
            if step % 100 == 0:
                progress = {"epoch_or_step": f"epoch={epoch},step={step}/{len(loader)}",
                            "checkpoint_path": str(latest), "epoch": epoch, "step": step,
                            "global_step": global_step, "elapsed_seconds": now - started}
                progress_path.write_text(json.dumps(progress) + "\n", encoding="utf-8")
            if now - last_save >= 600:
                checkpoint = {"epoch": epoch, "step": step, "epoch_complete": False,
                              "global_step": global_step,
                              "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                              "registration": registration.state_dict(), "optimizer_g": optimizer_g.state_dict(),
                              "optimizer_d": optimizer_d.state_dict(), "best_val_slice_mae": best_mae,
                              "signature": signature, "rng_python": random.getstate(),
                              "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                              "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
                atomic_checkpoint(latest, checkpoint)
                last_save = now
            if args.max_steps and global_step >= args.max_steps:
                break
            if STOP_REQUESTED:
                checkpoint = {"epoch": epoch, "step": step, "epoch_complete": False,
                              "global_step": global_step,
                              "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                              "registration": registration.state_dict(), "optimizer_g": optimizer_g.state_dict(),
                              "optimizer_d": optimizer_d.state_dict(), "best_val_slice_mae": best_mae,
                              "signature": signature, "rng_python": random.getstate(),
                              "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                              "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
                latest_sha = atomic_checkpoint(latest, checkpoint)
                status.update({"status": "RESOURCE_GUARD_STOPPED", "global_step": global_step,
                               "latest_checkpoint_sha256": latest_sha,
                               "latest_checkpoint": str(latest), "stopped_at": time.time()})
                status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
                progress_path.write_text(json.dumps({"epoch_or_step": f"epoch={epoch},step={step},safe_stop",
                                                     "checkpoint_path": str(latest)}) + "\n")
                print(json.dumps(status, indent=2), flush=True)
                return 75
        val_mae = validation_slice_mae(generator, val_ids, device)
        record = {"epoch": epoch, "global_step": global_step, "train_samples": samples,
                  "train_loss": dict(zip(("g", "d", "reg", "smooth", "adv", "direct", "focus"), (losses / max(samples, 1)).tolist())),
                  "val_slice_mae_norm": val_mae, "epoch_seconds": time.monotonic() - epoch_started,
                  "ppu_memory_peak_gib": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None}
        with (OUT / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps(record, allow_nan=False), flush=True)
        epoch_complete = step == len(loader)
        checkpoint = {"epoch": epoch, "step": 0 if epoch_complete else step,
                      "epoch_complete": epoch_complete,
                      "global_step": global_step,
                      "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                      "registration": registration.state_dict(), "optimizer_g": optimizer_g.state_dict(),
                      "optimizer_d": optimizer_d.state_dict(), "best_val_slice_mae": min(best_mae, val_mae),
                      "signature": signature, "rng_python": random.getstate(),
                      "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                      "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        latest_sha = atomic_checkpoint(latest, checkpoint)
        if val_mae < best_mae:
            best_mae = val_mae
            atomic_checkpoint(best_path, {"epoch": epoch, "global_step": global_step,
                                          "generator": generator.state_dict(), "val_slice_mae_norm": val_mae,
                                          "signature": signature})
        status.update({"completed_epochs": epoch if epoch_complete else epoch - 1,
                       "global_step": global_step, "best_val_slice_mae_norm": best_mae,
                       "latest_checkpoint_sha256": latest_sha, "status": "RUNNING"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        progress_path.write_text(json.dumps({"epoch_or_step": f"epoch={epoch},complete" if epoch_complete else f"epoch={epoch},step={step}",
                                             "checkpoint_path": str(latest)}) + "\n")
        if args.max_steps and global_step >= args.max_steps:
            break
        if STOP_REQUESTED:
            status.update({"status": "RESOURCE_GUARD_STOPPED", "completed_at": time.time(),
                           "total_seconds": time.monotonic() - started,
                           "best_checkpoint": str(best_path),
                           "best_checkpoint_sha256": sha256(best_path) if best_path.exists() else None,
                           "latest_checkpoint": str(latest), "latest_checkpoint_sha256": sha256(latest)})
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            return 75
    status.update({"status": "COMPLETE" if status["completed_epochs"] >= args.epochs else "PARTIAL",
                   "completed_at": time.time(), "total_seconds": time.monotonic() - started,
                   "best_checkpoint": str(best_path), "best_checkpoint_sha256": sha256(best_path) if best_path.exists() else None,
                   "latest_checkpoint": str(latest), "latest_checkpoint_sha256": sha256(latest) if latest.exists() else None})
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
