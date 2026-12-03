#!/usr/bin/env python3
"""Exercise real CTA-GAN updates on one paired cached patient per PPU."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ctagan_core import (EXP, RegistrationWarp, autocast_context, build_networks,
                         focus_l1_loss, set_seed, smoothness_loss)


def ppu_snapshot() -> str:
    try:
        return subprocess.run(["ppu-smi"], capture_output=True, text=True, timeout=3, check=False).stdout
    except Exception as exc:
        return str(exc)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case-id", default="CT201709070314")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(device)
    set_seed(0)
    source_path = EXP / f"runs/G1_baseline/cache/train/plain/{args.case_id}.npy"
    target_path = EXP / f"runs/G1_baseline/cache/train/enhance/{args.case_id}.npy"
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    target = np.load(target_path, mmap_mode="r", allow_pickle=False)
    index = min(120, len(source) - 1)
    pair = np.stack((np.asarray(source[index].T, dtype=np.float32), np.asarray(target[index].T, dtype=np.float32)))
    pair = torch.from_numpy(pair)[None].to(device)
    nets = build_networks(device, initialize_official=True)
    generator, discriminator, registration = nets
    spatial = RegistrationWarp().to(device)
    optimizer_g = torch.optim.Adam(list(generator.parameters()) + list(registration.parameters()), lr=1e-5, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-5, betas=(0.5, 0.999))
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    records = []
    for step in range(1, args.steps + 1):
        optimizer_g.zero_grad(set_to_none=True)
        discriminator.requires_grad_(False)
        with autocast_context(device):
            fake = generator(pair[:, :1])
            flow = registration(fake, pair[:, 1:2])
            reg_loss = F.l1_loss(spatial(fake.float(), flow), pair[:, 1:2].float())
            smooth = smoothness_loss(flow.float())
            fake_score_for_generator = discriminator(fake).float()
            adv = F.mse_loss(fake_score_for_generator, torch.ones_like(fake_score_for_generator))
            direct = F.l1_loss(fake.float(), pair[:, 1:2].float())
            focus = focus_l1_loss(fake, pair[:, 1:2], pair[:, :1])
            loss_g = 20 * reg_loss + 10 * smooth + adv + 10 * direct + 10 * focus
        loss_g.backward()
        optimizer_g.step()
        discriminator.requires_grad_(True)
        optimizer_d.zero_grad(set_to_none=True)
        with autocast_context(device):
            fake_score = discriminator(fake.detach()).float()
            real_score = discriminator(pair[:, 1:2]).float()
            loss_d = 0.5 * (F.mse_loss(fake_score, torch.zeros_like(fake_score)) +
                            F.mse_loss(real_score, torch.ones_like(real_score)))
        loss_d.backward()
        optimizer_d.step()
        records.append({"step": step, "generator_loss": float(loss_g.detach()), "discriminator_loss": float(loss_d.detach())})
        if step % 2 == 0:
            print(f"probe ppu={os.environ.get('PPU_DEVICE')} step={step}/{args.steps}", flush=True)
            time.sleep(1)
    torch.cuda.synchronize(device)
    result = {"status": "COMPLETE", "physical_ppu": os.environ.get("PPU_DEVICE"),
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": str(device),
              "case_id": args.case_id, "native_training_plane": index, "steps": records,
              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
              "elapsed_seconds": time.monotonic() - start, "ppu_smi_after": ppu_snapshot()}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, path)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
