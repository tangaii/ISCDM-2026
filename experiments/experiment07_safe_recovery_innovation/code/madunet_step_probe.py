#!/usr/bin/env python3
"""Run one real paired 3D-mADUNet GAN update on the largest cached case."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from train_madunet_streaming import (CACHE, SEED, advise_drop_file_cache, build_losses,
                                     build_models, clipped_outputs, patch_from_cache)


def main() -> int:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cache_path = CACHE / "train/CT202205240723.npy"
    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    source_patch, target_patch = patch_from_cache(
        cache, np.random.default_rng(SEED), (64, 96, 96))
    del cache
    advise_drop_file_cache(cache_path)
    source = torch.from_numpy(source_patch)[None, None].to(device)
    target = torch.from_numpy(target_patch)[None, None].to(device)
    del source_patch, target_patch

    generator, discriminator = build_models(device)
    generator_loss, discriminator_loss = build_losses()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.9, 0.99))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.99))
    bf16 = torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()

    optimizer_d.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        fake = clipped_outputs(generator(source))
        disc_fake = discriminator(fake["level_0"].detach())
        disc_real = discriminator(target)
        loss_d, _ = discriminator_loss({"disc_fake": disc_fake, "disc_real": disc_real})
    loss_d.backward()
    optimizer_d.step()

    discriminator.requires_grad_(False)
    optimizer_g.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        fake = clipped_outputs(generator(source))
        disc_fake_for_g = discriminator(fake["level_0"])
        disc_real_for_g = discriminator(target.detach())
        loss_g, _ = generator_loss({"out": fake, "disc_fake": disc_fake_for_g,
                                    "disc_real": disc_real_for_g}, target)
    loss_g.backward()
    optimizer_g.step()
    torch.cuda.synchronize(device)
    result = {
        "status": "COMPLETE", "physical_ppu": os.environ.get("PPU_DEVICE"),
        "device": str(device), "case_role": "largest_train_volume",
        "patch_dhw": [64, 96, 96], "batch_size": 1,
        "generator_loss": float(loss_g.detach().float().cpu()),
        "discriminator_loss": float(loss_d.detach().float().cpu()),
        "bf16": bf16, "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "step_seconds": time.monotonic() - started,
        "generator_adv_semantics": "generated is fake and paired CTA is real",
    }
    output = Path("experiments/experiment07_safe_recovery_innovation/runs/G2_madunet/step_probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
