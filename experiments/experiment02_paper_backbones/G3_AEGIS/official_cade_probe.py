"""Build and probe the official AEGIS CADE model with local weights.

This script deliberately uses the repository's ControlLDM and DDIMSampler.
It does not read project images and is only a compatibility/loading probe.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(SOURCE))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    device = torch.device(args.device)
    config_path = SOURCE / "CADE_utils" / "z2_my_cldm_v15.yaml"
    checkpoint_path = ROOT / "weights" / "CADE.ckpt"
    clip_path = ROOT / "weights" / "clip-vit-large-patch14"

    # The official config defaults to the remote CLIP identifier. Point only
    # that field at the downloaded local snapshot for reproducibility.
    config = OmegaConf.load(str(config_path))
    config.model.params.cond_stage_config.params = OmegaConf.create(
        {"version": str(clip_path)}
    )

    from ldm.util import instantiate_from_config
    from cldm.ddim_hacked import DDIMSampler

    started = time.time()
    model = instantiate_from_config(config.model).cpu()
    build_seconds = time.time() - started
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    model = model.to(device).eval()

    # Use the official CADE conditioning and sampler path on a small image.
    # The spatial size is divisible by the latent downsampling factor.
    size = int(args.size)
    control = torch.zeros((1, 3, size, size), dtype=torch.float32, device=device)
    prompt = model.get_learned_conditioning(["transverse plane"])
    cond = {"c_concat": [control], "c_crossattn": [prompt]}
    sampler = DDIMSampler(model)
    with torch.no_grad():
        samples, _ = sampler.sample(
            int(args.steps),
            1,
            (4, size // 8, size // 8),
            cond,
            verbose=False,
            eta=0.0,
            unconditional_guidance_scale=1.0,
            unconditional_conditioning=None,
        )
        decoded = model.decode_first_stage(samples)

    result = {
        "status": "COMPLETE",
        "checkpoint": str(checkpoint_path),
        "clip_snapshot": str(clip_path),
        "device": str(device),
        "input_shape": [1, 3, size, size],
        "decoded_shape": list(decoded.shape),
        "decoded_finite": bool(torch.isfinite(decoded).all().item()),
        "build_seconds": build_seconds,
        "total_seconds": time.time() - started,
        "missing_key_count": len(missing),
        "unexpected_key_count": len(unexpected),
        "missing_key_sample": list(missing[:20]),
        "unexpected_key_sample": list(unexpected[:20]),
    }
    out_path = ROOT / "cade_official_probe.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
