#!/usr/bin/env python3
"""Load the official LCTfound enhancement model and run one 256 px patch."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


EXP_DIR = Path(__file__).resolve().parent
SOURCE_DIR = EXP_DIR / "source"
WEIGHT_DIR = EXP_DIR / "weights" / "pretrained" / "ddpm-lung-256-big-3" / "unet"
os.environ.setdefault("LCTFOUND_PRETRAIN_PATH", str(WEIGHT_DIR))
import sys

sys.path.insert(0, str(SOURCE_DIR))
from image_enhancement.patch_cold_diffusion import Network  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--output", default=str(EXP_DIR / "official_patch_probe.json"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    weight_path = WEIGHT_DIR / "diffusion_pytorch_model.safetensors"
    pretrained = load_file(str(weight_path), device="cpu")
    model = Network(in_channels=3, out_channels=1, context=True).to(device).eval()
    loaded_state = model.unet.state_dict()
    reusable_keys = {
        key
        for key, value in pretrained.items()
        if key in loaded_state and loaded_state[key].shape == value.shape
    }
    unmatched_keys = sorted(set(pretrained) - reusable_keys)

    sample = torch.linspace(-1.0, 1.0, 256 * 256, dtype=torch.float32).reshape(1, 1, 256, 256)
    x = sample.repeat(1, 3, 1, 1).to(device)
    y = sample.to(device)
    x_end = sample.flip(-1).to(device)
    timesteps = torch.tensor([50], dtype=torch.long, device=device)
    prompt = torch.zeros((1, 1, 768), dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.time()
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        output = model(x, timesteps, y, x_end, adjust=True, prompt_emb=prompt)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    result = {
        "status": "PASS" if output.shape == (1, 1, 256, 256) and torch.isfinite(output).all().item() else "FAIL",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device.index) if device.type == "cuda" else "CPU",
        "official_commit": (EXP_DIR / "commit.txt").read_text().strip(),
        "weight_path": str(weight_path),
        "pretrained_tensor_count": len(pretrained),
        "shape_matched_tensor_count": len(reusable_keys),
        "shape_mismatched_or_unexpected_tensor_count": len(unmatched_keys),
        "unmatched_keys": unmatched_keys,
        "output_shape": list(output.shape),
        "output_finite": bool(torch.isfinite(output).all().item()),
        "output_min": float(output.float().min().cpu()),
        "output_max": float(output.float().max().cpu()),
        "elapsed_seconds": time.time() - started,
        "peak_device_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
