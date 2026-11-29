"""One-slice CADE sampling probe using the official AEGIS model."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENDOR = ROOT / "vendor"
sys.path[:0] = [str(SOURCE), str(VENDOR)]
os.environ.setdefault("AEGIS_CLIP_PATH", str(ROOT / "weights" / "clip-vit-large-patch14"))

import einops
import numpy as np
import torch

from cldm.ddim_hacked import DDIMSampler
from cldm.model import create_model, load_state_dict

OUT = ROOT / "cade_official_forward_probe.json"
CONFIG = SOURCE / "CADE_utils" / "z2_my_cldm_v15.yaml"
CKPT = ROOT / "weights" / "CADE.ckpt"

report = {
    "status": "RUNNING",
    "config": str(CONFIG),
    "checkpoint": str(CKPT),
    "clip_path": os.environ["AEGIS_CLIP_PATH"],
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "input_shape_bchw": [1, 3, 64, 64],
    "ddim_steps": 1,
}
start = time.time()
try:
    device = torch.device(report["device"])
    model = create_model(str(CONFIG)).eval()
    state = load_state_dict(str(CKPT), location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    report["missing_keys"] = list(missing)
    report["unexpected_keys"] = list(unexpected)
    del state
    model.to(device)
    sampler = DDIMSampler(model)
    control = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=device)
    model.control_scales = [1.0] * 13
    with torch.inference_mode():
        context = model.get_learned_conditioning(["transverse plane"])
        cond = {"c_concat": [control], "c_crossattn": [context]}
        samples, _ = sampler.sample(
            S=1,
            batch_size=1,
            shape=(4, 8, 8),
            conditioning=cond,
            verbose=False,
            eta=0.0,
            unconditional_guidance_scale=1.0,
            unconditional_conditioning=None,
        )
        decoded = model.decode_first_stage(samples)
    report["context_shape"] = list(context.shape)
    report["latent_shape"] = list(samples.shape)
    report["decoded_shape"] = list(decoded.shape)
    report["decoded_finite"] = bool(torch.isfinite(decoded).all().item())
    report["decoded_min"] = float(decoded.min().item())
    report["decoded_max"] = float(decoded.max().item())
    report["status"] = "COMPLETE"
except Exception as exc:
    report["status"] = "FAILED"
    report["error_type"] = type(exc).__name__
    report["error"] = str(exc)
finally:
    report["elapsed_sec"] = time.time() - start
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
