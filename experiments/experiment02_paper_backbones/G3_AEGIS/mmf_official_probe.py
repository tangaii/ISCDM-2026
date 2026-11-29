"""Load the official AEGIS MMF network and its published weights."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENDOR = ROOT / "vendor"
sys.path[:0] = [str(SOURCE), str(VENDOR)]

import torch

from MMF_UNet.unet3d.model import get_model

CKPT = ROOT / "weights" / "MMF_16_32_64_128.pth"
OUT = ROOT / "mmf_official_probe.json"
start = time.time()
report = {
    "status": "RUNNING",
    "checkpoint": str(CKPT),
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "input_shape_bcdhw": [1, 3, 16, 32, 32],
}
try:
    # MMF_16_32_64_128.pth is the published four-level UNet checkpoint.
    # The repository's default config points at the smaller RefineNet used by
    # a separate training path, so use the checkpoint's own architecture here.
    cfg = {
        "name": "UNet3D",
        "in_channels": 3,
        "out_channels": 1,
        "layer_order": "gcr",
        "f_maps": [16, 32, 64, 128],
        "num_groups": 8,
        "is_segmentation": False,
    }
    model = get_model(cfg).eval()
    raw = torch.load(CKPT, map_location="cpu", weights_only=False)
    state = OrderedDict()
    for key, value in raw.items():
        state[key[7:] if key.startswith("module.") else key] = value
    missing, unexpected = model.load_state_dict(state, strict=False)
    device = torch.device(report["device"])
    model.to(device)
    x = torch.zeros(tuple(report["input_shape_bcdhw"]), dtype=torch.float32, device=device)
    with torch.inference_mode():
        y = model(x)
    report["missing_keys"] = list(missing)
    report["unexpected_keys"] = list(unexpected)
    report["parameter_count"] = sum(p.numel() for p in model.parameters())
    report["output_shape"] = list(y.shape)
    report["output_finite"] = bool(torch.isfinite(y).all().item())
    report["output_min"] = float(y.min().item())
    report["output_max"] = float(y.max().item())
    report["status"] = "COMPLETE"
except Exception as exc:
    report["status"] = "FAILED"
    report["error_type"] = type(exc).__name__
    report["error"] = str(exc)
finally:
    report["elapsed_sec"] = time.time() - start
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
