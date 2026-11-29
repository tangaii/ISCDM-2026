"""Official AEGIS import, model construction, and checkpoint-load probe."""
from __future__ import annotations
import hashlib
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

import torch
from cldm.model import create_model, load_state_dict

CONFIG = SOURCE / "CADE_utils" / "z2_my_cldm_v15.yaml"
CKPT = ROOT / "weights" / "CADE.ckpt"
OUT = ROOT / "cade_official_model_probe.json"

start = time.time()
report = {
    "status": "RUNNING",
    "config": str(CONFIG),
    "checkpoint": str(CKPT),
    "clip_path": os.environ["AEGIS_CLIP_PATH"],
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
}
try:
    model = create_model(str(CONFIG)).eval()
    report["model_construct_sec"] = time.time() - start
    state = load_state_dict(str(CKPT), location="cpu")
    report["checkpoint_keys"] = len(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    report["missing_keys"] = list(missing)
    report["unexpected_keys"] = list(unexpected)
    report["parameter_count"] = sum(p.numel() for p in model.parameters())
    report["model_dtype"] = str(next(model.parameters()).dtype)
    report["status"] = "COMPLETE"
except Exception as exc:
    report["status"] = "FAILED"
    report["error_type"] = type(exc).__name__
    report["error"] = str(exc)
finally:
    report["elapsed_sec"] = time.time() - start
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
