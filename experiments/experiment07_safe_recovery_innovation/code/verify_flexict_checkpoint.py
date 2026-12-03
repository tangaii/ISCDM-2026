#!/usr/bin/env python3
"""Strictly validate the pinned official FlexiCT-3D safetensors checkpoint."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


EXP = Path(__file__).resolve().parents[1]
VENDOR = EXP / "vendor/flexict"
sys.path.insert(0, str(VENDOR))
from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS
from flexi_ct.models import flexi_ct_backbone_base


def main() -> int:
    checkpoint = EXP / "recovery/official_weights/flexict/FlexiCT-3D.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    torch.set_num_threads(2)
    started = time.monotonic()
    state = load_file(str(checkpoint), device="cpu")
    backbone = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
    backbone_state = {key[len("backbone."):]: value for key, value in state.items() if key.startswith("backbone.")}
    loaded = backbone.load_state_dict(backbone_state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"strict state mismatch: {loaded}")
    result = {"status": "COMPLETE", "checkpoint": str(checkpoint),
              "repo_revision": "c1193169378523b7aa560c8fa620857f1808cf4e",
              "strict_state_load": True, "missing_keys": loaded.missing_keys,
              "unexpected_keys": loaded.unexpected_keys,
              "embedding_dimension": backbone.embed_dim,
              "elapsed_seconds": time.monotonic() - started,
              "thread_limit": torch.get_num_threads()}
    out = EXP / "runs/G0_recovery/flexict_checkpoint_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
