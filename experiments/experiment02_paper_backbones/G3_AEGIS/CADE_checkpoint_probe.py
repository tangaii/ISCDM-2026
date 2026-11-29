"""Read-only structural probe for the official AEGIS CADE checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", default="weights/CADE.ckpt")
    parser.add_argument("--output", default="cade_checkpoint_probe.json")
    args = parser.parse_args()

    started = time.time()
    checkpoint_path = os.path.abspath(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="meta", weights_only=False)
    state_dict = checkpoint.get("state_dict", {}) if isinstance(checkpoint, dict) else {}
    tensor_shapes = {}
    tensor_dtypes = {}
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            tensor_shapes[key] = list(value.shape)
            tensor_dtypes[key] = str(value.dtype)

    digest = hashlib.sha256()
    with open(checkpoint_path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    report = {
        "status": "COMPLETE",
        "checkpoint": checkpoint_path,
        "size_bytes": os.path.getsize(checkpoint_path),
        "sha256": digest.hexdigest(),
        "load_mode": "torch.load(map_location=meta, weights_only=False)",
        "load_elapsed_sec": round(time.time() - started, 3),
        "checkpoint_type": type(checkpoint).__name__,
        "top_level_keys": list(checkpoint) if isinstance(checkpoint, dict) else [],
        "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "global_step": checkpoint.get("global_step") if isinstance(checkpoint, dict) else None,
        "pytorch_lightning_version": checkpoint.get("pytorch-lightning_version") if isinstance(checkpoint, dict) else None,
        "state_dict_key_count": len(state_dict),
        "state_dict_tensor_count": len(tensor_shapes),
        "state_dict_sample_shapes": dict(list(tensor_shapes.items())[:20]),
        "state_dict_sample_dtypes": dict(list(tensor_dtypes.items())[:20]),
        "optimizer_state_count": len(checkpoint.get("optimizer_states", [])) if isinstance(checkpoint, dict) else 0,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
