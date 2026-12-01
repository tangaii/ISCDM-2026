"""Export tensor-only model states from locally trained recovery checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_state(checkpoint: Path, key: str) -> dict[str, torch.Tensor]:
    # These checkpoints were created by the local training scripts in this experiment.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved.get(key)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{checkpoint} does not contain a non-empty {key!r} state")
    plain_state = dict(state.items())
    if not all(torch.is_tensor(value) for value in plain_state.values()):
        raise TypeError(f"{checkpoint} {key!r} state contains non-tensor values")
    return plain_state


def atomic_save(payload: dict, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to replace existing inference weights: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator-checkpoint", type=Path)
    parser.add_argument("--classifier-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generator-epoch", type=int)
    parser.add_argument("--classifier-epoch", type=int, required=True)
    parser.add_argument("--prefix", default="g1")
    args = parser.parse_args()

    if not args.prefix or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_" for character in args.prefix):
        raise ValueError("--prefix must contain only lowercase letters, digits, and underscores")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    classifier_state = tensor_state(args.classifier_checkpoint, "model")
    classifier_output = args.output_dir / f"{args.prefix}_deltafusion_classifier.pt"
    atomic_save({"model": classifier_state}, classifier_output)

    manifest = {
        "status": "COMPLETE",
        "weights_only": True,
        "classifier": {
            "training_checkpoint": str(args.classifier_checkpoint),
            "training_checkpoint_sha256": sha256(args.classifier_checkpoint),
            "selected_epoch": args.classifier_epoch,
            "inference_checkpoint": str(classifier_output),
            "inference_checkpoint_sha256": sha256(classifier_output),
            "tensor_count": len(classifier_state),
        },
        "safe_load": "Exported checkpoints contain only string-keyed tensor states and load with torch.load(weights_only=True).",
    }
    if args.generator_checkpoint is not None:
        if args.generator_epoch is None:
            raise ValueError("--generator-epoch is required with --generator-checkpoint")
        generator_state = tensor_state(args.generator_checkpoint, "generator")
        generator_output = args.output_dir / f"{args.prefix}_madunet_generator.pt"
        atomic_save({"generator": generator_state}, generator_output)
        manifest["generator"] = {
            "training_checkpoint": str(args.generator_checkpoint),
            "training_checkpoint_sha256": sha256(args.generator_checkpoint),
            "selected_epoch": args.generator_epoch,
            "inference_checkpoint": str(generator_output),
            "inference_checkpoint_sha256": sha256(generator_output),
            "tensor_count": len(generator_state),
        }
    manifest_path = args.output_dir / f"{args.prefix}_inference_weights_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
