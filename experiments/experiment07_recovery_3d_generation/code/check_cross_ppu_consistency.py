"""Compare deterministic inference on the same NCCT across two PPUs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
INFERENCE = EXP / "final_selection"
sys.path.insert(0, str(INFERENCE))

from infer_ncct_only import build_classifier, predict_probability  # noqa: E402
from pipeline import canonical_ncct, generate_madunet_cta, load_generator, sha256  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plain", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    generator_path = (args.config.parent / config["generator"]["checkpoint"]).resolve()
    classifier_path = (args.config.parent / config["classifier"]["checkpoint"]).resolve()
    if sha256(generator_path) != config["generator"]["sha256"]:
        raise RuntimeError("generator checkpoint hash mismatch")
    if sha256(classifier_path) != config["classifier"]["sha256"]:
        raise RuntimeError("classifier checkpoint hash mismatch")

    image, ncct_xyz, spacing = canonical_ncct(args.plain)
    generator = load_generator(generator_path, device,
                               architecture=config["generator"].get("architecture", "cta_gan"))
    classifier_mode = config["classifier"]["mode"]
    classifier = build_classifier(classifier_path, classifier_mode, device)
    started = time.monotonic()
    scta_xyz = generate_madunet_cta(
        generator, ncct_xyz, spacing, device,
        config["inference"]["generator_batch_size"],
        config["inference"].get("generator_stride", 64),
    )
    if scta_xyz.shape != ncct_xyz.shape or not np.isfinite(scta_xyz).all():
        raise ValueError("cross-PPU generated volume is invalid")
    probability = predict_probability(classifier, classifier_mode, ncct_xyz, scta_xyz,
                                      spacing, device)
    digest = hashlib.sha256(np.ascontiguousarray(scta_xyz, dtype=np.float32).tobytes()).hexdigest()
    record = {
        "case_id": args.plain.name.removesuffix("_plain_0000.nii.gz"),
        "plain_sha256": sha256(args.plain),
        "generator_sha256": config["generator"]["sha256"],
        "classifier_sha256": config["classifier"]["sha256"],
        "scta_float32_sha256": digest,
        "probability": probability,
        "device": args.device,
        "elapsed_seconds": time.monotonic() - started,
        "reference_affine": image.affine.tolist(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
