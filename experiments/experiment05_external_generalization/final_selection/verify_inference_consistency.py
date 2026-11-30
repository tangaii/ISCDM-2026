"""Compare one NCCT-only inference across PPUs and generator slice batches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from infer_ncct_only import build_classifier, case_files, predict_probability, sha256
from pipeline import canonical_ncct, generate_cta, load_generator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("frozen_config.json"))
    parser.add_argument("--plain-dir", type=Path, required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("consistency_check.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("two visible PPUs are required for the consistency check")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("external_evaluation_status") not in {"MODEL_FROZEN", "FROZEN_PREDICTIONS_ONLY"}:
        raise RuntimeError("models must be frozen before consistency testing")
    generator_path = args.config.parent / config["generator"]["checkpoint"]
    classifier_path = args.config.parent / config["classifier"]["checkpoint"]
    if sha256(generator_path) != config["generator"]["sha256"] or sha256(classifier_path) != config["classifier"]["sha256"]:
        raise RuntimeError("frozen checkpoint hash mismatch")
    cases = case_files(args.plain_dir)
    case_id = args.case_id or sorted(cases)[0]
    source = cases[case_id]
    _, ncct, spacing = canonical_ncct(source)
    mode = config["classifier"]["mode"]
    batch_size = int(config["inference"]["generator_batch_size"])
    results = {}

    for device_index in (0, 1):
        device = torch.device(f"cuda:{device_index}")
        torch.cuda.set_device(device)
        generator = load_generator(generator_path, device)
        classifier = build_classifier(classifier_path, mode, device)
        prediction = generate_cta(generator, ncct, device, batch_size, ("direct",), amp=True)["direct"]
        probability = predict_probability(classifier, mode, ncct, prediction, spacing, device)
        results[f"ppu{device_index}"] = {"scta": prediction, "probability": probability}
        del generator, classifier
        torch.cuda.empty_cache()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    generator = load_generator(generator_path, device)
    classifier = build_classifier(classifier_path, mode, device)
    single_prediction = generate_cta(generator, ncct, device, 1, ("direct",), amp=True)["direct"]
    single_probability = predict_probability(classifier, mode, ncct, single_prediction, spacing, device)

    device_delta = np.abs(results["ppu0"]["scta"] - results["ppu1"]["scta"])
    batch_delta = np.abs(results["ppu0"]["scta"] - single_prediction)
    record = {
        "status": "COMPLETE",
        "case_id": case_id,
        "input": str(source),
        "input_sha256": sha256(source),
        "generator_checkpoint_sha256": sha256(generator_path),
        "classifier_checkpoint_sha256": sha256(classifier_path),
        "ppu0_vs_ppu1_scta_max_abs_hu": float(device_delta.max()),
        "ppu0_vs_ppu1_scta_mean_abs_hu": float(device_delta.mean(dtype=np.float64)),
        "ppu0_vs_single_slice_batch_scta_max_abs_hu": float(batch_delta.max()),
        "probability_ppu0": results["ppu0"]["probability"],
        "probability_ppu1": results["ppu1"]["probability"],
        "probability_single_slice_batch": single_probability,
        "probability_ppu_max_abs_delta": abs(results["ppu0"]["probability"] - results["ppu1"]["probability"]),
        "probability_batch_max_abs_delta": abs(results["ppu0"]["probability"] - single_probability),
        "generator_slice_batch_sizes": [batch_size, 1],
    }
    numeric_values = [value for key, value in record.items()
                      if key.endswith("_hu") or key.startswith("probability_")]
    if not np.isfinite(numeric_values).all():
        raise RuntimeError("non-finite consistency result")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
