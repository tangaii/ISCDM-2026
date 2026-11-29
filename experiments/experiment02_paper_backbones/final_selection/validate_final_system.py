#!/usr/bin/env python3
"""Run the selected NCCT-only system on all validation cases and re-score it."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
PROJECT_ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP_DIR / "common"))

from data import load_pair, read_cases  # noqa: E402
from metrics import binary_metrics, generation_metrics, youden_threshold  # noqa: E402
from infer_ncct_to_cta import (  # noqa: E402
    load_classifier,
    load_generator,
    predict_cta,
    predict_probability,
)
import nibabel as nib  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=HERE / "val_end_to_end")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    generator = load_generator(EXP_DIR / "G1_CTA_GAN/formal_run/checkpoints/best.pt", device)
    classifier = load_classifier(
        EXP_DIR / "G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt",
        EXP_DIR / "G2_FlexiCT/weights/FlexiCT-3D.pth",
        device,
    )
    rows = []
    shape_checks = []
    for index, case in enumerate(read_cases(("val",)), start=1):
        reference, canonical, plain, target = load_pair(case)
        prediction = predict_cta(generator, plain, device, max(1, args.batch_size), 256)
        probability, _ = predict_probability(classifier, case.plain_path, device)
        metrics = generation_metrics(prediction, target)
        rows.append({"id": case.case_id, "label": case.label, "probability": probability, **metrics})
        shape_checks.append({
            "id": case.case_id,
            "input_shape": [int(x) for x in reference.shape[:3]],
            "prediction_shape_canonical": [int(x) for x in prediction.shape],
            "affine_finite": bool(np.isfinite(reference.affine).all()),
            "prediction_finite": bool(np.isfinite(prediction).all()),
        })
        print(f"{index}/40 {case.case_id} probability={probability:.6f} MAE={metrics['mae_hu']:.4f}", flush=True)

    train_csv = EXP_DIR / "G2_FlexiCT/runs/seed0/train_case_probabilities.csv"
    train = pd.read_csv(train_csv)
    threshold = youden_threshold(train.label.to_numpy(), train.probability.to_numpy())
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    probabilities = np.asarray([row["probability"] for row in rows], dtype=np.float64)
    generation_keys = ("mae_hu", "psnr_db", "ssim_local_3d")
    result = {
        "status": "COMPLETE",
        "system": "CTA-GAN official generator + FlexiCT-3D NCCT classifier",
        "input_contract": "val/plain NCCT only during prediction; paired CTA loaded only after prediction for scoring",
        "n_cases": len(rows),
        "device": str(device),
        "generation_mean": {key: float(np.mean([row[key] for row in rows])) for key in generation_keys},
        "classification_fixed_0_5": binary_metrics(labels, probabilities, 0.5),
        "classification_train_calibrated": {"threshold_source": "G2 train-only in-sample Youden-J", **binary_metrics(labels, probabilities, threshold)},
        "shape_checks": shape_checks,
        "predictions_csv": str(args.out_dir / "predictions.csv"),
        "protocol": {"intensity_clip_hu": [-1000, 3000], "ssim_window": [7, 7, 7]},
    }
    with (args.out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
