#!/usr/bin/env python3
"""Build the machine-readable cross-group comparison for experiment 02."""

from __future__ import annotations

import json
from pathlib import Path


EXP_DIR = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    if not path.is_file():
        return {"status": "NOT_RUN", "source": str(path)}
    return json.loads(path.read_text(encoding="utf-8"))


def generation_row(name: str, path: Path) -> dict:
    payload = load_json(path)
    mean = payload.get("mean", payload.get("generation_mean", {}))
    return {
        "method": name,
        "status": payload.get("status", "COMPLETE" if "mean" in payload else "NOT_RUN"),
        "mae_hu": mean.get("mae_hu", "NOT_RUN"),
        "psnr_db": mean.get("psnr_db", "NOT_RUN"),
        "ssim_local_3d": mean.get("ssim_local_3d", "NOT_RUN"),
        "source": str(path),
    }


def classification_row(name: str, path: Path) -> dict:
    payload = load_json(path)
    metrics = payload.get(
        "classification_threshold_0_5",
        payload.get(
            "classification_threshold_0.5",
            payload.get("val_metrics_threshold_0_5", {}),
        ),
    )
    calibrated = payload.get(
        "classification_train_calibrated_threshold",
        payload.get(
            "classification_train_calibrated",
            payload.get("val_metrics_train_calibrated_threshold", {}),
        ),
    )
    return {
        "method": name,
        "status": payload.get("status", "NOT_RUN"),
        "auroc": metrics.get("auroc", "NOT_RUN"),
        "accuracy": metrics.get("accuracy", metrics.get("acc", "NOT_RUN")),
        "sensitivity": metrics.get("sensitivity", metrics.get("sen", "NOT_RUN")),
        "specificity": metrics.get("specificity", metrics.get("spe", "NOT_RUN")),
        "f1": metrics.get("f1", "NOT_RUN"),
        "confusion_matrix_tn_fp_fn_tp": metrics.get(
            "confusion_matrix_tn_fp_fn_tp",
            metrics.get("confusion_matrix", "NOT_RUN"),
        ),
        "train_calibrated": calibrated if calibrated else "NOT_RUN",
        "source": str(path),
    }


def main() -> None:
    g1 = EXP_DIR / "G1_CTA_GAN/formal_run/generation_metrics/metrics.json"
    g2 = EXP_DIR / "G2_FlexiCT/runs/seed0/metrics.json"
    g3 = EXP_DIR / "G3_AEGIS/formal_run_hu_fixed/generation_metrics/metrics.json"
    g4 = EXP_DIR / "G4_CMTGF/metrics.json"
    g5 = EXP_DIR / "G5_LCTfound/formal_run/generation_metrics/metrics.json"
    identity = EXP_DIR / "common/identity_baseline/metrics.json"
    final_system = EXP_DIR / "final_selection/val_end_to_end/metrics.json"

    generation = [
        generation_row("Identity NCCT", identity),
        generation_row("G1 CTA-GAN", g1),
        generation_row("G3 AEGIS", g3),
        generation_row("G4 CMTGF-ADAPTED", g4),
        generation_row("G5 LCTfound-ADAPTED", g5),
    ]
    classification = [
        classification_row("G2 FlexiCT NCCT-only", g2),
        classification_row("G4 CMTGF-ADAPTED", g4),
    ]
    final_payload = load_json(final_system)
    output = {
        "protocol": {
            "data": "selected_cases.csv split=train/val only, train=160, val=40",
            "generation": "RAS canonical patient-space volumes, intensity clip [-1000, 3000] HU, local 3-D SSIM 7x7x7",
            "classification": "case-level AUROC and fixed threshold 0.5; train-only Youden threshold retained separately",
            "test_data_used": False,
        },
        "generation": generation,
        "classification": classification,
        "final_system": final_payload,
        "experiment01_reference": {
            "G0_NCCT_only_AUROC_seed0": 0.7525,
            "G3_A_sCTA_only_AUROC_seed0": 0.7525,
            "source": "project summary and experiments/experiment01_challenge4_aegis_baselines/report.md",
        },
    }
    out_path = EXP_DIR / "final_selection/comparison.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
