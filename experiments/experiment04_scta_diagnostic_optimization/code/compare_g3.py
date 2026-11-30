#!/usr/bin/env python3
"""Pair G2-C with the audited E03 G2-B validation rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
E04 = HERE.parents[1]
ROOT = E04.parents[1]
G2B = ROOT / "experiments/experiment03_aorta_generalization/runs/G2_ctagan_refine/E03_G2-B_best/full_val/per_case.csv"
G2C = E04 / "runs/G3_ctagan_refine/G2-C/full_val/per_case.csv"
OUT = E04 / "runs/G3_ctagan_refine/G2-C/comparison_vs_G2-B.json"


def main() -> None:
    left = pd.read_csv(G2B).rename(columns={"mae_hu": "g2b_mae", "psnr_db": "g2b_psnr", "ssim_local_3d": "g2b_ssim"})
    right = pd.read_csv(G2C).rename(columns={"mae_hu": "g2c_mae", "psnr_db": "g2c_psnr", "ssim_local_3d": "g2c_ssim"})
    frame = left[["id", "label", "g2b_mae", "g2b_psnr", "g2b_ssim"]].merge(right[["id", "g2c_mae", "g2c_psnr", "g2c_ssim"]], on="id", validate="one_to_one")
    result = {
        "status": "COMPLETE",
        "n": int(len(frame)),
        "mean": {
            "g2b": {key: float(frame[key].mean()) for key in ("g2b_mae", "g2b_psnr", "g2b_ssim")},
            "g2c": {key: float(frame[key].mean()) for key in ("g2c_mae", "g2c_psnr", "g2c_ssim")},
            "delta_g2c_minus_g2b": {"mae": float((frame.g2c_mae - frame.g2b_mae).mean()), "psnr": float((frame.g2c_psnr - frame.g2b_psnr).mean()), "ssim": float((frame.g2c_ssim - frame.g2b_ssim).mean())},
        },
        "paired_case_counts": {
            "mae_improved": int((frame.g2c_mae < frame.g2b_mae).sum()),
            "psnr_improved": int((frame.g2c_psnr > frame.g2b_psnr).sum()),
            "ssim_improved": int((frame.g2c_ssim > frame.g2b_ssim).sum()),
            "all_three_improved": int(((frame.g2c_mae < frame.g2b_mae) & (frame.g2c_psnr > frame.g2b_psnr) & (frame.g2c_ssim > frame.g2b_ssim)).sum()),
        },
        "per_case": frame.assign(mae_delta=frame.g2c_mae-frame.g2b_mae, psnr_delta=frame.g2c_psnr-frame.g2b_psnr, ssim_delta=frame.g2c_ssim-frame.g2b_ssim).to_dict(orient="records"),
        "roi": "No reliable aortic mask was available. ROI metrics are not reported.",
        "selection_rule": "Keep G2-B unless full-image metrics improve clearly and consistently with no key-structure regression.",
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "n", "mean", "paired_case_counts")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
