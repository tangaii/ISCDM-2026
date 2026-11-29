#!/usr/bin/env python3
"""Create paired validation comparisons for the fixed generation protocol."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]


def read_metrics(path: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = {"id", "label", "mae_hu", "psnr_db", "ssim_local_3d"}
    missing = expected - set(frame.columns)
    if missing:
        raise RuntimeError(f"{path} missing {sorted(missing)}")
    return frame[["id", "label", "mae_hu", "psnr_db", "ssim_local_3d"]].rename(
        columns={"mae_hu": f"{name}_mae", "psnr_db": f"{name}_psnr", "ssim_local_3d": f"{name}_ssim"}
    )


def compare(candidate_name: str, candidate_path: Path, baseline: pd.DataFrame, identity: pd.DataFrame) -> dict:
    candidate = read_metrics(candidate_path, candidate_name)
    merged = baseline.merge(identity, on=["id", "label"], how="inner", validate="one_to_one").merge(candidate, on=["id", "label"], how="inner", validate="one_to_one")
    if len(merged) != 40 or merged["id"].nunique() != 40:
        raise RuntimeError(f"{candidate_name} alignment has {len(merged)} rows")
    merged[f"{candidate_name}_mae_delta_vs_identity"] = merged[f"{candidate_name}_mae"] - merged["identity_mae"]
    merged[f"{candidate_name}_ssim_delta_vs_identity"] = merged[f"{candidate_name}_ssim"] - merged["identity_ssim"]
    merged[f"{candidate_name}_mae_delta_vs_e02"] = merged[f"{candidate_name}_mae"] - merged["e02_mae"]
    merged[f"{candidate_name}_ssim_delta_vs_e02"] = merged[f"{candidate_name}_ssim"] - merged["e02_ssim"]
    metrics = {}
    for metric, direction in (("mae", "lower"), ("psnr", "higher"), ("ssim", "higher")):
        values = merged[f"{candidate_name}_{metric}"]
        metrics[metric] = {
            "mean": float(values.mean()),
            "vs_identity_mean_delta": float((values - merged[f"identity_{metric}"]).mean()),
            "vs_e02_mean_delta": float((values - merged[f"e02_{metric}"]).mean()),
            "improved_cases_vs_identity": int((values < merged[f"identity_{metric}"]).sum()) if direction == "lower" else int((values > merged[f"identity_{metric}"]).sum()),
            "improved_cases_vs_e02": int((values < merged[f"e02_{metric}"]).sum()) if direction == "lower" else int((values > merged[f"e02_{metric}"]).sum()),
        }
    rows = []
    for _, row in merged.iterrows():
        rows.append({
            "id": str(row["id"]),
            "label": int(row["label"]),
            "candidate_mae": float(row[f"{candidate_name}_mae"]),
            "candidate_psnr": float(row[f"{candidate_name}_psnr"]),
            "candidate_ssim": float(row[f"{candidate_name}_ssim"]),
            "e02_mae": float(row["e02_mae"]),
            "e02_psnr": float(row["e02_psnr"]),
            "e02_ssim": float(row["e02_ssim"]),
            "identity_mae": float(row["identity_mae"]),
            "identity_psnr": float(row["identity_psnr"]),
            "identity_ssim": float(row["identity_ssim"]),
            "mae_delta_vs_e02": float(row[f"{candidate_name}_mae_delta_vs_e02"]),
            "ssim_delta_vs_e02": float(row[f"{candidate_name}_ssim_delta_vs_e02"]),
        })
    hardest_improvement = sorted(rows, key=lambda item: item["mae_delta_vs_e02"])[:3]
    largest_decline = sorted(rows, key=lambda item: item["mae_delta_vs_e02"], reverse=True)[:3]
    grouped = {}
    for label, group in merged.groupby("label"):
        label_name = "positive" if int(label) == 1 else "negative"
        grouped[label_name] = {
            "n": int(len(group)),
            "mae": float(group[f"{candidate_name}_mae"].mean()),
            "psnr": float(group[f"{candidate_name}_psnr"].mean()),
            "ssim": float(group[f"{candidate_name}_ssim"].mean()),
            "mae_delta_vs_e02": float((group[f"{candidate_name}_mae"] - group["e02_mae"]).mean()),
            "ssim_delta_vs_e02": float((group[f"{candidate_name}_ssim"] - group["e02_ssim"]).mean()),
        }
    return {"name": candidate_name, "n": 40, "metrics": metrics, "by_label": grouped, "largest_improvements_by_mae": hardest_improvement, "largest_declines_by_mae": largest_decline, "per_case": rows}


def main() -> None:
    identity = read_metrics(PROJECT_ROOT / "experiments/experiment02_paper_backbones/common/identity_baseline/per_case.csv", "identity")
    baseline = read_metrics(EXP_DIR / "runs/G2_ctagan_refine/E02_CTA_GAN/full_val/per_case.csv", "e02")
    output = {"status": "COMPLETE", "protocol": "E03 ctagan_eval and common_generation_metrics, 40-case val", "comparisons": {}}
    for name in ("E03_G2-A_best", "E03_G2-B_best"):
        path = EXP_DIR / "runs/G2_ctagan_refine" / name / "full_val/per_case.csv"
        if path.is_file():
            output["comparisons"][name] = compare(name, path, baseline, identity)
    (EXP_DIR / "runs/G2_ctagan_refine/generation_comparison.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
