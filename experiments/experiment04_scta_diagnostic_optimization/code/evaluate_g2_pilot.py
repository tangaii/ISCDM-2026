#!/usr/bin/env python3
"""Compare the two fixed full-aorta pilot folds with their matched G1 R2 folds."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
E04_DIR = CODE_DIR.parent
ROOT = E04_DIR.parents[1]
G1_DIR = E04_DIR / "runs/G1_fold_safe_cv"
G2_DIR = E04_DIR / "runs/G2_full_aorta_fusion"


def main() -> None:
    folds = []
    for fold in (1, 2):
        g2_metrics = json.loads((G2_DIR / f"fold{fold}/metrics.json").read_text())
        g1_metrics = json.loads((G1_DIR / f"fold{fold}/r2_ncct_scta_fusion/metrics.json").read_text())
        g2_predictions = pd.read_csv(G2_DIR / f"fold{fold}/test_predictions.csv")
        g1_predictions = pd.read_csv(G1_DIR / f"fold{fold}/r2_ncct_scta_fusion/test_predictions.csv")
        pair = g2_predictions[["id", "label", "prediction"]].merge(
            g1_predictions[["id", "label", "prediction"]],
            on="id",
            suffixes=("_g2", "_r2"),
            validate="one_to_one",
        )
        if len(pair) != 32 or not pair["label_g2"].equals(pair["label_r2"]):
            raise RuntimeError(f"fold {fold} predictions do not share the fixed outer-test cases/labels")
        g2_error = pair["prediction_g2"].ne(pair["label_g2"])
        r2_error = pair["prediction_r2"].ne(pair["label_r2"])
        folds.append({
            "fold": fold,
            "g2_full_aorta": g2_metrics["metrics_threshold_0_5"],
            "r2_center_crop": g1_metrics["metrics_threshold_0_5"],
            "auroc_delta_g2_minus_r2": g2_metrics["metrics_threshold_0_5"]["auroc"] - g1_metrics["metrics_threshold_0_5"]["auroc"],
            "brier_delta_g2_minus_r2": g2_metrics["metrics_threshold_0_5"]["brier_score"] - g1_metrics["metrics_threshold_0_5"]["brier_score"],
            "g2_only_error_ids": pair.loc[g2_error & ~r2_error, "id"].tolist(),
            "r2_only_error_ids": pair.loc[r2_error & ~g2_error, "id"].tolist(),
            "both_error_ids": pair.loc[g2_error & r2_error, "id"].tolist(),
        })
    summary = {
        "status": "NO_GO_AFTER_PILOT",
        "pre_registered_rule": "stop after two folds if no consistent positive diagnostic signal or if performance materially degrades",
        "folds": folds,
        "decision": "The full-aorta pilot did not show a consistent improvement over matched center-crop R2. Do not spend the remaining folds on this pilot architecture.",
    }
    (G2_DIR / "pilot_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (G2_DIR / "report.md").write_text(
        "# G2 FULL_AORTA_FUSION\n\n"
        "状态：NO_GO_AFTER_PILOT。G0 发现 110/160 训练病例和 26/40 验证病例的主动脉跨度超过 336 mm，因此启动预注册的两折 pilot。\n\n"
        "方案使用全 Z 多窗口、官方 FlexiCT 冻结特征编码器和病例级 masked-attention MIL。病例标签只用于病例级训练。两折均使用 G1 固定外层折及对应 fold-safe sCTA。\n\n"
        "Pilot 与同折 R2 的指标、差值和错误病例见 `pilot_summary.json`。两折没有形成一致的积极诊断信号，按停止规则结束，不扩展至剩余三折。\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
