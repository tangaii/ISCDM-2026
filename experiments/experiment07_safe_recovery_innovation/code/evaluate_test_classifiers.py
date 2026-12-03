#!/usr/bin/env python3
"""Evaluate the finite frozen classifier set on old Test200 after blind inference."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


EXP = Path(__file__).resolve().parents[1]
EVALUATOR = Path(__file__).with_name("evaluate_window_mil.py")
CANDIDATES = {
    "R0_ncct_only": EXP / "runs/G5_diagnosis/classifiers/ncct_central/best.pt",
    "R1_scta_only": EXP / "runs/G5_diagnosis/classifiers/scta_mil/best.pt",
    "R2_deltafusion_central": EXP / "runs/G5_diagnosis/classifiers/fusion_central/best.pt",
    "R3_deltafusion_fullscan_mil": EXP / "runs/G5_diagnosis/classifiers/fusion_mil/best.pt",
    "R4_deltafusion_fullscan_mil_robust": EXP / "runs/G5_diagnosis/classifiers/fusion_mil_robust/best.pt",
}


def main() -> int:
    output_root = EXP / "runs/G5_diagnosis/test200_evaluation"
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, checkpoint in CANDIDATES.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        output_dir = output_root / name
        command = [sys.executable, str(EVALUATOR), "--split", "test",
                   "--checkpoint", str(checkpoint), "--output-dir", str(output_dir),
                   "--device", "cuda:0"]
        completed = subprocess.run(command, cwd=EXP.parents[1], check=False)
        if completed.returncode != 0:
            raise SystemExit(f"classifier evaluation failed for {name}: {completed.returncode}")
        summary = json.loads((output_dir / "test_metrics.json").read_text(encoding="utf-8"))
        summaries[name] = summary
    combined = output_root / "summary.json"
    temporary = combined.with_suffix(".tmp")
    temporary.write_text(json.dumps({"status": "COMPLETE", "candidates": summaries},
                                    indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(combined)
    print(json.dumps({"status": "COMPLETE", "summary": str(combined),
                      "candidates": list(summaries)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
