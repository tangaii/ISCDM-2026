#!/usr/bin/env python3
"""Paired patient-level comparison of complete fixed-ROI generation summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d")


def load_cases(path: Path) -> dict[str, dict[str, float]]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("status") != "COMPLETE":
        raise ValueError(f"incomplete ROI evaluation summary: {path}")
    cases = summary.get("generation_metrics_by_case")
    if not isinstance(cases, dict) or not cases:
        raise ValueError(f"missing per-patient ROI metrics: {path}")
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()

    baseline = load_cases(args.baseline)
    candidate = load_cases(args.candidate)
    if set(baseline) != set(candidate):
        raise ValueError("candidate and baseline must contain the same fixed ROI patients")
    case_ids = sorted(baseline)
    rng = np.random.default_rng(1707)
    result = {
        "status": "COMPLETE",
        "comparison": "paired patient bootstrap on a fixed identical reference ROI",
        "delta_direction": "candidate_minus_baseline; lower MAE and higher PSNR/SSIM are better",
        "cases": len(case_ids),
        "bootstrap_draws": args.bootstrap_draws,
        "seed": 1707,
        "metrics": {},
    }
    indices = rng.integers(0, len(case_ids), size=(args.bootstrap_draws, len(case_ids)))
    for metric in METRICS:
        base_values = np.asarray([baseline[case_id][metric] for case_id in case_ids], dtype=np.float64)
        candidate_values = np.asarray([candidate[case_id][metric] for case_id in case_ids], dtype=np.float64)
        deltas = candidate_values - base_values
        bootstrap = deltas[indices].mean(axis=1)
        result["metrics"][metric] = {
            "baseline_mean": float(base_values.mean()),
            "candidate_mean": float(candidate_values.mean()),
            "paired_delta_candidate_minus_baseline": float(deltas.mean()),
            "paired_bootstrap_ci95": [float(np.quantile(bootstrap, 0.025)),
                                       float(np.quantile(bootstrap, 0.975))],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
