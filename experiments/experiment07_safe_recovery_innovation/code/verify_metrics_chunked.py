#!/usr/bin/env python3
"""Check bounded-memory metrics against the historical E03 full-array path."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
sys.path.insert(0, str(PROJECT / "experiments/experiment03_aorta_generalization/code"))
from common_generation_metrics import generation_metrics as historical_generation_metrics

from metrics_chunked import generation_metrics_chunked


def main() -> int:
    rng = np.random.default_rng(1707)
    target = rng.normal(35.0, 220.0, size=(37, 31, 43)).astype(np.float32)
    prediction = target + rng.normal(0.0, 25.0, size=target.shape).astype(np.float32)
    prediction[0, 0, 0] = 3470.0
    target[-1, -1, -1] = -1130.0
    reference = historical_generation_metrics(prediction, target)
    candidate = generation_metrics_chunked(target, prediction, chunk_depth=9)
    errors = {key: abs(float(candidate[key]) - float(reference[key]))
              for key in ("mae_hu", "psnr_db", "ssim_local_3d")}
    tolerances = {"mae_hu": 1e-5, "psnr_db": 1e-6, "ssim_local_3d": 1e-6}
    passed = all(errors[key] <= tolerances[key] for key in errors)
    result = {"status": "COMPLETE" if passed else "FAILED", "shape": list(target.shape),
              "reference": {key: reference[key] for key in errors},
              "chunked": candidate, "absolute_errors": errors, "tolerances": tolerances,
              "compared_to": str(PROJECT / "experiments/experiment03_aorta_generalization/code/common_generation_metrics.py")}
    output = EXP / "runs/G0_recovery/metric_equivalence.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
