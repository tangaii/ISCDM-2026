#!/usr/bin/env python3
"""Run one frozen E18 member over the audited old_Test200 cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT = Path("/model/ISCDM-2026").resolve()
E19 = ROOT / "experiments/experiment19_frozen_candidates_historical_evaluation"
E18 = ROOT / "experiments/experiment18_aorta_regional_mil_evidence"
if str(E18 / "code") not in sys.path:
    sys.path.insert(0, str(E18 / "code"))

import numpy as np
import torch

from e18_data import samples
from e18_prediction import load_model, torch_runtime
from e18_settings import DHW, GRID, EMBED_DIM, sha256


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def input_identity(cohort: list[dict]) -> dict:
    case_ids = [sample["case_id"] for sample in cohort]
    labels = [int(sample["row"]["label"]) for sample in cohort]
    if len(case_ids) != 200 or len(set(case_ids)) != 200:
        raise RuntimeError("old_Test200 case identity is incomplete or duplicated")
    if labels.count(1) != 100 or labels.count(0) != 100:
        raise RuntimeError("old_Test200 label balance differs from the audited freeze")
    for sample in cohort:
        if tuple(sample["weights"].shape) != (2, *GRID):
            raise RuntimeError(f"ROI token shape differs for {sample['case_id']}")
        if any(len(bound) != 2 or bound[0] < 0 or bound[1] > size or bound[0] >= bound[1]
               for bound, size in zip(sample["bounds"], DHW, strict=True)):
            raise RuntimeError(f"unexpected crop bounds for {sample['case_id']}")
    return {
        "n": len(cohort),
        "positive": labels.count(1),
        "negative": labels.count(0),
        "case_ids_sha256": hashlib.sha256("\n".join(case_ids).encode()).hexdigest(),
        "labels_sha256": hashlib.sha256(bytes(labels)).hexdigest(),
        "input_dhw": list(DHW),
        "patch_grid": list(GRID),
        "patch_tokens": [GRID[0] * GRID[1] * GRID[2], EMBED_DIM],
        "source_views": "audited NCCT and V5 .npy caches plus old_Test200 ROI token cache",
    }


def run(group: str, seed: int, device_name: str, output: Path) -> None:
    if group not in {"G5", "G8"} or seed not in {503, 1208}:
        raise ValueError("E19 member must be G5/G8 seed503/seed1208")
    torch_runtime()
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("E19 E18 replay requires a BF16 CUDA PPU")
    cohort = samples("test")
    identity = input_identity(cohort)
    selected_preflight = [cohort[i]["case_id"] for i in (0, len(cohort) // 2, len(cohort) - 1)]
    started = time.time()
    model, ref = load_model(group, seed, device)
    rows = []
    model.eval()
    with torch.inference_mode():
        for index, sample in enumerate(cohort):
            images, weights = __import__("e18_data").case_input(sample, device, flips=(), release=True)
            if tuple(images.shape[1:]) != (1, *DHW) or tuple(weights.shape) != GRID:
                raise RuntimeError(f"input shape differs for {sample['case_id']}: {tuple(images.shape)}, {tuple(weights.shape)}")
            with torch.autocast(device.type, dtype=torch.bfloat16):
                pair = model.encode_pair(images[0:1], images[1:2], images[2:3])
                final, global_logit, local_logit = model.logits(pair, weights.unsqueeze(0), dropout=False)
            values = np.asarray([final.item(), global_logit.item(), local_logit.item()], dtype=np.float64)
            if not np.isfinite(values).all():
                raise RuntimeError(f"nonfinite E18 output for {sample['case_id']}")
            probability = float(1.0 / (1.0 + np.exp(-values[0])))
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError(f"invalid probability for {sample['case_id']}")
            row = sample["row"]
            rows.append({
                "case_id": sample["case_id"],
                "label": int(row["label"]),
                "patient_group": row["patient_group"],
                "hospital": row["hospital"],
                "equipment": row["equipment"],
                "spacing_z_mm": float(row["spacing_z"]),
                "logit": float(values[0]),
                "probability": probability,
                "predicted_label_0_5": int(probability >= 0.5),
                "global_logit": float(values[1]),
                "local_logit": float(values[2]),
                "preflight_case": sample["case_id"] in selected_preflight,
                "index": index,
            })
            del images, weights, pair, final, global_logit, local_logit
    if len(rows) != 200 or len({row["case_id"] for row in rows}) != 200:
        raise RuntimeError("member prediction is not exactly 200 unique cases")
    write_jsonl(output, rows)
    write_json(output.with_suffix(".state.json"), {
        "status": "COMPLETE",
        "group": group,
        "seed": seed,
        "device": device_name,
        "weight_path": ref.get("source", str(E18 / "runs" / "full" / group / f"seed{seed}" / "best.pt")),
        "weight_sha256": ref.get("weight_sha256"),
        "prediction_path": str(output),
        "prediction_sha256": sha256(output),
        "cohort_identity": identity,
        "preflight_case_ids": selected_preflight,
        "preflight_forward_included_in_200": True,
        "cases_completed": len(rows),
        "elapsed_seconds": time.time() - started,
        "bf16_autocast": True,
        "training": False,
        "new_Test80_access": False,
    })
    print(json.dumps({"status": "COMPLETE", "group": group, "seed": seed, "cases": len(rows), "output": str(output)}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=("G5", "G8"))
    parser.add_argument("--seed", required=True, type=int, choices=(503, 1208))
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.group, args.seed, args.device, args.output)


if __name__ == "__main__":
    main()
