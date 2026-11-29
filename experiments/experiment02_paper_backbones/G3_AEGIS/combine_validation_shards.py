#!/usr/bin/env python3
"""Verify and combine disjoint AEGIS validation shards into one result."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "common"))
from data import read_cases

METRICS = ("mae_hu", "psnr_db", "ssim_local_3d")


def read_shard(directory: Path) -> tuple[dict, list[dict[str, str]]]:
    payload = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    with (directory / "per_case.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if payload.get("val_cases") != len(rows):
        raise ValueError(f"case count mismatch in {directory}")
    return payload, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    shards = [read_shard(path) for path in args.shard]
    if any(payload.get("status") != "PARTIAL" for payload, _ in shards):
        raise ValueError("input directories must contain completed partial validation shards")
    rows = [row for _, shard_rows in shards for row in shard_rows]
    ids = [row["id"] for row in rows]
    expected_ids = [case.case_id for case in read_cases(("val",))]
    if len(rows) != 40 or len(set(ids)) != 40 or set(ids) != set(expected_ids):
        raise ValueError(f"expected 40 unique validation cases, got {len(rows)} rows and {len(set(ids))} ids")
    row_by_id = {row["id"]: row for row in rows}
    rows = [row_by_id[case_id] for case_id in expected_ids]
    for row in rows:
        for metric in METRICS:
            if not math.isfinite(float(row[metric])):
                raise ValueError(f"non-finite {metric} for {row['id']}")

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    first_payload = shards[0][0]
    checkpoint = Path(first_payload["checkpoint"])
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    output = {
        "status": "COMPLETE",
        "paper_model": "AEGIS official CADE + MMF",
        "checkpoint": first_payload["checkpoint"],
        "mmf_checkpoint": first_payload["mmf_checkpoint"],
        "checkpoint_epoch": int(checkpoint_state.get("epoch", -1)),
        "checkpoint_best_epoch": int(checkpoint_state.get("best_epoch", -1)),
        "devices": [payload["device"] for payload, _ in shards],
        "physical_ppus": [payload.get("physical_ppu", "not recorded") for payload, _ in shards],
        "batch_sizes": [payload["batch_size"] for payload, _ in shards],
        "ddim_steps": first_payload["ddim_steps"],
        "guidance_scale": first_payload["guidance_scale"],
        "mmf_patch_depth": first_payload["mmf_patch_depth"],
        "mmf_stride_depth": first_payload["mmf_stride_depth"],
        "seed": first_payload["seed"],
        "val_cases": len(rows),
        "validation_scope": "complete 40-case validation combined from disjoint PPU shards",
        "shard_count": len(shards),
        "shards": [str(path) for path in args.shard],
        "inference_wall_time_sec": max(payload["inference_time_sec"] for payload, _ in shards),
        "mean": {metric: sum(float(row[metric]) for row in rows) / len(rows) for metric in METRICS},
        "protocol": first_payload["protocol"],
        "per_case_csv": str(args.out / "per_case.csv"),
    }
    (args.out / "metrics.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
