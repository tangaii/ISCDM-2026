#!/usr/bin/env python3
"""Evaluate cached CTA-GAN Val40 outputs on the fixed reference aorta ROI."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from metrics_chunked import generation_metrics_roi_chunked


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
G1_CHECKPOINT = EXP / "runs/G1_baseline/ctagan_official_continuation/best.pt"
G2_CACHE = EXP / "runs/G2_madunet/cache/val"
G1_CACHE = EXP / "runs/G4_aorta_refinement/coarse_cache/val"
ROI_CACHE = EXP / "runs/G0_recovery/aorta_roi_cache/val"
OUTPUT = EXP / "runs/G1_baseline/val40_roi_evaluation"
HU_MIN, HU_MAX = -1000.0, 3000.0
EXCLUDED = {"CT202202080242", "CT202208040959"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def selected_val_ids() -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == "val" and row["id"] not in EXCLUDED)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    case_ids = selected_val_ids()
    if len(case_ids) != 40:
        raise RuntimeError(f"expected Val40, found {len(case_ids)}")
    roi_manifest = EXP / "runs/G0_recovery/aorta_roi_cache/val_summary.json"
    if not roi_manifest.is_file():
        raise FileNotFoundError(roi_manifest)
    manifest = json.loads(roi_manifest.read_text())
    if manifest.get("status") != "COMPLETE" or set(manifest.get("cache_cases", [])) != set(case_ids):
        raise RuntimeError("fixed reference ROI manifest does not match the exact Val40 IDs")
    g1_manifest = EXP / "runs/G4_aorta_refinement/coarse_cache/val/summary.json"
    if json.loads(g1_manifest.read_text()).get("status") != "COMPLETE":
        raise RuntimeError("CTA-GAN coarse Val40 cache is incomplete")

    args.output.mkdir(parents=True, exist_ok=True)
    progress = args.output / "progress.json"
    case_log = args.output / "cases.jsonl"
    metrics_dir = args.output / "case_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    generator_hash = sha256(G1_CHECKPOINT)
    roi_manifest_hash = sha256(roi_manifest)
    evaluation_signature = {
        "generator_checkpoint_sha256": generator_hash,
        "roi_manifest_sha256": roi_manifest_hash,
        "g2_cache_manifest_sha256": sha256(EXP / "runs/G2_madunet/cache/val/complete.json"),
        "g1_cache_summary_sha256": sha256(g1_manifest),
        "hu_clip": [HU_MIN, HU_MAX],
    }
    existing_signature_path = args.output / "evaluation_signature.json"
    if existing_signature_path.is_file():
        if json.loads(existing_signature_path.read_text()) != evaluation_signature:
            raise RuntimeError("existing G1 ROI result belongs to a different cache or evaluation protocol")
    else:
        atomic_json(existing_signature_path, evaluation_signature)
    completed_rows = {}
    for case_id in case_ids:
        case_metrics_path = metrics_dir / f"{case_id}.json"
        if case_metrics_path.is_file():
            saved = json.loads(case_metrics_path.read_text())
            if saved.get("evaluation_signature") == evaluation_signature:
                completed_rows[case_id] = saved["metrics"]
    started = time.monotonic()
    for index, case_id in enumerate(case_ids, 1):
        if case_id in completed_rows:
            continue
        cache_path = G2_CACHE / f"{case_id}.npy"
        pred_path = G1_CACHE / f"{case_id}.npy"
        roi_path = ROI_CACHE / f"{case_id}.npy"
        cache_meta = json.loads(cache_path.with_suffix(".json").read_text())
        pred_meta = json.loads(pred_path.with_suffix(".json").read_text())
        if (cache_meta.get("status") != "COMPLETE" or pred_meta.get("status") != "COMPLETE"
                or pred_meta.get("checkpoint_sha256") != generator_hash
                or pred_meta.get("mADUNet_cache_sha256") != cache_meta.get("cache_sha256")
                or pred_path.stat().st_size != pred_meta.get("output_bytes")):
            raise RuntimeError(f"incompatible cached CTA-GAN output for {case_id}")

        source_target = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        prediction = np.load(pred_path, mmap_mode="r", allow_pickle=False)
        roi = np.load(roi_path, mmap_mode="r", allow_pickle=False)
        if source_target.shape[1:] != prediction.shape or prediction.shape != roi.shape:
            raise RuntimeError(f"shape mismatch for {case_id}")
        target_hu = np.asarray(source_target[1], dtype=np.float32) * (HU_MAX - HU_MIN) + HU_MIN
        prediction_hu = np.asarray(prediction, dtype=np.float32) * (HU_MAX - HU_MIN) + HU_MIN
        metrics = generation_metrics_roi_chunked(target_hu, prediction_hu, roi)
        row = {"case_id": case_id, **metrics}
        atomic_json(metrics_dir / f"{case_id}.json",
                    {"evaluation_signature": evaluation_signature, "metrics": row})
        completed_rows[case_id] = row
        atomic_json(progress, {"status": "RUNNING", "completed_cases": index,
                               "expected_cases": len(case_ids), "current_case": case_id,
                               "g1_checkpoint_sha256": pred_meta["checkpoint_sha256"]})
        for path in (cache_path, pred_path, roi_path):
            if hasattr(os, "posix_fadvise"):
                try:
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass
        del source_target, prediction, roi, target_hu, prediction_hu
        print(json.dumps({"progress": f"{len(completed_rows)}/{len(case_ids)}", **row}, ensure_ascii=False), flush=True)

    rows = [completed_rows[case_id] for case_id in case_ids]
    with case_log.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    summary = {
        "status": "COMPLETE",
        "generator": "CTA-GAN G1-B best checkpoint",
        "generator_checkpoint": str(G1_CHECKPOINT.relative_to(EXP)),
        "generator_checkpoint_sha256": generator_hash,
        "evaluation_data": "Val40",
        "reference_roi": "fixed TotalSegmentator 2.11.0 CTA-derived aorta proxy; reference-only",
        "reference_roi_manifest_sha256": roi_manifest_hash,
        "hu_clip": [HU_MIN, HU_MAX],
        "psnr_dynamic_range_hu": HU_MAX - HU_MIN,
        "ssim": "7x7x7 local windows with 3-voxel halo; valid ROI voxels select SSIM centres",
        "case_aggregation": "patient-equal macro mean",
        "cases": len(rows),
        "roi_mae_hu": float(np.mean([row["roi_mae_hu"] for row in rows])),
        "roi_psnr_db": float(np.mean([row["roi_psnr_db"] for row in rows])),
        "roi_ssim_local_3d": float(np.mean([row["roi_ssim_local_3d"] for row in rows])),
        "roi_voxel_count_total": int(sum(row["roi_voxel_count"] for row in rows)),
        "roi_ssim_window_centres_total": int(sum(row["roi_ssim_window_centres"] for row in rows)),
        "elapsed_seconds": time.monotonic() - started,
    }
    atomic_json(args.output / "summary.json", summary)
    atomic_json(progress, {"status": "COMPLETE", "completed_cases": len(rows),
                           "expected_cases": len(case_ids), "summary": summary})
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
