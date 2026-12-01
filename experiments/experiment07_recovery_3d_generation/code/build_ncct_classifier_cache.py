"""Prepare one shared, source-tracked NCCT classifier cache for development."""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiment import CACHE, PROTOCOL, dev_cases, sha256, write_json
from pipeline import WINDOW_NCCT, classifier_views
from prepare import native, install


def build_one(case_id: str, row: dict) -> dict:
    folder = CACHE / "classifier_ncct"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{case_id}.npy"
    metadata = output.with_suffix(".json")
    signature = {
        "case_id": case_id,
        "plain_sha256": row["plain"]["sha256"],
        "preprocess_code_sha256": sha256(Path(__file__)),
        "pipeline_code_sha256": sha256(Path(__file__).resolve().parents[1] / "final_selection/pipeline.py"),
        "protocol_sha256": sha256(PROTOCOL),
        "window_hu": list(WINDOW_NCCT),
        "input": "NCCT only",
    }
    if output.is_file() and metadata.is_file():
        record = __import__("json").loads(metadata.read_text(encoding="utf-8"))
        if record.get("signature") == signature and record.get("cache_sha256") == sha256(output):
            return {"case_id": case_id, "status": "REUSED"}
    plain = native(case_id, "plain").transpose(2, 1, 0)
    norm, raw, pad = classifier_views(plain, row["plain"]["canonical_spacing_mm"], WINDOW_NCCT)
    install(output, np.stack((norm, raw)))
    write_json(metadata, {"signature": signature, "padding_dhw": pad.tolist(), "cache_sha256": sha256(output)})
    return {"case_id": case_id, "status": "BUILT"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cases = dev_cases()
    output = CACHE / "classifier_ncct"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "build_status.json", {
        "status": "RUNNING", "n": len(cases), "input": "NCCT only",
        "source_audit_sha256": sha256(Path(__file__).resolve().parents[1] / "runs/G0_audit/audit.json"),
    })
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(build_one, case_id, row) for case_id, row in sorted(cases.items())]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 20 == 0 or index == len(futures):
                print(f"NCCT classifier cache {index}/{len(futures)}", flush=True)
    write_json(output / "metadata.json", {
        "status": "COMPLETE", "n": len(cases), "ids": sorted(cases),
        "source_audit_sha256": sha256(Path(__file__).resolve().parents[1] / "runs/G0_audit/audit.json"),
        "preprocessing": "canonical RAS, physical 1.5 mm crop, NCCT [-1000,1000] HU, z-score, center-pad to FlexiCT (224,160,160)",
        "code_sha256": sha256(Path(__file__)), "pipeline_sha256": sha256(Path(__file__).resolve().parents[1] / "final_selection/pipeline.py"),
        "cases": results,
    })
    write_json(output / "build_status.json", {"status": "COMPLETE", "n": len(cases), "input": "NCCT only"})


if __name__ == "__main__":
    main()
