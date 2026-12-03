#!/usr/bin/env python3
"""Stream a private Drive backup to disk temporarily and verify its SHA256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url-stdin", action="store_true", required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--temporary-path", type=Path, required=True)
    parser.add_argument("--verify-kind", choices=("none", "flexict_mil"), default="none")
    args = parser.parse_args()

    download_url = sys.stdin.readline().strip()
    if not download_url:
        parser.error("missing streamed Drive download reference")
    digest = hashlib.sha256()
    byte_count = 0
    temporary = args.temporary_path
    temporary.parent.mkdir(parents=True, exist_ok=True)
    try:
        request = urllib.request.Request(download_url, headers={"User-Agent": "ISCDM-2026-E07-backup-verifier"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
            while chunk := response.read(8 * 1024 * 1024):
                stream.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        actual_sha256 = digest.hexdigest()
        valid = byte_count == args.expected_size and actual_sha256 == args.expected_sha256
        restoration = {"status": "NOT_REQUESTED"}
        if valid and args.verify_kind == "flexict_mil":
            import torch

            from train_window_mil import AttentionMIL

            payload = torch.load(temporary, map_location="cpu", weights_only=False)
            signature = payload["signature"]
            model = AttentionMIL(int(signature["input_width"]), signature["pooling"])
            model.load_state_dict(payload["model"], strict=True)
            model.eval()
            with torch.inference_mode():
                result = model(torch.zeros((2, int(signature["input_width"])), dtype=torch.float32))
                probability = torch.sigmoid(result)
            if not torch.isfinite(probability).item():
                raise ValueError("restored classifier produced a non-finite smoke output")
            restoration = {"status": "VERIFIED", "strict_state_dict_load": True,
                           "inference_output_finite": True,
                           "input_width": int(signature["input_width"]),
                           "pooling": signature["pooling"]}
            del probability, result, model, payload
        print(json.dumps({"status": "VERIFIED" if valid else "MISMATCH",
                          "bytes": byte_count, "expected_bytes": args.expected_size,
                          "sha256": actual_sha256, "expected_sha256": args.expected_sha256,
                          "restoration": restoration},
                         ensure_ascii=False), flush=True)
        return 0 if valid else 2
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
