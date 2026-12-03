#!/usr/bin/env python3
"""Download one pinned public Hugging Face checkpoint with resumable writes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    started = time.monotonic()
    retries = 0
    while retries < 2:
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "ISCDM-2026-Experiment07/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(args.url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=30)
            if offset and response.status != 206:
                partial.unlink(missing_ok=True)
                raise RuntimeError(f"server did not honor resume request: HTTP {response.status}")
            mode = "ab" if offset else "wb"
            with partial.open(mode) as stream:
                downloaded = offset
                while True:
                    chunk = response.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    downloaded += len(chunk)
                    stream.flush()
                    if downloaded % (64 * 1024 * 1024) < len(chunk):
                        print(f"downloaded_bytes={downloaded}", flush=True)
                os.fsync(stream.fileno())
            break
        except (OSError, urllib.error.URLError, TimeoutError):
            retries += 1
            if retries >= 2:
                raise
    size = partial.stat().st_size
    if size != args.expected_size:
        raise RuntimeError(f"checkpoint size mismatch: expected {args.expected_size}, got {size}")
    digest = hash_file(partial)
    os.replace(partial, args.output)
    result = {"status": "COMPLETE", "repo": "ricklisz123/FlexiCT-3D", "revision": args.revision,
              "url": args.url, "path": str(args.output), "size_bytes": size, "sha256": digest,
              "retry_count": retries, "elapsed_seconds": time.monotonic() - started,
              "source_license": "CC BY-NC-ND 4.0 as stated in the official Hugging Face model family card"}
    args.result.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.result.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.result)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
