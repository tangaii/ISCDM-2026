#!/usr/bin/env python3
"""Resume a large Hugging Face artifact with independently verified ranges."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path


def fetch(url: str, start: int, end: int, out: Path, retries: int) -> tuple[int, int, int]:
    expected = end - start + 1
    tmp = out.with_name(f"{out.name}.part-{start}-{end}")
    if tmp.exists() and tmp.stat().st_size == expected:
        return start, end, expected
    for attempt in range(1, retries + 1):
        command = [
            "curl", "-L", "--fail", "--silent", "--show-error",
            "--retry", "2", "--connect-timeout", "60", "--max-time", "900",
            "-r", f"{start}-{end}", "-o", str(tmp), url,
        ]
        try:
            subprocess.run(command, check=True)
            size = tmp.stat().st_size
            if size == expected:
                return start, end, size
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
        if attempt < retries:
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"range {start}-{end} failed after {retries} attempts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--chunk-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(args.size - 1, start + args.chunk_bytes - 1)) for start in range(0, args.size, args.chunk_bytes)]
    manifest = args.out.with_suffix(args.out.suffix + ".manifest.json")
    manifest.write_text(json.dumps({"url": args.url, "size": args.size, "chunk_bytes": args.chunk_bytes, "ranges": ranges}, indent=2) + "\n")
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, args.url, start, end, args.out, args.retries) for start, end in ranges]
        for future in concurrent.futures.as_completed(futures):
            start, end, size = future.result()
            completed += 1
            print(json.dumps({"completed": completed, "total": len(ranges), "start": start, "end": end, "bytes": size}), flush=True)
    with args.out.open("wb") as output:
        for start, end in ranges:
            part = args.out.with_name(f"{args.out.name}.part-{start}-{end}")
            if part.stat().st_size != end - start + 1:
                raise RuntimeError(f"bad part size for {part}")
            with part.open("rb") as source:
                while True:
                    data = source.read(8 * 1024 * 1024)
                    if not data:
                        break
                    output.write(data)
    if args.out.stat().st_size != args.size:
        raise RuntimeError(f"assembled size {args.out.stat().st_size} != {args.size}")
    print(json.dumps({"status": "COMPLETE", "output": str(args.out), "bytes": args.out.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
