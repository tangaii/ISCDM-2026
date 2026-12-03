#!/usr/bin/env python3
"""Mirror a safe-runner log's case progress into its registered progress file."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def active_task(registry_path: Path, task_id: str) -> dict | None:
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for task in payload.get("tasks", []):
        if task.get("task_id") == task_id and task.get("active"):
            return task
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()
    pattern = re.compile(r"cache (train|val) (\d+)/(\d+) (\S+) (\S+)")
    last_value = "starting"
    while True:
        task = active_task(args.registry, args.task_id)
        if task is None:
            return 0
        try:
            with args.log.open("rb") as stream:
                stream.seek(max(0, args.log.stat().st_size - 8192))
                text = stream.read().decode("utf-8", errors="replace")
        except OSError:
            text = ""
        matches = list(pattern.finditer(text))
        if matches:
            match = matches[-1]
            last_value = f"cache_{match.group(1)}={match.group(2)}/{match.group(3)}:{match.group(4)}:{match.group(5)}"
            atomic_json(args.progress, {
                "epoch_or_step": last_value,
                "checkpoint_path": task.get("checkpoint_path", ""),
                "task_id": args.task_id,
            })
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
