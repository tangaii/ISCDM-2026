#!/usr/bin/env python3
"""Stage two PPU tasks, record cgroup/PPU resources, and leave no workers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/model/ISCDM-2026").resolve()
E19 = ROOT / "experiments/experiment19_frozen_candidates_historical_evaluation"
CODE = E19 / "code"
RUNS = E19 / "runs"
RESULTS = E19 / "results"


def cgroup_paths() -> tuple[Path, Path, Path, Path]:
    base = Path("/sys/fs/cgroup/memory")
    if (base / "memory.usage_in_bytes").exists():
        return base / "memory.usage_in_bytes", base / "memory.limit_in_bytes", base / "memory.stat", base / "memory.failcnt"
    return base / "memory.current", base / "memory.max", base / "memory.stat", base / "memory.events"


def read_int(path: Path) -> int | None:
    try:
        value = path.read_text().strip()
        return int(value) if value.isdigit() else None
    except OSError:
        return None


def memory_snapshot() -> dict:
    current, limit, stat, events = cgroup_paths()
    values = {}
    try:
        for line in stat.read_text().splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            key, value = parts[:2]
            values[key] = int(value)
    except OSError:
        pass
    event_values = {}
    try:
        for line in events.read_text().splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            key, value = parts[:2]
            event_values[key] = int(value)
    except OSError:
        pass
    return {
        "current": read_int(current),
        "limit": read_int(limit),
        "anon": values.get("rss", values.get("anon")),
        "file": values.get("cache", values.get("file")),
        "failcnt": read_int(events) if events.name == "memory.failcnt" else event_values.get("oom_kill", 0),
        "oom_kill": event_values.get("oom_kill", 0),
    }


def gpu_snapshot() -> dict:
    command = ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return {}
    values = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        values[parts[0]] = {"name": parts[1], "used_mib": float(parts[2]), "total_mib": float(parts[3]), "utilization_gpu": float(parts[4])}
    return values


def disk_available() -> int:
    return int(os.statvfs(ROOT).f_bavail) * int(os.statvfs(ROOT).f_frsize or os.statvfs(ROOT).f_bsize)


def snapshot(active: dict) -> dict:
    return {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "active": active, "memory": memory_snapshot(), "gpu": gpu_snapshot(), "disk_available_bytes": disk_available()}


def start_task(group: str, seed: int, gpu: int, log_path: Path) -> subprocess.Popen:
    output = RUNS / "members" / f"{group}_seed{seed}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "python", "-u", str(CODE / "inference.py"),
        "--group", group, "--seed", str(seed), "--device", "cuda:0", "--output", str(output),
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"
    log = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, text=True)
    process._e19_log_handle = log  # type: ignore[attr-defined]
    return process


def run() -> int:
    tasks = [("G5", 503, 0), ("G5", 1208, 1), ("G8", 503, 0), ("G8", 1208, 1)]
    monitor_path = RUNS / "resource_monitor.jsonl"
    monitor_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    records: list[dict] = []
    processes: dict[str, subprocess.Popen] = {}
    handles: dict[str, object] = {}

    def launch(task: tuple[str, int, int]) -> None:
        group, seed, gpu = task
        key = f"{group}_seed{seed}"
        process = start_task(group, seed, gpu, RUNS / "logs" / f"{key}.log")
        processes[key] = process
        records.append({"event": "START", "task": key, "gpu": gpu, "pid": process.pid, "timestamp": time.time()})

    launch(tasks[0])
    launch(tasks[1])
    stage_two_launched = False
    try:
        while processes:
            active = {key: process.poll() for key, process in processes.items()}
            records.append({"event": "SAMPLE", **snapshot(active)})
            if not stage_two_launched and time.time() - started_at >= 20:
                memory = memory_snapshot()
                current = memory.get("current") or 0
                limit = memory.get("limit") or 180 * 2**30
                if current >= 125 * 2**30:
                    records.append({"event": "DEFER_STAGE_TWO", "reason": "memory threshold", "current": current, "limit": limit, "timestamp": time.time()})
                else:
                    launch(tasks[2])
                    launch(tasks[3])
                    stage_two_launched = True
            for key, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                records.append({"event": "END", "task": key, "pid": process.pid, "returncode": code, "timestamp": time.time()})
                handle = getattr(process, "_e19_log_handle", None)
                if handle is not None:
                    handle.close()
                del processes[key]
            if not stage_two_launched and not processes:
                break
            if not stage_two_launched and len(processes) < 2:
                # A failed first-stage task is not silently replaced. Preserve its
                # partial state and start its missing member on the same PPU.
                for task in tasks[2:]:
                    key = f"{task[0]}_seed{task[1]}"
                    if key not in processes and not (RUNS / "members" / f"{key}.jsonl").exists():
                        launch(task)
                stage_two_launched = True
            time.sleep(5)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            handle = getattr(process, "_e19_log_handle", None)
            if handle is not None:
                handle.close()
    records.append({"event": "FINISH", **snapshot({}), "elapsed_seconds": time.time() - started_at})
    with monitor_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    outcomes = {}
    for group, seed, _ in tasks:
        key = f"{group}_seed{seed}"
        state = RUNS / "members" / f"{key}.state.json"
        outcomes[key] = json.loads(state.read_text()) if state.exists() else {"status": "MISSING"}
    audit = {
        "status": "COMPLETE" if all(value.get("status") == "COMPLETE" for value in outcomes.values()) else "PARTIAL",
        "tasks": outcomes,
        "resource_monitor": str(monitor_path),
        "samples": len(records),
        "new_Test80_access": False,
        "training": False,
    }
    (RESULTS / "resource_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "tasks": {key: value.get("status") for key, value in outcomes.items()}}, ensure_ascii=False), flush=True)
    return 0 if audit["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(run())
