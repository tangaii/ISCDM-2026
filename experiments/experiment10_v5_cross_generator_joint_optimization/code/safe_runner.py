#!/usr/bin/env python3
"""Start E10 jobs with dedicated process groups and resource-aware admission."""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CONFIG = ROOT / "configs" / "resource_limits.json"
REGISTRY = ROOT / "runs" / "G0_preparation" / "active_tasks.json"
REGISTRY_LOCK = REGISTRY.with_suffix(".lock")
EVENTS = ROOT / "runs" / "G0_preparation" / "resource_events_v2.jsonl"
HEARTBEAT = ROOT / "runs" / "G0_preparation" / "resource_monitor_v2.csv"


def _resource_config() -> dict:
    return json.loads(DEFAULT_CONFIG.read_text())


def _read_cgroup_memory() -> tuple[int, int]:
    try:
        current = int(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes").read_text().strip())
        limit = int(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text().strip())
        return current, limit
    except (OSError, ValueError):
        return 0, 0


def _read_guard_status() -> tuple[float, str]:
    try:
        with HEARTBEAT.open("rb") as stream:
            header = stream.readline().decode("utf-8").rstrip("\r\n")
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            stream.seek(max(len(header) + 1, end - 8192))
            tail = stream.read().decode("utf-8", errors="replace")
        lines = [line for line in tail.splitlines() if line.strip()]
        if not lines:
            return 1.0, "missing_rows"
        header_fields = next(csv.reader([header]))
        latest_fields = next(csv.reader([lines[-1]]))
        latest = dict(zip(header_fields, latest_fields))
        return float(latest["memory_usage_ratio"]), latest["guard_status"]
    except (OSError, ValueError, KeyError):
        return 1.0, "unreadable"


def _load_registry() -> dict:
    try:
        return json.loads(REGISTRY.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"tasks": []}


def _save_registry(payload: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    deduplicated = {}
    for task in payload.get("tasks", []):
        deduplicated[str(task.get("task_id", "unknown"))] = task
    payload["tasks"] = list(deduplicated.values())
    temporary = REGISTRY.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, REGISTRY)


@contextmanager
def _registry_lock():
    import fcntl

    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(REGISTRY_LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    try:
        state = Path("/proc").joinpath(str(pid), "stat").read_text().split()[2]
    except (OSError, IndexError):
        return False
    return state != "Z"


def _prune_registry(payload: dict) -> dict:
    now = time.time()
    active = []
    for task in payload.get("tasks", []):
        if not task.get("active"):
            active.append(task)
            continue
        pid = int(task.get("pid", 0) or 0)
        if _process_is_alive(pid):
            active.append(task)
        elif pid == 0 and now - float(task.get("started_at", now)) < 60:
            active.append(task)
        else:
            task.update({"active": False, "finished_at": now, "return_code": task.get("return_code", -1),
                         "epoch_or_step": "stale_process_pruned"})
            active.append(task)
    payload["tasks"] = active
    _save_registry(payload)
    return payload


def _guard_ready(task_id: str, ppu: str | None, cpu_budget_gib: float, recovery_maintenance: bool = False,
                 task_type: str = "training") -> tuple[bool, str]:
    if not HEARTBEAT.exists() or HEARTBEAT.stat().st_size == 0:
        return False, "resource_guard_heartbeat_missing"
    age = time.time() - HEARTBEAT.stat().st_mtime
    if age > 10:
        return False, f"resource_guard_heartbeat_stale_{age:.1f}s"
    current, limit = _read_cgroup_memory()
    if limit <= 0:
        limit = 168 * 1024 ** 3
    ratio, status = _read_guard_status()
    config = _resource_config()
    memory_cfg = config["memory"]
    task_cfg = config["tasks"]
    if recovery_maintenance and (ppu is not None or cpu_budget_gib > 1.0):
        return False, "recovery_maintenance_requires_cpu_only_budget_at_most_1_gib"
    guarded_statuses = {"block_new_tasks", "high_memory_stop", "emergency_stop",
                        "memory_event_increase", "growth_warning", "recovery_hold"}
    if not recovery_maintenance and (ratio >= memory_cfg["block_new_ratio"] or status in guarded_statuses):
        return False, f"memory_ratio_{ratio:.4f}_blocks_new_task"
    disk = os.statvfs(ROOT)
    disk_total = disk.f_blocks * disk.f_frsize
    disk_free = disk.f_bavail * disk.f_frsize
    disk_used_ratio = (disk_total - disk_free) / disk_total if disk_total else 1.0
    if disk_used_ratio >= _resource_config()["storage"].get("block_new_output_ratio", 0.80) and task_type in {"cache", "preprocess", "evaluation", "training", "inference", "download"}:
        return False, f"disk_guard_blocks_new_task_ratio_{disk_used_ratio:.4f}"
    if disk_used_ratio >= _resource_config()["storage"]["stop_cache_ratio"] and task_type == "cache":
        return False, f"disk_guard_blocks_cache_expansion_ratio_{disk_used_ratio:.4f}"
    if disk_free < 50 * 1024 ** 3 and task_type in {"cache", "preprocess", "evaluation", "training", "inference", "download"}:
        return False, f"disk_guard_blocks_output_free_bytes_{disk_free}"
    if not REGISTRY.exists():
        return True, f"memory_ratio_{ratio:.4f}_allowed"
    try:
        registry = json.loads(REGISTRY.read_text())
    except (OSError, json.JSONDecodeError):
        return False, "task_registry_unreadable"
    active = [task for task in registry.get("tasks", []) if task.get("active")]
    if ppu is not None:
        if sum(task.get("ppu") == ppu for task in active) >= int(task_cfg["max_tasks_per_ppu"]):
            return False, f"ppu_{ppu}_concurrency_limit"
        try:
            report = subprocess.check_output(
                ["nvidia-smi", "-i", ppu, "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"], text=True, timeout=5)
            used, total = map(int, report.strip().split(","))
        except (OSError, ValueError, subprocess.SubprocessError):
            return False, f"ppu_{ppu}_memory_query_failed"
        if used / total >= float(task_cfg["ppu_capacity_fraction"]):
            return False, f"ppu_{ppu}_memory_budget_reached"
    if any(task.get("task_id") == task_id for task in active):
        return False, "task_id_already_active"
    active_preprocess = [task for task in active if task.get("task_type") in {"cache", "preprocess"}]
    if task_type in {"cache", "preprocess"} and active_preprocess:
        return False, "maximum_full_volume_preprocess_tasks_reached"
    active_formal = [task for task in active if task.get("task_type") != "maintenance"]
    proposed = [*active_formal]
    if task_type != "maintenance":
        proposed.append({"ppu": ppu, "task_type": task_type})
    if len(proposed) > int(task_cfg["max_active_formal_tasks"]):
        return False, "maximum_active_formal_tasks_reached"
    preprocessing_tasks = [task for task in proposed
                           if task.get("task_type") in {"cache", "preprocess"}]
    if len(preprocessing_tasks) > int(task_cfg["max_full_volume_preprocess_tasks"]):
        return False, "maximum_full_volume_preprocess_tasks_reached"
    proposed_budget = sum(float(task.get("cpu_budget_gib", 0) or 0) for task in proposed)
    if proposed_budget > float(task_cfg["aggregate_cpu_budget_gib"]):
        return False, "aggregate_task_cpu_budget_exceeds_configured_limit"
    current_budget = sum(float(task.get("cpu_budget_gib", 0) or 0) for task in active)
    if current_budget + cpu_budget_gib > float(task_cfg["aggregate_cpu_budget_gib"]):
        return False, "aggregate_task_cpu_budget_exceeds_configured_limit"
    return True, f"memory_ratio_{ratio:.4f}_allowed"


def _env_with_limits(base: dict[str, str], ppu: str | None) -> dict[str, str]:
    env = dict(base)
    env.update({
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "2",
        "PYTHONUNBUFFERED": "1", "E10_SAFE_RUNNER": "1",
    })
    if ppu is not None:
        env["CUDA_VISIBLE_DEVICES"] = ppu
        env["PPU_DEVICE"] = ppu
    return env


def _write_event(payload: dict) -> None:
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": time.time(), **payload}, ensure_ascii=False) + "\n")
        handle.flush()


def run(args: argparse.Namespace) -> int:
    command = args.command
    if not command:
        raise SystemExit("a command is required after --")
    output_dir = Path(args.output_dir).resolve() if args.output_dir else ROOT / "runs" / "G0_preparation" / args.task_id
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "safe_runner.log"
    log = log_path.open("a", encoding="utf-8", buffering=1)
    env = _env_with_limits(os.environ, args.ppu)
    with _registry_lock():
        registry_payload = _prune_registry(_load_registry())
        ready, reason = _guard_ready(args.task_id, args.ppu, args.cpu_budget_gib, args.recovery_maintenance,
                                     args.task_type)
        if not ready:
            _write_event({"event": "launch_blocked", "task_id": args.task_id, "reason": reason})
            log.close()
            print(f"safe_runner: launch blocked: {reason}", file=sys.stderr)
            return 75
        task = {
            "task_id": args.task_id,
            "pid": 0,
            "pgid": 0,
            "ppu": args.ppu,
            "experiment_group": args.experiment_group,
            "task_type": args.task_type,
            "priority": args.priority,
            "cpu_budget_gib": args.cpu_budget_gib,
            "command": command,
            "checkpoint_path": args.checkpoint_path,
            "progress_file": str(output_dir / "progress.json"),
            "output_dir": str(output_dir),
            "started_at": time.time(),
            "epoch_or_step": "starting",
            "active": True,
        }
        registry_payload.setdefault("tasks", []).append(task)
        _save_registry(registry_payload)
        _write_event({"event": "launch", "task_id": args.task_id, "reason": reason, "command": command, "ppu": args.ppu})
        try:
            process = subprocess.Popen(command, cwd=str(args.cwd or Path.cwd()), env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            task.update({"active": False, "finished_at": time.time(), "return_code": 127,
                         "epoch_or_step": "launch_failed", "launch_error": str(error)})
            for existing in registry_payload.get("tasks", []):
                if existing.get("task_id") == args.task_id:
                    existing.update(task)
            _save_registry(registry_payload)
            _write_event({"event": "launch_failed", "task_id": args.task_id,
                          "return_code": 127, "error": str(error)})
            log.write(json.dumps({"status": "FAILED", "return_code": 127,
                                  "error": str(error)}, ensure_ascii=False) + "\n")
            log.close()
            return 127
        task["pid"] = process.pid
        task["pgid"] = os.getpgid(process.pid)
        registry_payload = _load_registry()
        for existing in registry_payload.get("tasks", []):
            if existing.get("task_id") == args.task_id:
                existing.update(task)
        _save_registry(registry_payload)
    print(json.dumps({"task_id": args.task_id, "pid": process.pid, "pgid": task["pgid"], "log": str(log_path)}, ensure_ascii=False))
    try:
        return_code = process.wait()
    except KeyboardInterrupt:
        try:
            os.killpg(task["pgid"], signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        return_code = process.wait()
    finally:
        with _registry_lock():
            registry_payload = _prune_registry(_load_registry())
            for existing in registry_payload.get("tasks", []):
                if existing.get("task_id") == args.task_id:
                    existing["active"] = False
                    existing["finished_at"] = time.time()
                    existing["return_code"] = return_code
                    existing["epoch_or_step"] = "finished"
            _save_registry(registry_payload)
        _write_event({"event": "finish", "task_id": args.task_id, "return_code": return_code})
        log.close()
    return int(return_code)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--experiment-group", default="G0_recovery")
    parser.add_argument("--ppu", default=None)
    parser.add_argument("--cpu-budget-gib", type=float, default=32)
    parser.add_argument("--priority", type=int, default=100)
    parser.add_argument("--task-type", choices=("training", "cache", "preprocess", "evaluation", "inference", "download", "maintenance"), default="training")
    parser.add_argument("--recovery-maintenance", action="store_true")
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--cwd", type=Path, default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
