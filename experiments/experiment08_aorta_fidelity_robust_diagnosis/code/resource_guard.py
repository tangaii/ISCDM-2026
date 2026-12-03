#!/usr/bin/env python3
"""Low overhead cgroup and process guard for experiment 08.

The guard is intentionally independent from training code. It only reads
resource state, appends one CSV row per second, and terminates registered
experiment process groups at the configured limits. It never scans or kills
unregistered services.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
EXPERIMENT_ROOT = HERE.parent
DEFAULT_CONFIG = EXPERIMENT_ROOT / "configs" / "resource_limits.json"
DEFAULT_RUN = EXPERIMENT_ROOT / "runs" / "G0_preparation"
CGROUP_ROOTS = {
    "memory": Path("/sys/fs/cgroup/memory"),
    "cpu": Path("/sys/fs/cgroup/cpu,cpuacct"),
    "pids": Path("/sys/fs/cgroup/pids"),
}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except (FileNotFoundError, PermissionError, OSError):
        return None


def _read_int(path: Path) -> int | None:
    value = _read_text(path)
    if value is None or value in {"max", "-1"}:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _read_key_value_file(path: Path) -> dict[str, int | str]:
    result: dict[str, int | str] = {}
    text = _read_text(path)
    if not text:
        return result
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            result[parts[0]] = int(parts[1])
        except ValueError:
            result[parts[0]] = parts[1]
    return result


def _cgroup_v1_path(controller: str) -> Path:
    """Resolve the current v1 cgroup path without assuming a host layout."""
    cgroup_text = _read_text(Path("/proc/self/cgroup")) or ""
    relative = "/"
    for line in cgroup_text.splitlines():
        fields = line.split(":")
        if len(fields) != 3:
            continue
        controllers = fields[1].split(",")
        if controller in controllers or (controller == "cpu" and "cpuacct" in controllers):
            relative = fields[2] or "/"
            break
    root = CGROUP_ROOTS[controller]
    candidate = root / relative.lstrip("/")
    return candidate if candidate.exists() else root


def detect_cgroup() -> dict[str, Any]:
    mounts = _read_text(Path("/proc/self/mountinfo")) or ""
    v2 = any(" - cgroup2 " in line for line in mounts.splitlines())
    if v2:
        root = Path("/sys/fs/cgroup")
        mount_roots = [line.split(" - ", 1)[0].split()[3] for line in mounts.splitlines() if " - cgroup2 " in line]
        return {
            "version": 2,
            "root": str(root),
            "path": str(root),
            "mount_roots": mount_roots,
            "parent_limits_visible": any(item == "/" for item in mount_roots),
        }
    memory_path = _cgroup_v1_path("memory")
    cpu_path = _cgroup_v1_path("cpu")
    pids_path = _cgroup_v1_path("pids")
    return {
        "version": 1,
        "memory_path": str(memory_path),
        "cpu_path": str(cpu_path),
        "pids_path": str(pids_path),
        "proc_self_cgroup": _read_text(Path("/proc/self/cgroup")) or "",
        "memory_mount_root": next((line.split(" - ", 1)[0].split()[3] for line in mounts.splitlines() if " - cgroup cgroup " in line and "memory" in line.split(" - ", 1)[1]), "unknown"),
        "parent_limits_visible": any(line.split(" - ", 1)[0].split()[3] == "/" for line in mounts.splitlines() if " - cgroup cgroup " in line and "memory" in line.split(" - ", 1)[1]),
    }


def _memory_state(cgroup: dict[str, Any]) -> dict[str, Any]:
    if cgroup["version"] == 2:
        root = Path(cgroup["root"])
        current = _read_int(root / "memory.current")
        limit = _read_int(root / "memory.max")
        peak = _read_int(root / "memory.peak")
        events = _read_key_value_file(root / "memory.events")
        stat = _read_key_value_file(root / "memory.stat")
        high = _read_int(root / "memory.high")
        swap_current = _read_int(root / "memory.swap.current")
        swap_max = _read_int(root / "memory.swap.max")
        pressure = _read_text(root / "memory.pressure") or ""
    else:
        root = Path(cgroup["memory_path"])
        current = _read_int(root / "memory.usage_in_bytes")
        limit = _read_int(root / "memory.limit_in_bytes")
        peak = _read_int(root / "memory.max_usage_in_bytes")
        failcnt = _read_int(root / "memory.failcnt")
        oom_control = _read_key_value_file(root / "memory.oom_control")
        events = {
            "failcnt": failcnt if failcnt is not None else "",
            "oom_kill": oom_control.get("oom_kill", ""),
            "under_oom": oom_control.get("under_oom", ""),
        }
        stat = _read_key_value_file(root / "memory.stat")
        high = _read_int(root / "memory.soft_limit_in_bytes")
        swap_current = _read_int(root / "memory.memsw.usage_in_bytes")
        swap_max = _read_int(root / "memory.memsw.limit_in_bytes")
        pressure = ""
    return {
        "memory_current_bytes": current or 0,
        "memory_limit_bytes": limit or 0,
        "memory_peak_bytes": peak or 0,
        "memory_high_bytes": high or 0,
        "memory_swap_current_bytes": swap_current or 0,
        "memory_swap_max_bytes": swap_max or 0,
        "anonymous_bytes": int(stat.get("anon", stat.get("rss", 0)) or 0),
        "file_cache_bytes": int(stat.get("file", stat.get("cache", 0)) or 0),
        "shared_memory_bytes": int(stat.get("shmem", 0) or 0),
        "memory_events": events,
        "memory_pressure": pressure,
    }


def _effective_limit(cgroup: dict[str, Any], nominal_bytes: int, conservative_bytes: int) -> tuple[int, bool, str]:
    state = _memory_state(cgroup)
    detected = int(state["memory_limit_bytes"] or 0)
    if detected > 0 and detected < 1 << 60:
        return min(detected, nominal_bytes), True, "cgroup_v1" if cgroup["version"] == 1 else "cgroup_v2"
    return min(conservative_bytes, nominal_bytes), False, "conservative_fallback"


def _process_tree(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = defaultdict(list)
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            status = _read_text(entry / "status") or ""
            ppid = None
            for line in status.splitlines():
                if line.startswith("PPid:"):
                    try:
                        ppid = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                    break
            if ppid is not None:
                children[ppid].append(int(entry.name))
    except OSError:
        pass
    result = {root_pid}
    queue = [root_pid]
    while queue:
        parent = queue.pop()
        for child in children.get(parent, []):
            if child not in result:
                result.add(child)
                queue.append(child)
    return result


def _proc_memory(pid: int) -> dict[str, int]:
    result = {"rss_bytes": 0, "pss_bytes": 0, "private_bytes": 0}
    status = _read_text(Path("/proc") / str(pid) / "status") or ""
    for line in status.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] in {"VmRSS:", "RssAnon:", "RssFile:", "RssShmem:"}:
            try:
                value = int(fields[1]) * 1024
            except ValueError:
                continue
            if fields[0] == "VmRSS:":
                result["rss_bytes"] = value
    smaps_rollup = Path("/proc") / str(pid) / "smaps_rollup"
    text = _read_text(smaps_rollup) or ""
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            value = int(fields[1]) * 1024
        except ValueError:
            continue
        if fields[0] == "Pss:":
            result["pss_bytes"] = value
        elif fields[0] == "Private_Clean:":
            result["private_bytes"] += value
        elif fields[0] == "Private_Dirty:":
            result["private_bytes"] += value
    return result


def _registered_tasks(registry_path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(registry_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []
    tasks = payload.get("tasks", [])
    active = [item for item in tasks if isinstance(item, dict) and item.get("active")]
    for task in active:
        progress_path = task.get("progress_file")
        if not progress_path:
            continue
        try:
            progress = json.loads(Path(progress_path).read_text())
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            continue
        task["epoch_or_step"] = progress.get("epoch_or_step", task.get("epoch_or_step", ""))
        task["checkpoint_path"] = progress.get("checkpoint_path", task.get("checkpoint_path", ""))
    return active


def _task_memory(tasks: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for task in tasks:
        task_id = str(task.get("task_id", "unknown"))
        root = int(task.get("pid", 0) or 0)
        pids = _process_tree(root) if root > 0 else set()
        totals = {"rss_bytes": 0, "pss_bytes": 0, "private_bytes": 0, "process_count": len(pids)}
        for pid in pids:
            values = _proc_memory(pid)
            for key in ("rss_bytes", "pss_bytes", "private_bytes"):
                totals[key] += values[key]
        result[task_id] = totals
    return result


def _parse_ppu() -> dict[str, Any]:
    result: dict[str, Any] = {}
    try:
        completed = subprocess.run(
            ["ppu-smi"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=3, check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return result
    pattern = re.compile(r"\|\s*(\d+)\s+PPU-[^|]+\|.*?\|\s*(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*(\d+)%", re.S)
    for match in pattern.finditer(completed.stdout):
        index, used, total, util = match.groups()
        result[f"ppu{index}_memory_used_bytes"] = int(used) * 1024 * 1024
        result[f"ppu{index}_memory_total_bytes"] = int(total) * 1024 * 1024
        result[f"ppu{index}_util_percent"] = int(util)
    return result


def _disk_state(path: Path) -> dict[str, int | str]:
    try:
        stat = os.statvfs(path)
    except OSError:
        return {"disk_path": str(path), "disk_total_bytes": 0, "disk_free_bytes": 0, "disk_used_bytes": 0, "disk_inode_free": 0}
    total = stat.f_blocks * stat.f_frsize
    free = stat.f_bavail * stat.f_frsize
    return {
        "disk_path": str(path),
        "disk_total_bytes": total,
        "disk_free_bytes": free,
        "disk_used_bytes": max(total - free, 0),
        "disk_inode_free": stat.f_favail,
    }


def _kill_group(pgid: int, sig: int) -> bool:
    if pgid <= 0 or pgid in {os.getpgrp(), os.getpid(), 1}:
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _terminate_task(task: dict[str, Any], reason: str, event_log: Path, force: bool = False) -> bool:
    pgid = int(task.get("pgid", 0) or 0)
    task_id = str(task.get("task_id", "unknown"))
    sent = _kill_group(pgid, signal.SIGKILL if force else signal.SIGTERM)
    with event_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": time.time(), "event": "stop", "task_id": task_id, "reason": reason, "signal": "SIGKILL" if force else "SIGTERM", "sent": sent}, ensure_ascii=False) + "\n")
        handle.flush()
    return sent


def _make_csv_writer(path: Path) -> tuple[Any, csv.DictWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    handle = path.open("a", newline="", encoding="utf-8")
    fields = [
        "timestamp", "container_memory_current_bytes", "container_memory_limit_bytes", "memory_usage_ratio",
        "effective_limit_source", "anonymous_bytes", "file_cache_bytes", "shared_memory_bytes",
        "memory_peak_bytes", "memory_events_json", "memory_pressure", "container_cpu_percent",
        "disk_path", "disk_total_bytes", "disk_used_bytes", "disk_free_bytes", "disk_inode_free",
        "disk_used_ratio", "disk_guard_status", "pids_current", "pids_max",
        "current_experiment_group", "current_epoch_or_step", "task_memory_json", "ppu_json",
        "guard_action", "guard_status",
    ]
    writer = csv.DictWriter(handle, fieldnames=fields)
    if not exists:
        writer.writeheader()
        handle.flush()
    return handle, writer


def _memory_action(ratio: float, config: dict[str, Any]) -> str:
    if ratio >= config["emergency_ratio"]:
        return "emergency_stop"
    if ratio >= config["stop_high_ratio"]:
        return "high_memory_stop"
    if ratio >= config["block_new_ratio"]:
        return "block_new_tasks"
    if ratio >= config["warning_ratio"]:
        return "warning"
    return "normal"


def _cpu_percent(cgroup: dict[str, Any], previous: tuple[int, float] | None) -> tuple[float, tuple[int, float]]:
    if cgroup["version"] == 1:
        root = Path(cgroup["cpu_path"])
        usage = _read_int(root / "cpuacct.usage")
        quota = _read_int(root / "cpu.cfs_quota_us")
        period = _read_int(root / "cpu.cfs_period_us")
        quota_cpus = quota / period if quota and quota > 0 and period and period > 0 else 24.0
        scale = 1_000_000_000.0
    else:
        root = Path(cgroup["root"])
        cpu_stat = _read_key_value_file(root / "cpu.stat")
        usage_usec = cpu_stat.get("usage_usec")
        usage = int(usage_usec) * 1000 if usage_usec is not None else None
        quota_text = _read_text(root / "cpu.max") or "max 100000"
        quota_fields = quota_text.split()
        quota_cpus = int(quota_fields[0]) / int(quota_fields[1]) if quota_fields[0] != "max" else 24.0
        scale = 1_000_000_000.0
    if usage is None:
        return 0.0, (0, time.monotonic())
    now = time.monotonic()
    if previous is None:
        return 0.0, (usage, now)
    elapsed = max(now - previous[1], 1e-6)
    cpu_seconds = max(usage - previous[0], 0) / scale
    percent = 100.0 * cpu_seconds / elapsed / max(quota_cpus, 1e-6)
    return max(0.0, min(percent, 100.0)), (usage, now)


def _process_count(cgroup: dict[str, Any]) -> tuple[int, int | str]:
    root = Path(cgroup["pids_path"]) if cgroup["version"] == 1 else Path(cgroup["root"])
    current = _read_int(root / "pids.current")
    maximum = _read_text(root / "pids.max")
    return int(current or 0), maximum if maximum is not None else "unavailable"


def run_guard(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text())
    memory_cfg = config["memory"]
    nominal_bytes = int(memory_cfg["platform_nominal_gib"] * 1024 ** 3)
    conservative_bytes = int(memory_cfg["conservative_unknown_limit_gib"] * 1024 ** 3)
    cgroup = detect_cgroup()
    effective_limit, complete, limit_source = _effective_limit(cgroup, nominal_bytes, conservative_bytes)
    output = Path(args.output)
    registry = Path(args.registry)
    event_log = Path(args.events)
    output.parent.mkdir(parents=True, exist_ok=True)
    event_log.parent.mkdir(parents=True, exist_ok=True)
    monitor_meta = output.with_suffix(".meta.json")
    monitor_meta.write_text(json.dumps({
        "created_at": time.time(), "cgroup": cgroup, "effective_limit_bytes": effective_limit,
        "effective_limit_gib": effective_limit / 1024 ** 3, "limit_detection_complete": complete,
        "limit_source": limit_source, "nominal_platform_gib": memory_cfg["platform_nominal_gib"],
        "thresholds": memory_cfg,
    }, indent=2, ensure_ascii=False) + "\n")
    handle, writer = _make_csv_writer(output)
    previous_cpu = None
    previous_memory = None
    last_events: dict[str, Any] = {}
    last_action = "none"
    last_status = "starting"
    stop_started: dict[str, float] = {}
    monitor_observed_peak = 0
    memory_history: deque[tuple[float, int]] = deque(maxlen=21)
    recovery_below_since: float | None = None
    recovery_hold = False
    try:
        while True:
            now = time.time()
            state = _memory_state(cgroup)
            current = int(state["memory_current_bytes"])
            monitor_observed_peak = max(monitor_observed_peak, current)
            ratio = current / effective_limit if effective_limit else 0.0
            if ratio < memory_cfg["recovery_ratio"]:
                if recovery_below_since is None:
                    recovery_below_since = now
                elif recovery_hold and now - recovery_below_since >= memory_cfg["recovery_stable_seconds"]:
                    recovery_hold = False
            else:
                recovery_below_since = None
            tasks = _registered_tasks(registry)
            task_memory = _task_memory(tasks)
            cpu_percent, previous_cpu = _cpu_percent(cgroup, previous_cpu)
            disk = _disk_state(EXPERIMENT_ROOT)
            disk_ratio = int(disk["disk_used_bytes"]) / max(int(disk["disk_total_bytes"]), 1)
            pids_current, pids_max = _process_count(cgroup)
            ppu = _parse_ppu() if int(now) % int(memory_cfg.get("ppu_interval_seconds", 5)) == 0 else {}
            group = ",".join(sorted({str(t.get("experiment_group", "")) for t in tasks if t.get("experiment_group")}))
            step = ",".join(sorted({str(t.get("epoch_or_step", "")) for t in tasks if t.get("epoch_or_step")}))
            action = "none"
            status = "normal" if ratio < memory_cfg["warning_ratio"] else "warning"
            memory_history.append((now, current))
            disk_cfg = config["storage"]
            if disk_ratio >= disk_cfg["block_new_output_ratio"] or int(disk["disk_free_bytes"]) < disk_cfg["minimum_free_gib"] * 1024**3:
                disk_status = "block_large_outputs"
            elif disk_ratio >= disk_cfg["stop_cache_ratio"]:
                disk_status = "stop_cache_expansion"
                for task in tasks:
                    label = (str(task.get("task_id", "")) + " " + str(task.get("task_type", ""))).lower()
                    if "cache" in label or "preprocess" in label:
                        _terminate_task(task, f"disk_ratio_{disk_ratio:.4f}_stop_cache_expansion", event_log)
            elif disk_ratio >= disk_cfg["warning_ratio"]:
                disk_status = "warning"
            else:
                disk_status = "normal"
            if disk_status == "stop_cache_expansion":
                action = "stop_cache_expansion"
            elif disk_status == "block_large_outputs":
                action = "block_large_outputs"
            event_delta = {key: state["memory_events"].get(key) for key in state["memory_events"]}
            sustained_growth = False
            projected_emergency = False
            if len(memory_history) == memory_history.maxlen:
                elapsed = now - memory_history[0][0]
                growth = current - memory_history[0][1]
                if elapsed >= memory_cfg["growth_window_seconds"] and growth > memory_cfg["growth_bytes"]:
                    growth_rate = growth / max(elapsed, 1.0)
                    projected_emergency = (
                        current + growth_rate * memory_cfg["growth_projection_seconds"]
                        >= memory_cfg["emergency_gib"] * 1024**3
                    )
                    sustained_growth = ratio >= memory_cfg["warning_ratio"] or projected_emergency
            if previous_memory is not None and current - previous_memory > memory_cfg["growth_bytes"]:
                action = "growth_warning"
                status = "normal"
            elif sustained_growth:
                action = "sustained_growth_stop"
                status = "growth_warning"
                candidates = sorted(tasks, key=lambda task: (
                    int(task.get("priority", 100) or 100),
                    -task_memory.get(str(task.get("task_id", "")), {}).get("pss_bytes", 0)))
                if candidates:
                    _terminate_task(candidates[0],
                                    f"memory_growth_{growth}_bytes_over_{elapsed:.1f}s_projected_emergency_{projected_emergency}",
                                    event_log)
            elif len(memory_history) >= 2:
                interval = now - memory_history[-2][0]
                increment = current - memory_history[-2][1]
                if interval > 0 and increment > memory_cfg["growth_bytes"]:
                    projected = current + increment / interval * memory_cfg["fast_growth_projection_seconds"]
                    if projected >= memory_cfg["emergency_gib"] * 1024**3:
                        candidates = sorted(tasks, key=lambda task: (
                            int(task.get("priority", 100) or 100),
                            -task_memory.get(str(task.get("task_id", "")), {}).get("pss_bytes", 0)))
                        if candidates:
                            _terminate_task(candidates[0],
                                            f"fast_memory_growth_{increment}_bytes_over_{interval:.1f}s_projected_emergency",
                                            event_log)
                            action = "fast_growth_preempt"
                            status = "growth_warning"
            if last_events and state["memory_events"] != last_events:
                for key in ("oom", "oom_kill", "failcnt", "max"):
                    if state["memory_events"].get(key) not in (None, "", 0, "0") and state["memory_events"].get(key) != last_events.get(key):
                        action = "memory_event_increase"
                        status = "memory_event_increase"
                        candidates = sorted(tasks, key=lambda task: (
                            int(task.get("priority", 100) or 100),
                            -task_memory.get(str(task.get("task_id", "")), {}).get("pss_bytes", 0)))
                        if candidates:
                            _terminate_task(candidates[0], f"memory_event_{key}_increased", event_log,
                                            force=key in {"oom", "oom_kill"})
            memory_action = _memory_action(ratio, memory_cfg)
            if memory_action == "emergency_stop":
                status = "emergency_stop"
                for task in tasks:
                    _terminate_task(task, f"memory_ratio_{ratio:.4f}_emergency", event_log, force=True)
                action = "emergency_stop"
            elif memory_action == "high_memory_stop":
                status = "high_memory_stop"
                candidates = sorted(
                    tasks,
                    key=lambda task: (
                        int(task.get("priority", 100) or 100),
                        -task_memory.get(str(task.get("task_id", "")), {}).get("pss_bytes", 0),
                    ),
                )
                if candidates:
                    selected = candidates[0]
                    task_id = str(selected.get("task_id", "unknown"))
                    first_stop = stop_started.setdefault(task_id, now)
                    if now - first_stop < 1.0:
                        _terminate_task(selected, f"memory_ratio_{ratio:.4f}_high", event_log)
                    action = "stop_lowest_priority"
            elif memory_action == "block_new_tasks":
                status = "block_new_tasks"
                if action == "none":
                    action = "block_new_tasks"
            elif memory_action == "warning":
                status = "warning" if action == "none" else status
                if action == "none":
                    action = "warning"
            if (memory_action in {"block_new_tasks", "high_memory_stop", "emergency_stop"}
                    or action == "sustained_growth_stop"):
                recovery_hold = True
                recovery_below_since = None
            if recovery_hold and memory_action in {"normal", "warning"}:
                status = "recovery_hold"
                if action == "none":
                    action = "recovery_hold"
            if action != last_action or status != last_status:
                with event_log.open("a", encoding="utf-8") as event_handle:
                    event_handle.write(json.dumps({"timestamp": now, "event": "guard_state", "status": status, "action": action, "memory_ratio": ratio, "memory_current_bytes": current, "memory_limit_bytes": effective_limit}, ensure_ascii=False) + "\n")
                    event_handle.flush()
            writer.writerow({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                "container_memory_current_bytes": current,
                "container_memory_limit_bytes": effective_limit,
                "memory_usage_ratio": f"{ratio:.6f}",
                "effective_limit_source": limit_source,
                "anonymous_bytes": state["anonymous_bytes"],
                "file_cache_bytes": state["file_cache_bytes"],
                "shared_memory_bytes": state["shared_memory_bytes"],
                "memory_peak_bytes": monitor_observed_peak,
                "memory_events_json": json.dumps(state["memory_events"], sort_keys=True),
                "memory_pressure": state["memory_pressure"].replace("\n", "\\n"),
                "container_cpu_percent": f"{cpu_percent:.3f}",
                **disk,
                "disk_used_ratio": f"{disk_ratio:.6f}",
                "disk_guard_status": disk_status,
                "pids_current": pids_current,
                "pids_max": pids_max,
                "current_experiment_group": group,
                "current_epoch_or_step": step,
                "task_memory_json": json.dumps(task_memory, sort_keys=True),
                "ppu_json": json.dumps(ppu, sort_keys=True),
                "guard_action": action,
                "guard_status": status,
            })
            handle.flush()
            previous_memory = current
            last_events = event_delta
            last_action = action
            last_status = status
            time.sleep(float(args.interval))
    except KeyboardInterrupt:
        with event_log.open("a", encoding="utf-8") as event_handle:
            event_handle.write(json.dumps({"timestamp": time.time(), "event": "guard_exit", "reason": "keyboard_interrupt"}) + "\n")
            event_handle.flush()
        return 0
    finally:
        handle.close()


def run_self_test(args: argparse.Namespace) -> int:
    """Exercise threshold action with a harmless registered child process."""
    import multiprocessing
    import subprocess

    root = Path(args.output).parent
    root.mkdir(parents=True, exist_ok=True)
    registry = root / "self_test_registry.json"
    events = root / "self_test_events.jsonl"
    checkpoint = root / "self_test_checkpoint.json"
    checkpoint.unlink(missing_ok=True)
    parent_conn, child_conn = multiprocessing.Pipe(duplex=False)

    def sleeper(connection: Any, checkpoint_path: str) -> None:
        os.setsid()
        def save_checkpoint(_signum: int, _frame: Any) -> None:
            temporary = Path(checkpoint_path).with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump({"epoch": 3, "step": 17, "weights": [1.0, 2.0]}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, checkpoint_path)
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, save_checkpoint)
        grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        connection.send({"grandchild_pid": grandchild.pid, "pgid": os.getpgrp()})
        connection.close()
        while True:
            time.sleep(1)
    child = multiprocessing.Process(target=sleeper, args=(child_conn, str(checkpoint)))
    child.start()
    child_conn.close()
    if not parent_conn.poll(5):
        child.terminate()
        child.join(timeout=5)
        raise RuntimeError("resource guard self-test child did not start")
    child_state = parent_conn.recv()
    registry.write_text(json.dumps({"tasks": [{"task_id": "guard_self_test", "pid": child.pid, "pgid": child_state["pgid"], "active": True, "experiment_group": "G0_self_test", "priority": 100}]}))
    task = {"task_id": "guard_self_test", "pid": child.pid, "pgid": child_state["pgid"]}
    _terminate_task(task, "self_test_simulated_high_memory_stop", events, force=False)
    child.join(timeout=5)
    try:
        checkpoint_payload = json.loads(checkpoint.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        checkpoint_payload = {}
    try:
        os.kill(child_state["grandchild_pid"], 0)
        state_text = _read_text(Path("/proc") / str(child_state["grandchild_pid"]) / "stat") or ""
        grandchild_released = bool(state_text and state_text.split()[2] == "Z")
    except ProcessLookupError:
        grandchild_released = True
    except PermissionError:
        grandchild_released = False
    threshold_cases = {
        "at_110_normal": (args.thresholds["normal_ratio"], "normal"),
        "below_125_warning": (args.thresholds["warning_ratio"] - 0.01, "normal"),
        "at_125_warning": (args.thresholds["warning_ratio"], "warning"),
        "at_130_block_new": (args.thresholds["block_new_ratio"], "block_new_tasks"),
        "at_135_stop_high": (args.thresholds["stop_high_ratio"], "high_memory_stop"),
        "at_140_emergency": (args.thresholds["emergency_ratio"], "emergency_stop"),
    }
    thresholds = {
        name: {"ratio": ratio, "action": _memory_action(ratio, args.thresholds)}
        for name, (ratio, _) in threshold_cases.items()
    }
    expected_thresholds = {
        name: action for name, (_, action) in threshold_cases.items()
    }
    success = (
        not child.is_alive()
        and checkpoint_payload == {"epoch": 3, "step": 17, "weights": [1.0, 2.0]}
        and grandchild_released
        and {name: result["action"] for name, result in thresholds.items()} == expected_thresholds
    )
    registry.write_text(json.dumps({"tasks": []}))
    payload = {
        "success": success,
        "child_released": not child.is_alive(),
        "grandchild_released": grandchild_released,
        "checkpoint_restored": bool(checkpoint_payload),
        "threshold_actions": thresholds,
        "event_log": str(events),
        "simulated": True,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if success else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", default=str(DEFAULT_CONFIG))
    run.add_argument("--output", default=str(DEFAULT_RUN / "resource_monitor.csv"))
    run.add_argument("--registry", default=str(DEFAULT_RUN / "active_tasks.json"))
    run.add_argument("--events", default=str(DEFAULT_RUN / "resource_events.jsonl"))
    run.add_argument("--interval", type=float, default=1.0)
    run.set_defaults(func=run_guard)
    test = sub.add_parser("self-test")
    test.add_argument("--output", default=str(DEFAULT_RUN / "guard_self_test.json"))
    test.add_argument("--config", default=str(DEFAULT_CONFIG))
    test.set_defaults(func=run_self_test)
    args = parser.parse_args()
    if args.command == "self-test":
        args.thresholds = json.loads(Path(args.config).read_text())["memory"]
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
