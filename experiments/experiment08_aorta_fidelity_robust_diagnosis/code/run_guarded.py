"""Reuse E07 launch and process-group handling with E08 registry and PPU admission."""
from __future__ import annotations

import argparse
import sys

from common import PREP, ROOT
import resource_guard
import safe_runner as runner


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ppu-budget-gib", type=float, default=0)
    settings, remaining = parser.parse_known_args(sys.argv[1:])
    sys.argv[1:] = remaining
    runner.ROOT = ROOT
    runner.DEFAULT_CONFIG = ROOT / "configs/resource_limits.json"
    runner.REGISTRY = PREP / "active_tasks.json"
    runner.REGISTRY_LOCK = runner.REGISTRY.with_suffix(".lock")
    runner.EVENTS = PREP / "resource_events_v2.jsonl"
    runner.HEARTBEAT = PREP / "resource_monitor_v2.csv"
    original_ready = runner._guard_ready
    original_save = runner._save_registry
    admitted_id = None

    def ready(task_id, ppu, cpu_budget_gib, maintenance, task_type):
        nonlocal admitted_id
        # Reuse E07 process-group, disk, and registry handling with E08 thresholds.
        if maintenance and ppu is not None:
            return False, "maintenance_requires_cpu"
        allowed, reason = original_ready(task_id, None, cpu_budget_gib, maintenance, task_type)
        if not allowed:
            return allowed, reason
        active = [task for task in runner._load_registry()["tasks"] if task.get("active")]
        formal = [task for task in active if task["task_type"] != "maintenance"]
        ratio, _ = runner._read_guard_status()
        config = runner._resource_config()
        memory_cfg, task_cfg = config["memory"], config["tasks"]
        if (task_type != "maintenance" and ratio >= memory_cfg["block_new_ratio"]):
            return False, f"memory_ratio_{ratio:.4f}_blocks_new_task"
        high_memory_task = ppu is not None or task_type in {"training", "cache", "preprocess", "inference", "download"}
        if (high_memory_task and ratio >= memory_cfg["warning_ratio"]):
            return False, f"memory_ratio_{ratio:.4f}_blocks_high_memory_task"
        if task_type != "maintenance" and len(formal) >= int(task_cfg["max_active_formal_tasks"]):
            return False, "maximum_active_formal_tasks_reached"
        if task_type in {"cache", "preprocess"} and sum(
                task.get("task_type") in {"cache", "preprocess"} for task in active
        ) >= int(task_cfg["max_full_volume_preprocess_tasks"]):
            return False, "maximum_full_volume_preprocess_tasks_reached"
        aggregate_budget = cpu_budget_gib + sum(float(task.get("cpu_budget_gib", 0)) for task in formal)
        if aggregate_budget > float(task_cfg["aggregate_cpu_budget_gib"]):
            return False, "aggregate_task_cpu_budget_exceeds_configured_limit"
        if ppu is not None:
            if settings.ppu_budget_gib <= 0:
                return False, "missing_ppu_budget"
            same_device = [task for task in active if task.get("ppu") == ppu]
            if len(same_device) >= int(task_cfg["max_tasks_per_ppu"]):
                return False, "per_device_task_limit_reached"
            info = resource_guard._parse_ppu()
            capacity = info.get(f"ppu{ppu}_memory_total_bytes", 0) / 2**30
            used = info.get(f"ppu{ppu}_memory_used_bytes", 0) / 2**30
            reserved = sum(task.get("ppu_budget_gib", capacity) for task in same_device)
            capacity_fraction = float(task_cfg["ppu_capacity_fraction"])
            if max(reserved, used) + settings.ppu_budget_gib > capacity_fraction * capacity:
                return False, f"ppu{ppu}_budget_or_device_telemetry"
            if same_device:
                current, limit = runner._read_cgroup_memory()
                if (limit <= 0 or
                        (current + cpu_budget_gib * 2**30) / limit >= memory_cfg["block_new_ratio"]):
                    return False, "same_device_cpu_admission"
        ppu_tasks = sum(task.get("ppu") is not None for task in active)
        if ppu is not None and ppu_tasks >= int(task_cfg["max_concurrent_ppu_tasks"]):
            return False, "maximum_concurrent_ppu_tasks_reached"
        admitted_id = task_id
        return True, reason

    def save(payload):
        if admitted_id is not None:
            for task in payload.get("tasks", []):
                if task["task_id"] == admitted_id:
                    task["ppu_budget_gib"] = settings.ppu_budget_gib
        original_save(payload)

    runner._guard_ready = ready
    runner._save_registry = save
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
