#!/usr/bin/env python3
"""Record the exact runtime limits and mounts relevant to experiment 07."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "G0_recovery" / "hardware_inventory.txt"
CGROUP_OUTPUT = ROOT / "runs" / "G0_recovery" / "cgroup_snapshot.json"


def run_command(command: list[str]) -> str:
    try:
        completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=False)
        return completed.stdout.rstrip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"COMMAND_ERROR: {error}"


def cgroup_snapshot() -> dict:
    cgroup_text = Path("/proc/self/cgroup").read_text()
    mountinfo = Path("/proc/self/mountinfo").read_text()
    memory_root = Path("/sys/fs/cgroup/memory")
    cpu_root = Path("/sys/fs/cgroup/cpu,cpuacct")
    pids_root = Path("/sys/fs/cgroup/pids")
    memory_names = [
        "memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes",
        "memory.failcnt", "memory.stat", "memory.oom_control", "memory.memsw.usage_in_bytes",
        "memory.memsw.limit_in_bytes",
    ]
    cpu_names = ["cpu.cfs_quota_us", "cpu.cfs_period_us", "cpuacct.usage", "cpuacct.stat"]
    pids_names = ["pids.current", "pids.max"]
    def read_files(root: Path, names: list[str]) -> dict[str, str | None]:
        values = {}
        for name in names:
            try:
                values[name] = (root / name).read_text().strip()
            except OSError as error:
                values[name] = f"UNAVAILABLE: {error}"
        return values
    return {
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "filesystem_cgroup_api": "v1",
        "proc_self_cgroup": cgroup_text,
        "proc_self_mountinfo": mountinfo,
        "memory_files": read_files(memory_root, memory_names),
        "cpu_files": read_files(cpu_root, cpu_names),
        "pids_files": read_files(pids_root, pids_names),
        "note": "The container-visible cgroup v1 leaf limit is readable. The mount root hides ancestor cgroup files, so parent limits cannot be independently inspected from this namespace.",
    }


def main() -> int:
    commands = [
        ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
        ["free", "-h"],
        ["nproc"],
        ["ppu-smi"],
        ["df", "-hT"],
        ["df", "-i"],
        ["findmnt", "-T", "/model"],
        ["findmnt", "-T", "/data"],
        ["findmnt", "-T", "/tmp"],
        ["df", "-h", "/dev/shm"],
        ["cat", "/proc/self/cgroup"],
        ["cat", "/proc/self/mountinfo"],
    ]
    sections = ["Experiment 07 hardware and mount inventory", f"Recorded at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"]
    for command in commands:
        sections.extend(["$ " + " ".join(command), run_command(command)])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    CGROUP_OUTPUT.write_text(json.dumps(cgroup_snapshot(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"inventory={OUTPUT} cgroup={CGROUP_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
