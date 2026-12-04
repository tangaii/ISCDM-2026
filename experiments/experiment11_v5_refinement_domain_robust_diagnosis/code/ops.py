"""Run and monitor only registered E11 process groups."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
EXPS = ROOT.parent
RUNS = ROOT / "runs"
OPS = RUNS / "operations"
CGROUP = Path("/sys/fs/cgroup/memory")
GIB = 2**30
DEADLINE = datetime.fromisoformat("2026-12-05T09:00:00+08:00").timestamp()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def memory():
    counters = dict(line.split() for line in (CGROUP / "memory.stat").read_text().splitlines())
    oom = dict(line.split() for line in (CGROUP / "memory.oom_control").read_text().splitlines())
    return {
        "cpu_bytes": int((CGROUP / "memory.usage_in_bytes").read_text()),
        "cpu_limit_bytes": int((CGROUP / "memory.limit_in_bytes").read_text()),
        "file_bytes": int(counters["total_cache"]),
        "inactive_file_bytes": int(counters["total_inactive_file"]),
        "anon_bytes": int(counters["total_rss"]),
        "kernel_bytes": int((CGROUP / "memory.kmem.usage_in_bytes").read_text()),
        "failcnt": int((CGROUP / "memory.failcnt").read_text()),
        "oom_kill": int(oom["oom_kill"]),
    }


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def reclaim():
    data = PROJECT / "训练验证"
    older = [next(EXPS.glob(f"experiment{i:02d}_*")) for i in range(7, 11)]
    roots = [
        older[0] / "runs/G6_final",
        older[0] / "runs/G1_baseline",
        older[0] / "runs/G2_madunet/cache",
        older[3] / "runs/G1_generation/output_dev",
        older[3] / "runs/G1_generation/output_test",
        older[1] / "runs/G0_preparation/classifier_1p5mm",
        older[2] / "runs/G0_preparation/G5_multiwindow",
        *(data / split / kind for split in ("train", "val", "test")
          for kind in ("plain", "enhance")),
    ]
    before = memory()["cpu_bytes"]
    count = 0
    for directory in roots:
        for current, dirs, files in os.walk(directory, followlinks=False):
            dirs[:] = [name for name in dirs if "test80" not in name.lower()]
            for name in sorted(files):
                path = Path(current) / name
                try:
                    if not path.is_symlink() and path.stat().st_size >= 4 * 2**20:
                        drop(path)
                        count += 1
                except OSError:
                    pass
                if count and count % 40 == 0 and memory()["cpu_bytes"] <= 80 * GIB:
                    return before, memory()["cpu_bytes"], count
    return before, memory()["cpu_bytes"], count


def gpu_sample():
    fields = "index,memory.total,memory.used,utilization.gpu"
    output = subprocess.check_output(
        ["ppu-smi", f"--query-ppu={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=2,
    )
    cards = [[int(value.strip()) for value in row.split(",")] for row in output.splitlines()]
    return {index: (total, used, util) for index, total, used, util in cards}


def active():
    jobs = []
    for path in OPS.glob("task-*.json"):
        row = json.loads(path.read_text())
        if row["status"] != "RUNNING":
            continue
        try:
            os.kill(row["pid"], 0)
            identity = Path(f'/proc/{row["pid"]}/stat').read_text().rsplit(")",1)[1].split()[19]
            if identity == row["process_start"]:
                jobs.append(row)
        except (OSError, IndexError):
            pass
    return jobs


def notify_group(job, signum):
    try:
        if os.getpgid(job["pid"]) == job["pid"]:
            os.killpg(job["pid"], signum)
    except ProcessLookupError:
        pass


def monitor():
    path = OPS / "resource.csv"
    stop = OPS / "monitor.stop"
    peaks = {}
    gpu = {}
    initial = memory()
    counters = {"reclaims": 0, "warnings": 0, "blocks": 0, "stops": 0, "emergency": 0}
    previously = 0
    last_reclaim = 0
    stopped = set()
    with path.open("a", newline="") as stream, (OPS / "resource_events.jsonl").open("a") as events:
        writer = None
        count = 0
        while True:
            tick = time.time()
            sample = memory()
            jobs = active()
            if count % 3 == 0:
                try:
                    gpu = gpu_sample()
                except (subprocess.SubprocessError, ValueError):
                    gpu = {}
            usage = sample["cpu_bytes"] / GIB
            level = sum(usage >= limit for limit in (110, 120, 125, 129))
            data = {
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                **sample,
                "disk_free_bytes": os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize,
                "tasks": len(jobs),
                **{f"ppu{i}_{key}": (gpu[i][index] if i in gpu else "") for i in (0, 1)
                   for index, key in enumerate(("total_mib", "used_mib", "util_pct"))},
                **{f"ppu{i}_tasks": sum(j["gpu"] == i for j in jobs) for i in (0, 1)},
                "volume_tasks": sum(j["volume"] for j in jobs),
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=data)
                if not stream.tell():
                    writer.writeheader()
            writer.writerow(data)
            stream.flush()
            for key, value in data.items():
                if isinstance(value, int):
                    peaks[key] = max(peaks.get(key, 0), value)
            if level > previously:
                for index, key in enumerate(("warnings", "blocks", "stops", "emergency"), 1):
                    if previously < index <= level:
                        counters[key] += 1
                events.write(json.dumps({"time": tick, "event": "MEMORY_LEVEL", "gib": usage,
                                         "level": level, "tasks": [j["name"] for j in jobs]}) + "\n")
            previously = level
            if level >= 3 or tick >= DEADLINE - 45:
                ordered = sorted(jobs, key=lambda j: (j["volume"], j["priority"]), reverse=True)
                eligible = [j for j in ordered if j["pid"] not in stopped]
                stopping = eligible if level >= 4 or tick >= DEADLINE - 45 else eligible[:1]
                for job in stopping:
                    stopped.add(job["pid"])
                    notify_group(job, signal.SIGTERM)
                    events.write(json.dumps({"time": tick, "event": "SIGTERM", "target": job["name"]}) + "\n")
            if tick >= DEADLINE:
                for job in jobs:
                    notify_group(job, signal.SIGKILL)
                break
            if usage >= 106 and tick - last_reclaim >= 30:
                last_reclaim = tick
                before, after, n = reclaim()
                counters["reclaims"] += 1
                events.write(json.dumps({"time": tick, "event": "FADVISE", "before": before,
                                         "after": after, "files": n}) + "\n")
            events.flush()
            if count % 10 == 0 or stop.is_file():
                atomic_json(OPS/"resource_summary.json", {"initial": initial, "max": peaks,
                            "guard": counters, "coverage_ended": stop.is_file(), "last": data})
            if stop.is_file():
                break
            count += 1
            time.sleep(max(0.05, 1 - (time.time() - tick)))


def run(args):
    profile = OPS / f"task-{args.name}.json"
    if Path(args.name).name != args.name or not args.command:
        raise ValueError("invalid task")
    stdout = OPS / f"{args.name}.log"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        env[variable] = "2"
    command = args.command[1:] if args.command[0] == "--" else args.command
    while time.time() < DEADLINE - 60:
        with (OPS/"admission.lock").open("a") as registry:
            fcntl.flock(registry, fcntl.LOCK_EX)
            jobs = active()
            if any(j["name"] == args.name for j in jobs):
                raise RuntimeError(f"task already running: {args.name}")
            if (len(jobs) < 6 and (not args.volume or not any(j["volume"] for j in jobs))
                    and memory()["cpu_bytes"] < 118 * GIB):
                if args.gpu >= 0:
                    total, used, _ = gpu_sample()[args.gpu]
                    reservations = [j["gpu_gib"] for j in jobs if j["gpu"] == args.gpu]
                    if len(reservations) >= 3 or max(sum(reservations) * 1024, used) + args.gpu_gib * 1024 >= .85*total:
                        time.sleep(0.15)
                        continue
                with stdout.open("a") as log:
                    print(f"{datetime.now().astimezone()} starting {command}", file=log, flush=True)
                    started = time.monotonic()
                    worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                identity = Path(f"/proc/{worker.pid}/stat").read_text().rsplit(")",1)[1].split()[19]
                record = {"name": args.name, "pid": worker.pid, "process_start": identity,
                          "gpu": args.gpu, "gpu_gib": args.gpu_gib, "volume": args.volume,
                          "priority": args.priority, "started": datetime.now().astimezone().isoformat(),
                          "status": "RUNNING", "command": command}
                atomic_json(profile, record)
                break
        time.sleep(2)
    else:
        return 99
    try:
        exit_code = worker.wait(timeout=max(1, DEADLINE - time.time()))
    except subprocess.TimeoutExpired:
        notify_group(record, signal.SIGKILL)
        exit_code = worker.wait()
    atomic_json(profile, {**record, "status": "EXITED", "code": exit_code,
                         "ended": datetime.now().astimezone().isoformat(),
                         "seconds": time.monotonic() - started})
    return exit_code


def main():
    OPS.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    sub.add_parser("monitor")
    sub.add_parser("reclaim")
    runner = sub.add_parser("run")
    runner.add_argument("--gpu", type=int, default=-1)
    runner.add_argument("--gpu-gib", type=int, default=12)
    runner.add_argument("--priority", type=int, default=0)
    runner.add_argument("--volume", action="store_true")
    runner.add_argument("name")
    runner.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.kind == "monitor":
        monitor()
    elif args.kind == "reclaim":
        print(reclaim(), flush=True)
    else:
        sys.exit(run(args))


if __name__ == "__main__":
    main()
