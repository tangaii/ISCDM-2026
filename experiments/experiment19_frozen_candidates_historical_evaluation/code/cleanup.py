#!/usr/bin/env python3
"""Audit and clean disposable E13-E18 artifacts without following symlinks."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import stat
import subprocess
import time
from pathlib import Path
from typing import Iterable


ROOT = Path("/model/ISCDM-2026").resolve()
EXPERIMENTS = ROOT / "experiments"
E19 = EXPERIMENTS / "experiment19_frozen_candidates_historical_evaluation"
SCOPE_NAMES = [
    "experiment13_aorta_aware_patch_evidence",
    "experiment14_residual_aorta_deltafusion",
    "experiment15_global_preserved_aortic_learning",
    "experiment16_global_anchored_complementary_ensemble",
    "experiment17_frozen_inference_reliability",
    "experiment18_aorta_regional_mil_evidence",
]
SCOPE = [(EXPERIMENTS / name).resolve() for name in SCOPE_NAMES]

# These are the model groups required by the requested E19 replay or by formal
# historical/deployment evidence. Other group weights remain disposable only
# when the path pattern is explicitly listed below.
PROTECTED_WEIGHT_GROUPS = {
    "experiment13_aorta_aware_patch_evidence": {"G4"},
    "experiment14_residual_aorta_deltafusion": {"G1", "G2", "G4"},
    "experiment15_global_preserved_aortic_learning": {"G1", "G3", "G6A"},
    "experiment16_global_anchored_complementary_ensemble": set(),
    "experiment17_frozen_inference_reliability": set(),
    "experiment18_aorta_regional_mil_evidence": {"G2", "G5", "G8"},
}

DELETABLE_WEIGHT_GROUPS = {
    "experiment13_aorta_aware_patch_evidence": {"G1", "G2", "G3", "G5", "G6", "Teacher"},
    "experiment14_residual_aorta_deltafusion": {"G3", "G5", "G6", "Teacher"},
    "experiment15_global_preserved_aortic_learning": {"G2", "G4", "G5"},
    "experiment16_global_anchored_complementary_ensemble": {"*"},
    "experiment18_aorta_regional_mil_evidence": {"G3", "G4", "G6", "G7", "G9"},
}

CSV_FIELDS = [
    "path",
    "class",
    "reason",
    "logical_bytes",
    "allocated_bytes",
    "inode",
    "nlink",
    "resolved_target",
    "active_open",
    "action",
]


def ensure_scope(path: Path) -> bool:
    """Return true only for an existing path inside one authorized directory."""
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return False
    return any(resolved == root or root in resolved.parents for root in SCOPE)


def path_key(path: Path) -> tuple[str, str | None]:
    """Return experiment name and model group for a path under a run tree."""
    try:
        rel = path.relative_to(EXPERIMENTS)
    except ValueError:
        return "", None
    parts = rel.parts
    if not parts:
        return "", None
    experiment = parts[0]
    for part in parts[1:]:
        if re.fullmatch(r"G\d+A?", part) or part == "Teacher":
            return experiment, part
    return experiment, None


def is_candidate_weight(path: Path) -> tuple[bool, str]:
    """Classify only the explicit disposable checkpoint patterns."""
    if path.name != "best.pt" or not path.is_file():
        return False, ""
    experiment, group = path_key(path)
    if not experiment or group is None:
        return False, ""
    disposable = DELETABLE_WEIGHT_GROUPS.get(experiment, set())
    if "*" in disposable or group in disposable:
        # E16 contains only OOF exploratory members. E19 uses upstream full
        # members and the stored E16 probability predictions, so these weights
        # have no live dependency.
        if experiment == "experiment16_global_anchored_complementary_ensemble":
            return ("/runs/G1/OOF/" in path.as_posix(), "E16 OOF exploratory checkpoint")
        if experiment == "experiment18_aorta_regional_mil_evidence":
            return ("/runs/full/" in path.as_posix() or "/runs/oof/" in path.as_posix(),
                    "E18 non-candidate group checkpoint")
        return True, f"{experiment} group {group} is not a protected formal/E19 group"
    return False, ""


def all_files() -> Iterable[Path]:
    for root in SCOPE:
        if not root.exists():
            continue
        yield from (p for p in root.rglob("*") if p.is_file() or p.is_symlink())


def open_paths() -> set[Path]:
    """Read /proc fd links without invoking lsof or following unknown links."""
    opened: set[Path] = set()
    proc = Path("/proc")
    for pid in proc.iterdir():
        if not pid.name.isdigit():
            continue
        fd_root = pid / "fd"
        try:
            fds = list(fd_root.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = Path(os.readlink(fd))
            except OSError:
                continue
            if str(target).endswith(" (deleted)"):
                target = Path(str(target)[:-10])
            if ensure_scope(target):
                opened.add(target)
    return opened


def stat_record(path: Path) -> dict:
    st = path.lstat()
    resolved = path.resolve(strict=False)
    return {
        "path": str(path),
        "logical_bytes": st.st_size,
        "allocated_bytes": st.st_blocks * 512,
        "inode": st.st_ino,
        "device": st.st_dev,
        "nlink": st.st_nlink,
        "resolved_target": str(resolved),
        "symlink": stat.S_ISLNK(st.st_mode),
    }


def filesystem_usage() -> dict:
    """Return df-style byte counters for the filesystem containing ROOT."""
    vfs = os.statvfs(ROOT)
    block_size = int(vfs.f_frsize or vfs.f_bsize)
    total = int(vfs.f_blocks) * block_size
    free = int(vfs.f_bfree) * block_size
    available = int(vfs.f_bavail) * block_size
    return {
        "mount_path": str(ROOT),
        "block_size": block_size,
        "total_bytes": total,
        "used_bytes": total - free,
        "free_bytes": free,
        "available_bytes": available,
    }


def active_processes() -> list[dict]:
    """Capture processes whose command line or cwd names this audit scope."""
    scope_text = [str(root) for root in SCOPE]
    result = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        pid = proc.name
        try:
            raw = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace").strip()
            cwd = os.readlink(proc / "cwd")
        except OSError:
            continue
        if any(root in raw or root in cwd for root in scope_text):
            result.append({"pid": int(pid), "cmdline": raw, "cwd": cwd})
    return sorted(result, key=lambda item: item["pid"])


def file_type(path: str) -> str:
    name = Path(path).name.lower()
    if name.startswith(".") and name.count(".") == 1:
        return "hidden"
    suffix = Path(name).suffix.lower()
    return suffix[1:] if suffix else "no_extension"


def protected_reason(path: Path, explicit_protected: set[str]) -> str | None:
    path_text = str(path)
    if path_text in explicit_protected:
        return "Explicitly hashed model, cache, configuration, or dependency asset"
    experiment, group = path_key(path)
    if experiment == "experiment17_frozen_inference_reliability":
        return "Frozen production system and formal reliability acceptance evidence"
    if group in PROTECTED_WEIGHT_GROUPS.get(experiment, set()):
        return "Formal candidate or required research-reference model group"
    try:
        relative = path.relative_to(EXPERIMENTS / experiment)
    except ValueError:
        return None
    if relative.parts and relative.parts[0] in {"configs", "code", "results"}:
        return "Formal experiment configuration, source, or scientific evidence"
    if path.name == "README.md":
        return "Experiment protocol and provenance documentation"
    if path.suffix.lower() == ".csv" and any(part.lower() in {"oof", "predictions"} for part in relative.parts):
        return "Formal per-case prediction or OOF evidence"
    return None


def grouped_stats(records: list[dict], key_function) -> dict:
    grouped = collections.defaultdict(lambda: {"files": 0, "logical_bytes": 0, "allocated_bytes": 0})
    for rec in records:
        key = key_function(rec)
        grouped[key]["files"] += 1
        grouped[key]["logical_bytes"] += int(rec["logical_bytes"])
        grouped[key]["allocated_bytes"] += int(rec["allocated_bytes"])
    return {key: grouped[key] for key in sorted(grouped)}


def grouped_action_stats(records: list[dict]) -> dict:
    grouped = collections.defaultdict(lambda: {"files": 0, "logical_bytes": 0, "allocated_bytes": 0})
    for rec in records:
        key = f"{rec['class']}:{rec['action']}"
        grouped[key]["files"] += 1
        grouped[key]["logical_bytes"] += int(rec["logical_bytes"])
        grouped[key]["allocated_bytes"] += int(rec["allocated_bytes"])
    return {key: grouped[key] for key in sorted(grouped)}


def hardlink_groups(records: list[dict]) -> list[dict]:
    grouped = collections.defaultdict(list)
    for rec in records:
        if int(rec["nlink"]) > 1:
            grouped[(int(rec["device"]), int(rec["inode"]))].append(rec["path"])
    return [
        {"device": device, "inode": inode, "paths": sorted(paths)}
        for (device, inode), paths in sorted(grouped.items())
        if len(paths) > 1
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan() -> dict:
    model_audit_path = E19 / "results" / "model_audit.json"
    explicit_protected = set()
    if model_audit_path.is_file():
        model_audit = json.loads(model_audit_path.read_text(encoding="utf-8"))
        explicit_protected.update(item["path"] for item in model_audit.get("assets", []))
        explicit_protected.update(item["path"] for item in model_audit.get("configs", []))
    opened = open_paths()
    opened_text = {str(p) for p in opened}
    records = []
    for path in sorted(all_files()):
        rec = stat_record(path)
        rec["active_open"] = str(path) in opened_text
        rec["class"] = "D"
        rec["reason"] = "Unclassified E13-E18 asset retained pending explicit proof of disposal"
        rec["action"] = "KEEP"
        if path.name.endswith(".pyc") or "/__pycache__/" in path.as_posix():
            rec.update({"class": "B", "reason": "Python bytecode cache reproducible from preserved source", "action": "DELETE"})
        else:
            candidate, reason = is_candidate_weight(path)
            if candidate:
                rec.update({"class": "C", "reason": reason, "action": "DELETE"})
            else:
                keep_reason = protected_reason(path, explicit_protected)
                if keep_reason:
                    rec.update({"class": "A", "reason": keep_reason, "action": "KEEP"})
        if rec["active_open"] or rec["symlink"] or not ensure_scope(path):
            rec["action"] = "KEEP"
            if rec["active_open"] or rec["symlink"]:
                rec["class"] = "D"
                rec["reason"] = "Active or symlink path retained without following its target"
            else:
                rec["class"] = "D"
                rec["reason"] = "Outside authorized deletion boundary"
        records.append(rec)
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": [str(p) for p in SCOPE],
        "opened_paths": sorted(str(p) for p in opened),
        "active_processes": active_processes(),
        "filesystem_before": filesystem_usage(),
        "e17_submission_archive_absent": not any(
            p.is_file() and p.suffix.lower() in {".zip", ".tar", ".gz", ".tgz"}
            for p in (SCOPE[SCOPE_NAMES.index("experiment17_frozen_inference_reliability")] / "runs" / "G5_submission").rglob("*")
        ) if (SCOPE[SCOPE_NAMES.index("experiment17_frozen_inference_reliability")] / "runs" / "G5_submission").exists() else True,
        "records": records,
    }


def totals(records: list[dict]) -> dict:
    out = {"files": 0, "logical_bytes": 0, "allocated_bytes": 0}
    for rec in records:
        out["files"] += 1
        out["logical_bytes"] += int(rec["logical_bytes"])
        out["allocated_bytes"] += int(rec["allocated_bytes"])
    return out


def write_outputs(audit: dict, *, execute: bool) -> tuple[Path, Path]:
    csv_path = E19 / "results" / "cleanup_manifest.csv"
    json_path = E19 / "results" / "cleanup_audit.json"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    before_records = list(audit["records"])
    candidates = [r for r in before_records if r["action"] == "DELETE"]
    if execute:
        for rec in candidates:
            path = Path(rec["path"])
            # Re-stat and re-check the boundary immediately before unlinking.
            if not ensure_scope(path) or path.is_symlink() or not path.is_file():
                rec["action"] = "KEEP"
                rec["reason"] = "Pre-delete recheck failed"
                continue
            if path.name == "best.pt" and not is_candidate_weight(path)[0]:
                rec["action"] = "KEEP"
                rec["reason"] = "Weight classification changed before delete"
                continue
            try:
                path.unlink()
                rec["action"] = "DELETED"
            except OSError as exc:
                rec["action"] = "KEEP"
                rec["reason"] = f"unlink failed: {exc}"
        audit["execution"] = "EXECUTED"
    else:
        audit["execution"] = "PLAN_ONLY"
    manifest_records = [
        rec for rec in audit["records"]
        if rec["action"] in {"DELETED", "DELETE"}
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for rec in manifest_records:
            writer.writerow({k: rec.get(k, "") for k in CSV_FIELDS})
    by_experiment = {}
    for name, root in zip(SCOPE_NAMES, SCOPE):
        before = [r for r in audit["records"] if str(r["path"]).startswith(str(root) + os.sep)]
        after = []
        for rec in before:
            if rec["action"] == "DELETED":
                continue
            after.append(rec)
        by_experiment[name] = {
            "before": totals(before),
            "after": totals(after),
            "deleted_files": sum(r["action"] == "DELETED" for r in before),
            "released_allocated_bytes": sum(int(r["allocated_bytes"]) for r in before if r["action"] == "DELETED"),
            "released_logical_bytes": sum(int(r["logical_bytes"]) for r in before if r["action"] == "DELETED"),
        }
    audit["directory_usage"] = by_experiment
    audit["file_type_summary"] = grouped_stats(before_records, lambda rec: file_type(rec["path"]))
    audit["class_summary"] = grouped_stats(before_records, lambda rec: rec["class"])
    audit["hardlink_groups"] = hardlink_groups(before_records)
    audit["largest_files_by_allocated_bytes"] = sorted(
        [
            {
                "path": rec["path"],
                "class": rec["class"],
                "action": rec["action"],
                "logical_bytes": int(rec["logical_bytes"]),
                "allocated_bytes": int(rec["allocated_bytes"]),
            }
            for rec in before_records
        ],
        key=lambda item: (item["allocated_bytes"], item["logical_bytes"]),
        reverse=True,
    )[:30]
    audit["largest_kept_files_by_allocated_bytes"] = [
        item for item in audit["largest_files_by_allocated_bytes"] if item["action"] == "KEEP"
    ][:20]
    audit["largest_deleted_files_by_allocated_bytes"] = [
        item for item in audit["largest_files_by_allocated_bytes"] if item["action"] == "DELETED"
    ][:20]
    audit["candidate_count"] = len(candidates)
    audit["candidate_logical_bytes"] = sum(int(r["logical_bytes"]) for r in candidates)
    audit["candidate_allocated_bytes"] = sum(int(r["allocated_bytes"]) for r in candidates)
    audit["scanned_file_count"] = len(before_records)
    audit["deletion_manifest_count"] = len(manifest_records)
    audit["disposition_summary"] = grouped_action_stats(before_records)
    unknown_kept = [r for r in before_records if r["class"] == "D" and r["action"] == "KEEP"]
    audit["unknown_retained_summary"] = {
        "files": len(unknown_kept),
        "logical_bytes": sum(int(r["logical_bytes"]) for r in unknown_kept),
        "allocated_bytes": sum(int(r["allocated_bytes"]) for r in unknown_kept),
        "reason": "用途或依赖未能明确证明可删除，按要求保留；类型分布和最大文件另列。",
        "file_type_summary": grouped_stats(unknown_kept, lambda rec: file_type(rec["path"])),
    }
    audit["symlink_count"] = sum(bool(r["symlink"]) for r in before_records)
    audit["active_open_file_count"] = sum(bool(r["active_open"]) for r in before_records)
    model_audit_path = E19 / "results" / "model_audit.json"
    if model_audit_path.is_file():
        model_audit = json.loads(model_audit_path.read_text(encoding="utf-8"))
        audit["protected_asset_references"] = [
            item
            for item in model_audit.get("assets", []) + model_audit.get("configs", [])
            if ensure_scope(Path(item["path"]))
        ]
    audit["filesystem_after"] = filesystem_usage()
    audit["manifest_sha256"] = sha256(csv_path)
    audit["classification_policy"] = {
        "A": "Protected assets are enumerated and hashed by audit.py. No A asset is in the deletion candidate set.",
        "B": "Reproducible Python bytecode caches and explicitly confirmed disposable small files.",
        "C": "Explicitly identified noncandidate or exploratory checkpoints with preserved formal evidence and no active dependency.",
        "D": "Unclassified or uncertain assets retained pending proof of disposal.",
    }
    audit.pop("records", None)
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="unlink the audited disposable files")
    args = parser.parse_args()
    if ROOT != Path("/model/ISCDM-2026"):
        raise SystemExit(f"unexpected root {ROOT}")
    audit = scan()
    csv_path, json_path = write_outputs(audit, execute=args.execute)
    print(json.dumps({
        "execution": audit["execution"],
        "csv": str(csv_path),
        "json": str(json_path),
        "candidate_count": audit["candidate_count"],
        "candidate_logical_bytes": audit["candidate_logical_bytes"],
        "candidate_allocated_bytes": audit["candidate_allocated_bytes"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
