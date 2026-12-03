#!/usr/bin/env python3
"""Restore selected small historical artifacts from the filtered GitHub clone."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


ALLOWED_SUFFIXES = {".py", ".json", ".csv", ".md", ".txt", ".log", ".jsonl", ".sha256"}
EXPERIMENTS = [
    "experiment03_aorta_generalization",
    "experiment04_scta_diagnostic_optimization",
    "experiment05_external_generalization",
    "experiment06_paper_guided_innovation",
]
RUN_TREES = {
    "experiment03_aorta_generalization": [
        "runs/G0_audit",
        "runs/G2_ctagan_refine/G2-A",
        "runs/G2_ctagan_refine/G2-B",
        "runs/G2_ctagan_refine/E03_G2-B_best/full_val",
        "runs/G2_ctagan_refine/generation_comparison.json",
        "runs/G3_scta_only",
        "runs/G4_ncct_scta_fusion",
        "runs/classification_comparison.json",
        "runs/classification_comparison_per_case.csv",
    ],
    "experiment04_scta_diagnostic_optimization": [
        "runs/G0_audit",
        "runs/G2_full_aorta_fusion",
        "runs/G3_ctagan_refine",
        "runs/G4_final",
    ],
    "experiment05_external_generalization": [
        "runs/G0_audit",
        "runs/G1_dense_ctagan",
        "runs/G2_domain_flexict",
        "runs/G3_aorta_generation",
        "runs/G4_fold_safe_cv",
        "runs/G5_final_external",
    ],
    "experiment06_paper_guided_innovation": [
        "runs/G0_foundation",
        "runs/G1_contrast_aware_ctagan",
        "runs/G1_dense_ctagan",
        "runs/G1_fold_safe_cv/leakage_guard.json",
        "runs/G1_fold_safe_cv_controls/pooled_two_fold_metrics.json",
        "runs/G1_fold_safe_cv_kd/pooled_two_fold_metrics.json",
        "runs/G2_aortadiff",
        "runs/G3_piad",
        "runs/G4_cta_teacher_kd/metrics.json",
        "runs/G4_cta_teacher_kd/pooled_two_fold_metrics.json",
        "runs/G5_final_selection",
        "runs/provenance.json",
    ],
}


def git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return result.stdout


def selected_paths(repo: Path, commit: str, max_bytes: int) -> list[tuple[str, str, int]]:
    tree_roots = ["总结"]
    for experiment in EXPERIMENTS:
        base = f"experiments/{experiment}"
        tree_roots.extend(
            [
                f"{base}/code",
                f"{base}/configs",
                f"{base}/final_selection",
                f"{base}/report.md",
            ]
        )
    output = git(repo, "ls-tree", "-r", "-l", "-z", commit, "--", *tree_roots)
    selected: list[tuple[str, str, int]] = []
    for record in output.split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, kind, oid, raw_size = metadata.decode("ascii").split(maxsplit=3)
        path = raw_path.decode("utf-8", "surrogateescape")
        if kind != "blob" or mode not in {"100644", "100755"}:
            continue
        pure_path = Path(path)
        if pure_path.suffix.lower() not in ALLOWED_SUFFIXES and path != "总结":
            continue
        if any(part in {"cache", "visualizations", "__pycache__", "checkpoints"} for part in pure_path.parts):
            continue
        if pure_path.name.startswith("review_") or pure_path.name.endswith(".pyc"):
            continue
        if raw_size == "-":
            continue
        size = int(raw_size)
        if size > max_bytes:
            continue
        selected.append((path, oid, size))
    return selected


def restore(repo: Path, root: Path, commit: str, max_bytes: int) -> tuple[int, int]:
    paths = selected_paths(repo, commit, max_bytes)
    total_bytes = 0
    restored = 0
    object_ids = "".join(f"{oid}\n" for _, oid, _ in paths).encode("ascii")
    batch = git(repo, "cat-file", "--batch", data=object_ids)
    offset = 0
    for relative, oid, size in paths:
        destination = root / relative
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite existing path: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        line_end = batch.index(b"\n", offset)
        header = batch[offset:line_end].decode("ascii").split()
        if len(header) != 3 or header[0] != oid or header[1] != "blob" or int(header[2]) != size:
            raise IOError(f"invalid batch object while restoring {relative}")
        content_start = line_end + 1
        content_end = content_start + size
        content = batch[content_start:content_end]
        if len(content) != size or batch[content_end:content_end + 1] != b"\n":
            raise IOError(f"size mismatch while restoring {relative}")
        temporary = destination.with_name(destination.name + ".restore.tmp")
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        total_bytes += size
        restored += 1
        offset = content_end + 1
    return restored, total_bytes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--max-bytes", type=int, default=5 * 1024 * 1024)
    args = parser.parse_args()
    restored, total_bytes = restore(args.repo, args.root, args.commit, args.max_bytes)
    print(f"restored_files={restored} restored_bytes={total_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
