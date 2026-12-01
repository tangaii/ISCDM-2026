"""Filesystem, provenance and partition entry points for Experiment 05."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
E02 = EXP.parent / "experiment02_paper_backbones"
# Historical E03 sources are vendored under this recovery experiment.  The
# original experiment directory was on the lost server and is intentionally
# not assumed to exist here.
E03 = EXP.parent / "experiment03_aorta_generalization"
E04 = EXP.parent / "experiment04_scta_diagnostic_optimization"
if not E03.is_dir():
    E03 = EXP / "recovery/historical_code/experiment03_aorta_generalization"
if not E04.is_dir():
    E04 = EXP / "recovery/historical_code/experiment04_scta_diagnostic_optimization"
FINAL = EXP / "final_selection"
CACHE = EXP / ".cache"
RUNS = EXP / "runs"
AUDIT = RUNS / "G0_audit/audit.json"
PROTOCOL = EXP / "configs/protocol.json"
BASE_GEN = E03 / "runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt"
BASE_CLS = E03 / "runs/G4_ncct_scta_fusion/final.pt"
OFFICIAL_GEN = EXP / "vendor/CTA-GAN/output/Hd/model/netG_A2B_45_32.6358_0.939.pth"
OFFICIAL_FLEXICT = EXP / "vendor/FlexiCT/weights/FlexiCT-3D.pth"

sys.path.extend([str(FINAL), str(E03 / "code")])


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, records):
    if not records:
        raise ValueError("cannot write empty table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def log_json(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def dev_cases():
    cases = {row["id"]: row for row in read_json(AUDIT)["cases"]
             if row["split"] in {"train", "val"} and row["eligible"]}
    with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] in {"train", "val"} and row["id"] in cases:
                cases[row["id"]]["label"] = int(row["label"])
    return cases


def excluded_train_ids():
    return {
        row["id"] for row in read_json(AUDIT)["cases"]
        if row["split"] == "train" and not row["eligible"]
    }


def folds(cases):
    manifest = read_json(E03 / "configs/g1_folds_seed0.json")
    train_ids = {case_id for case_id, case in cases.items() if case["split"] == "train"}
    result = []
    for fold in manifest["folds"]:
        historical_train = set(fold["train_ids"])
        historical_held = set(fold["test_ids"])
        train = sorted((historical_train - excluded_train_ids()) & train_ids)
        held = sorted(historical_held & train_ids)
        if set(train) & set(held) or set(train) | set(held) != train_ids:
            raise ValueError(f"fixed partition mismatch in fold {fold['fold']}")
        train_groups = {cases[i]["patient_group"] for i in train}
        if any(cases[i]["patient_group"] in train_groups for i in held):
            raise ValueError(f"patient overlap in fold {fold['fold']}")
        result.append((fold["fold"], train, held))
    union = [i for _, _, held in result for i in held]
    if len(union) != len(train_ids) or set(union) != train_ids:
        raise ValueError("fixed outer folds must cover unique eligible patients")
    return result


def source_fingerprints(file_paths):
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(set(file_paths))}


def save_checkpoint(path, payload):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
