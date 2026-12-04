"""Shared paths, atomic outputs and runtime limits for E08."""
from __future__ import annotations

import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
E07 = ROOT.parent / "experiment07_safe_recovery_innovation"
E08 = ROOT.parent / "experiment08_aorta_fidelity_robust_diagnosis"
sys.dont_write_bytecode = True
sys.path.extend([str(E07 / "code"), str(E07 / "vendor/flexict"), str(E07 / "envs/madunet_pkgs")])
G1 = E07 / "runs/G1_baseline/ctagan_official_continuation/best.pt"
G4 = E07 / "runs/G4_aorta_refinement"
REFINERS = {"A": None, "B": G4 / "refiner_ctagan/best.pt", "C": G4 / "refiner_ctagan_aorta_prior/best.pt"}
REFINERS["G3-A"] = E08 / "runs/G3_roi_refinement/A/best.pt"
for _variant in ("G2-A", "G2-B", "G2-C"):
    REFINERS[_variant] = ROOT / f"runs/G2_generator_refinement/{_variant}/best.pt"
FLEXICT = E07 / "recovery/official_weights/flexict/FlexiCT-3D.safetensors"
PREP = ROOT / "runs/G0_preparation"
CACHE = PREP / "classifier_1p5mm"
SHARED_NCCT_CACHE = E08 / "runs/G0_preparation/classifier_1p5mm"
DATA = PROJECT / "训练验证"
ROI = E07 / "runs/G0_recovery/aorta_roi_reference"
with (ROOT / "configs/experiment_config.json").open(encoding="utf-8") as stream:
    _run_config = json.load(stream)
DEADLINE = datetime.fromisoformat(_run_config["deadline_beijing"]).timestamp()
STOP_TRAIN_AT = datetime.fromisoformat(_run_config["training_stop_beijing"]).timestamp()

def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty CSV {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def cases(split: str) -> list[dict]:
    from cohort import selected_rows

    count = {"train": 158, "val": 40, "test": 200}
    rows = sorted(selected_rows(split), key=lambda row: row["id"])
    if len(rows) != count[split] or len({row["id"] for row in rows}) != count[split]:
        raise ValueError(f"unexpected cohort {split} with {len(rows)} rows")
    return rows


def test_case_ids_without_labels() -> list[dict]:
    identifiers = []
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        id_index, split_index = header.index("id"), header.index("split")
        identifiers = sorted(row[id_index] for row in reader if row[split_index] == "test")
    if len(identifiers) != 200 or len(set(identifiers)) != 200:
        raise ValueError(f"expected 200 unique test IDs, got {len(identifiers)}")
    missing = [case_id for case_id in identifiers if not ncct_path("test", case_id).is_file()]
    if missing:
        raise FileNotFoundError(f"missing selected test NCCT files, first: {missing[:3]}")
    return [{"id": case_id} for case_id in identifiers]


def ncct_path(split: str, case_id: str) -> Path:
    return DATA / split / "plain" / f"{case_id}_plain_0000.nii.gz"


def drop_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def torch_runtime():
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def amp(device):
    import torch

    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


class Stop:
    def __init__(self, until: float = DEADLINE):
        self.requested = False
        self.until = until
        signal.signal(signal.SIGTERM, self._stop)
        signal.signal(signal.SIGINT, self._stop)

    def _stop(self, _signum, _frame):
        self.requested = True

    def __bool__(self) -> bool:
        return self.requested or time.time() >= self.until
