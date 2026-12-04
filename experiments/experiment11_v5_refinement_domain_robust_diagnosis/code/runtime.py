"""Fixed split paths, content identities and runtime services for E11."""
from datetime import datetime
import csv
import hashlib
import os
from pathlib import Path
import sys

from ops import DEADLINE, ROOT, PROJECT, RUNS, atomic_json, drop

E07 = PROJECT / "experiments/experiment07_safe_recovery_innovation"
E08 = PROJECT / "experiments/experiment08_aorta_fidelity_robust_diagnosis"
E09 = PROJECT / "experiments/experiment09_aorta_refinement_ensemble"
E10 = PROJECT / "experiments/experiment10_v5_cross_generator_joint_optimization"
V5_CODE = E10 / "code/v5"
CLASS_CODE = E10 / "code/classifier"
sys.dont_write_bytecode = True
sys.path[:0] = [str(CLASS_CODE), str(V5_CODE)]
from common import FLEXICT, Stop, amp, cases, ncct_path, read_json, torch_runtime, write_csv  # noqa: E402
from views import DHW, VERSION  # noqa: E402

G0 = RUNS / "G0"
ROI = E07 / "runs/G0_recovery/aorta_roi_reference"
GEN_ROOT = E10 / "runs/G1_generation"
VENDOR = E10 / "vendor/ISICDM-2026-Challenge-4/runs"
WEIGHTS = {
    "v2": VENDOR / "cta_improved_v2/generator_best.pt",
    "v4": VENDOR / "cta_structure_v4/generator_blend.pt",
    "v5_refiner": VENDOR / "cta_aorta_v5/refiner_best.pt",
    "flexict": FLEXICT,
    "g1": E07 / "runs/G1_baseline/ctagan_official_continuation/best.pt",
    "g3a_refiner": E08 / "runs/G3_roi_refinement/A/best.pt",
    "totalseg_fast": E07 / ("recovery/official_weights/totalsegmentator/"
                           "Dataset297_TotalSegmentator_total_3mm_1559subj/"
                           "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"),
}
EXPECTED = {
    "v2": "35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce",
    "v4": "a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233",
    "v5_refiner": "fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263",
    "g1": "74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521",
    "g3a_refiner": "abea1e922291d0af95fb0dab2fabe968ce466063c4e8d7faee31b89818b34ee0",
    "flexict": "973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47",
    "totalseg_crop": "3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270",
    "totalseg_fast": "1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac",
}
V5_HASHES = {key: EXPECTED[key] for key in ("v2", "v4", "v5_refiner")}
V5_CHAIN_SHA = hashlib.sha256(":".join(V5_HASHES.values()).encode()).hexdigest()
LINEAGES = {
    "V5": {"protocol": VERSION, "generator_sha256": V5_CHAIN_SHA,
           "refiner_sha256": EXPECTED["v5_refiner"], "inference_batch_size": 96, "restoration": "full"},
    "G3-A": {"protocol": VERSION, "generator_sha256": EXPECTED["g1"],
             "refiner_sha256": EXPECTED["g3a_refiner"], "inference_batch_size": 1, "restoration": "full"},
}
CACHE_ROOTS = {
    "NCCT": E08 / "runs/G0_preparation/classifier_1p5mm",
    "G3-A": E09 / "runs/G0_preparation/classifier_1p5mm",
    "V5": E10 / "runs/G0_preparation/classifier_1p5mm",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return value


def identity(path, digest=None):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    result = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if digest is not None:
        result["sha256"] = digest
    return result


def checked_weights(roles, declared=None):
    result = {}
    for role in roles:
        item = declared[role] if declared is not None else {}
        path = Path(item["path"] if declared is not None else WEIGHTS[role]).resolve(strict=True)
        value = sha256(path)
        expected = item.get("sha256", EXPECTED.get(role))
        if ((declared is not None and not expected) or (expected and value != expected)
                or (role in EXPECTED and value != EXPECTED[role])):
            raise ValueError(f"weight SHA256 mismatch {role}: {path}")
        result[role] = {"path": str(path), "sha256": value}
    return result


def stop_signal():
    return Stop(DEADLINE - 8)


def cta_path(split, case_id):
    return PROJECT / "训练验证" / split / "enhance" / f"{case_id}_enhance.nii.gz"


def v5_output(split, case_id):
    return GEN_ROOT / ("output_test" if split == "test" else "output_dev") / f"{case_id}_enhance.nii.gz"


def cache_path(split, domain, case_id):
    return CACHE_ROOTS[domain] / split / domain / f"{case_id}.npy"


def audit_path(split, domain):
    return G0 / f"{split}-{domain}.json"


def audited(split, domain):
    manifest = read_json(audit_path(split, domain))
    expected = {row["id"] for row in cases(split)}
    if (manifest["status"] != "COMPLETE" or manifest["domain"] != domain
            or manifest["split"] != split or set(manifest["cases"]) != expected):
        raise ValueError(f"{split}/{domain} failed the full fixed-cohort cache audit")
    for case_id, item in manifest["cases"].items():
        if identity(item["cache"]["path"]) != {k:v for k,v in item["cache"].items() if k != "sha256"}:
            raise ValueError(f"audited cache changed: {split}/{domain}/{case_id}")
    return manifest["cases"]


def json_digest(value):
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

PRIOR_WEIGHTS = {
    "totalseg_fast": WEIGHTS["totalseg_fast"],
    "totalseg_crop": E07 / ("recovery/official_weights/totalsegmentator/"
                           "Dataset298_TotalSegmentator_total_6mm_1559subj/"
                           "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"),
}
WEIGHTS.update(PRIOR_WEIGHTS)
