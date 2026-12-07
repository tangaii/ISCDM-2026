#!/usr/bin/env python3
"""Assemble and analyze fixed Test200 probabilities and formal references."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/model/ISCDM-2026").resolve()
EXP = ROOT / "experiments"
E19 = EXP / "experiment19_frozen_candidates_historical_evaluation"
RUNS = E19 / "runs"
RESULTS = E19 / "results"
E13 = EXP / "experiment13_aorta_aware_patch_evidence"
E14 = EXP / "experiment14_residual_aorta_deltafusion"
E15 = EXP / "experiment15_global_preserved_aortic_learning"
E16 = EXP / "experiment16_global_anchored_complementary_ensemble"
E18 = EXP / "experiment18_aorta_regional_mil_evidence"

METRIC_FIELDS = ("auroc", "acc", "ba", "sen", "spe", "f1", "brier", "logloss", "ece")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261207


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(name: str, value: dict) -> None:
    target = RESULTS / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)


def write_csv(name: str, records: list[dict], fields: list[str] | None = None) -> None:
    target = RESULTS / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(records[0]) if records else []
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
        stream.flush()
    temporary.replace(target)


def csv_rows(path: Path, expected_sha: str | None = None) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha = sha256(path)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"prediction SHA256 differs for {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200:
        raise RuntimeError(f"expected 200 prediction rows in {path}, got {len(rows)}")
    return rows


def jsonl_rows(path: Path, expected_sha: str | None = None) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha = sha256(path)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"member JSONL SHA256 differs for {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 200:
        raise RuntimeError(f"expected 200 member rows in {path}, got {len(rows)}")
    return rows


def metric_record(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape or len(y) == 0 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid labels or probabilities")
    pred = p >= 0.5
    positive = y == 1
    negative = ~positive
    tp = int(np.sum(pred & positive))
    tn = int(np.sum(~pred & negative))
    fp = int(np.sum(pred & negative))
    fn = int(np.sum(~pred & positive))
    sen = tp / max(int(positive.sum()), 1)
    spe = tn / max(int(negative.sum()), 1)
    bins = np.minimum(9, np.floor(p * 10).astype(int))
    ece = 0.0
    for bin_id in np.unique(bins):
        mask = bins == bin_id
        ece += float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
    clipped = np.clip(p, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    mixed = positive.any() and negative.any()
    return {
        "n": int(len(y)),
        "positive": int(positive.sum()),
        "negative": int(negative.sum()),
        "auroc": float(roc_auc_score(y, p)) if mixed else None,
        "acc": float((tp + tn) / len(y)),
        "ba": float((sen + spe) / 2) if mixed else None,
        "sen": float(sen) if positive.any() else None,
        "spe": float(spe) if negative.any() else None,
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "brier": float(np.square(p - y).mean()),
        "logloss": float(-np.where(y == 1, np.log(clipped), np.log1p(-clipped)).mean()),
        "ece": float(ece),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "threshold": 0.5,
        "high_confidence_errors": int(np.sum(((p >= 0.9) | (p <= 0.1)) & (pred != y))),
    }


def require_close(actual: dict, expected: dict, model: str, tolerance: float = 1e-9) -> None:
    for key in ("auroc", "acc", "ba", "sen", "spe", "f1", "brier", "logloss", "ece"):
        if key in expected and expected[key] is not None and abs(float(actual[key]) - float(expected[key])) > tolerance:
            raise RuntimeError(f"{model} recomputed {key} differs from formal historical record: {actual[key]} vs {expected[key]}")
    for key in ("n", "positive", "negative", "tn", "fp", "fn", "tp"):
        if key in expected and actual[key] != expected[key]:
            raise RuntimeError(f"{model} recomputed {key} differs from formal historical record: {actual[key]} vs {expected[key]}")


def read_source(path: Path, expected_sha: str | None, case_meta: dict, model_name: str) -> tuple[dict[str, dict], str]:
    rows = csv_rows(path, expected_sha)
    mapped = {}
    for row in rows:
        case = str(row.get("case_id", row.get("id", "")))
        if case not in case_meta or case in mapped:
            raise RuntimeError(f"unexpected or duplicate case {case} in {model_name}")
        meta = case_meta[case]
        if int(row["label"]) != meta["label"]:
            raise RuntimeError(f"label differs for {model_name} case {case}")
        probability = float(row["probability"])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError(f"invalid probability for {model_name} case {case}")
        mapped[case] = row
    if set(mapped) != set(case_meta):
        raise RuntimeError(f"case set differs for {model_name}")
    return mapped, sha256(path)


def source_path(value: str) -> Path:
    return Path(value)


def source_identity_record(path: Path, expected_sha: str | None, role: str) -> dict:
    actual = sha256(path)
    if expected_sha and actual != expected_sha:
        raise RuntimeError(f"{role} SHA256 differs at {path}")
    return {"path": str(path), "role": role, "sha256": actual, "size_bytes": path.stat().st_size}


def load_cohort() -> list[dict]:
    sys_path = str(E18 / "code")
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from e18_data import samples

    cohort = samples("test")
    if len(cohort) != 200 or len({sample["case_id"] for sample in cohort}) != 200:
        raise RuntimeError("old_Test200 identity is incomplete or duplicated")
    labels = [int(sample["row"]["label"]) for sample in cohort]
    if labels.count(1) != 100 or labels.count(0) != 100:
        raise RuntimeError("old_Test200 label counts differ from the audited freeze")
    return cohort


def make_historical_rows(cohort: list[dict]) -> tuple[list[dict], dict, dict]:
    case_meta = {
        sample["case_id"]: {
            "label": int(sample["row"]["label"]),
            "patient_group": str(sample["row"]["patient_group"]),
            "hospital": str(sample["row"]["hospital"]),
            "equipment": str(sample["row"]["equipment"]),
            "spacing_z_mm": float(sample["row"]["spacing_z"]),
        }
        for sample in cohort
    }
    e14_hist = read_json(E14 / "results/old_test_metrics.json")
    e15_hist = read_json(E15 / "results/old_test_metrics.json")
    e13_audit_path = E13 / "results/historical_audit.json"
    e13_audit = read_json(e13_audit_path)
    if e13_audit.get("status") != "PASS" or len(e13_audit["splits"]["test"]["cases"]) != 200:
        raise RuntimeError("E13 historical input audit is not a passing 200 case freeze")

    files: dict[str, Path] = {}
    expected_hashes: dict[str, str | None] = {}

    system_c_path = EXP / "experiment10_v5_cross_generator_joint_optimization/results/G2_V5_ensemble/test_predictions.csv"
    files["System C"] = system_c_path
    expected_hashes["System C"] = None
    ref = e14_hist.get("references", {}).get("System C", {}).get("sources", {}).get("ensemble")
    if ref:
        expected_hashes["System C"] = ref["sha256"]

    e14_g4_path = E14 / "runs/G4/old_test_predictions.csv"
    files["E14 G4"] = e14_g4_path
    expected_hashes["E14 G4"] = read_json(E14 / "runs/G4/old_test_metrics.json").get("predictions_sha256") if (E14 / "runs/G4/old_test_metrics.json").exists() else None

    for label, group in (("E15 G1", "G1"), ("E15 G3", "G3"), ("E15 G6A", "G6A")):
        record = e15_hist["groups"][group]
        path = Path(record["predictions_path"])
        files[label] = path
        expected_hashes[label] = record.get("predictions_sha256")

    mapped: dict[str, dict[str, dict]] = {}
    sources: dict[str, dict] = {}
    official_metrics: dict[str, dict] = {}
    for name, path in files.items():
        rows, digest = read_source(path, expected_hashes[name], case_meta, name)
        mapped[name] = rows
        sources[name] = {"path": str(path), "sha256": digest, "source_type": "VERIFIED_HISTORICAL_PREDICTION_REPLAY"}
        if name == "System C":
            official_metrics[name] = e14_hist["systems"]["System C"]
        elif name == "E14 G4":
            official_metrics[name] = e14_hist["systems"]["G4"]
        else:
            group = {"E15 G1": "G1", "E15 G3": "G3", "E15 G6A": "G6A"}[name]
            official_metrics[name] = e15_hist["groups"][group]["ensemble"]

    # Use member probabilities and verify the stored aggregates before deriving E16 G2.
    system_c_members = []
    for seed in (503, 1208, 2026):
        field = f"seed{seed}_probability"
        if not all(field in row for row in mapped["System C"].values()):
            raise RuntimeError(f"System C does not contain {field}")
        system_c_members.append(np.asarray([float(mapped["System C"][sample["case_id"]][field]) for sample in cohort], dtype=np.float64))
    pc = np.mean(np.stack(system_c_members), axis=0, dtype=np.float64)
    stored_pc = np.asarray([float(mapped["System C"][sample["case_id"]]["probability"]) for sample in cohort], dtype=np.float64)
    if not np.allclose(pc, stored_pc, rtol=0, atol=2e-15):
        raise RuntimeError("System C stored probability differs from three-member arithmetic mean")

    e15_g1_members = []
    for seed in (503, 1208):
        field = f"seed{seed}_probability"
        if not all(field in row for row in mapped["E15 G1"].values()):
            raise RuntimeError(f"E15 G1 does not contain {field}")
        e15_g1_members.append(np.asarray([float(mapped["E15 G1"][sample["case_id"]][field]) for sample in cohort], dtype=np.float64))
    pr1 = np.mean(np.stack(e15_g1_members), axis=0, dtype=np.float64)
    stored_pr1 = np.asarray([float(mapped["E15 G1"][sample["case_id"]]["probability"]) for sample in cohort], dtype=np.float64)
    if not np.allclose(pr1, stored_pr1, rtol=0, atol=2e-15):
        raise RuntimeError("E15 G1 stored probability differs from E14 G2 seed-member mean")
    pg1 = np.mean(np.stack([pc, pr1]), axis=0, dtype=np.float64)

    data: dict[str, dict[str, float]] = {name: {} for name in ("System C", "E14 G4", "E15 G1", "E15 G3", "E15 G6A")}
    for name in data:
        for sample in cohort:
            row = mapped[name][sample["case_id"]]
            if int(row["label"]) != case_meta[sample["case_id"]]["label"]:
                raise RuntimeError(f"label identity differs for {name}")
            data[name][sample["case_id"]] = float(row["probability"])

    probabilities = {
        "System C": pc,
        "E14 G4": np.asarray([data["E14 G4"][s["case_id"]] for s in cohort], dtype=np.float64),
        "E15 G1": pr1,
        "E15 G3": np.asarray([data["E15 G3"][s["case_id"]] for s in cohort], dtype=np.float64),
        "E15 G6A": np.asarray([data["E15 G6A"][s["case_id"]] for s in cohort], dtype=np.float64),
        "E16 G2": pg1,
    }

    # E18 G5/G8 predictions were produced by this independent E19 inference entry.
    member_rows: dict[str, dict[int, dict[str, dict]]] = {"E18 G5": {}, "E18 G8": {}}
    member_identity: dict[str, dict] = {}
    for group in ("G5", "G8"):
        label = f"E18 {group}"
        probabilities_by_seed = []
        for seed in (503, 1208):
            key = f"{group}_seed{seed}"
            member_path = RUNS / "members" / f"{key}.jsonl"
            state_path = RUNS / "members" / f"{key}.state.json"
            state = read_json(state_path)
            rows = jsonl_rows(member_path, state["prediction_sha256"])
            by_case = {}
            for row in rows:
                case = row["case_id"]
                if case not in case_meta or case in by_case:
                    raise RuntimeError(f"unexpected or duplicate {label} case {case}")
                if int(row["label"]) != case_meta[case]["label"]:
                    raise RuntimeError(f"label mismatch in {label} for {case}")
                p = float(row["probability"])
                z = float(row["logit"])
                if not np.isfinite([p, z]).all() or not 0 <= p <= 1:
                    raise RuntimeError(f"nonfinite or invalid {label} prediction for {case}")
                expected_p = float(1.0 / (1.0 + np.exp(-np.float64(z))))
                if abs(p - expected_p) > 2e-15:
                    raise RuntimeError(f"stored {label} probability differs from sigmoid logit for {case}")
                by_case[case] = row
            if set(by_case) != set(case_meta):
                raise RuntimeError(f"case set mismatch in {label} seed{seed}")
            if state.get("status") != "COMPLETE" or state.get("cases_completed") != 200:
                raise RuntimeError(f"incomplete E18 member state {key}")
            weight = Path(state["weight_path"])
            actual_weight_hash = sha256(weight)
            if actual_weight_hash != state["weight_sha256"]:
                raise RuntimeError(f"weight hash mismatch for {key}")
            member_rows[label][seed] = by_case
            member_identity[key] = {
                "weight_path": str(weight),
                "weight_sha256": actual_weight_hash,
                "prediction_path": str(member_path),
                "prediction_sha256": sha256(member_path),
                "cases": len(by_case),
                "device": state["device"],
            }
            probabilities_by_seed.append(np.asarray([float(by_case[s["case_id"]]["probability"]) for s in cohort], dtype=np.float64))
        probabilities[label] = np.mean(np.stack(probabilities_by_seed), axis=0, dtype=np.float64)

    # Reconcile historical references against their formal published aggregates.
    labels = np.asarray([case_meta[s["case_id"]]["label"] for s in cohort], dtype=np.int64)
    recalculated: dict[str, dict] = {}
    for name in ("System C", "E14 G4", "E15 G1", "E15 G3", "E15 G6A"):
        measured = metric_record(labels, probabilities[name])
        require_close(measured, official_metrics[name], name)
        recalculated[name] = measured
    e16_metric = read_json(E16 / "results/old_test_metrics.json") if (E16 / "results/old_test_metrics.json").exists() else None
    source_record = {
        "cohort": "old_Test200",
        "n": len(cohort),
        "positive": int(labels.sum()),
        "negative": int((labels == 0).sum()),
        "case_ids_sha256": hashlib.sha256("\n".join(s["case_id"] for s in cohort).encode()).hexdigest(),
        "label_sha256": hashlib.sha256(labels.astype(np.uint8).tobytes()).hexdigest(),
        "input_audit": source_identity_record(e13_audit_path, None, "E13 historical cohort and input audit"),
        "input_views": "E13 audit NCCT/V5 .npy cache references and old_Test200 ROI token cache, loaded read-only through the E18/E15 adapter",
        "new_Test80_access": False,
        "replayed_sources": sources,
        "member_predictions": member_identity,
        "source_types": {"System C": "VERIFIED_HISTORICAL_PREDICTION_REPLAY", "E15 G1": "VERIFIED_HISTORICAL_PREDICTION_REPLAY", "E14 G4": "VERIFIED_HISTORICAL_PREDICTION_REPLAY", "E15 G3": "VERIFIED_HISTORICAL_PREDICTION_REPLAY", "E15 G6A": "VERIFIED_HISTORICAL_PREDICTION_REPLAY", "E18 G5/G8": "ACTUAL_FROZEN_MODEL_INFERENCE"},
    }
    write_json("historical_source_audit.json", source_record)
    return cohort, case_meta, {"labels": labels, "probabilities": probabilities, "official_metrics": official_metrics, "recalculated": recalculated, "member_rows": member_rows, "member_identity": member_identity}


def assemble() -> dict:
    cohort, case_meta, data = load_and_prepare()
    labels = data["labels"]
    probabilities = data["probabilities"]
    order = ("System C", "E14 G4", "E15 G1", "E15 G3", "E15 G6A", "E16 G2", "E18 G5", "E18 G8")
    metrics = {name: metric_record(labels, probabilities[name]) for name in order}

    # Fixed candidate E16 G2 is exactly 0.5 * System C plus 0.5 * E15 G1.
    expected_g1 = 0.5 * probabilities["System C"] + 0.5 * probabilities["E15 G1"]
    if not np.array_equal(probabilities["E16 G2"], expected_g1):
        raise RuntimeError("E16 G2 formula differs from frozen 0.5/0.5 probability blend")

    case_rows = []
    for index, sample in enumerate(cohort):
        case = sample["case_id"]
        meta = case_meta[case]
        row = {"case_id": case, **meta}
        for name in order:
            row[f"{name}_probability"] = float(probabilities[name][index])
            row[f"{name}_prediction_0_5"] = int(probabilities[name][index] >= 0.5)
        for group in ("E18 G5", "E18 G8"):
            for seed in (503, 1208):
                row[f"{group}_seed{seed}_probability"] = float(data["member_rows"][group][seed][case]["probability"])
        case_rows.append(row)
    fields = list(case_rows[0])
    write_csv("historical_predictions.csv", case_rows, fields)

    descriptions = {
        "System C": "Frozen V5 plus three E10 DeltaFusion members",
        "E14 G4": "ROI residual plus Teacher distillation, two full members",
        "E15 G1": "E14 G2 full members reused as the minimum ROI residual model",
        "E15 G3": "ROI residual with global BCE supervision",
        "E15 G6A": "Frozen global classifier plus local head, probability fusion",
        "E16 G2": "Equal probability blend of System C and E15 G1",
        "E18 G5": "Aorta-prior patch gated MIL plus global DeltaFusion",
        "E18 G8": "Aorta-prior intra-region patch and inter-region attention MIL",
    }
    comparison_rows = []
    for name in order:
        comparison_rows.append({"model": name, "method": descriptions[name], **metrics[name]})
    write_csv("candidate_comparison.csv", comparison_rows)
    write_json("historical_metrics.json", {
        "status": "COMPLETE",
        "cohort": "old_Test200",
        "purpose": "fixed post-freeze descriptive evaluation",
        "threshold": 0.5,
        "probability_arithmetic": "FP64 arithmetic mean after member sigmoid",
        "models": {name: {"method": descriptions[name], "metrics": metrics[name]} for name in order},
        "source_replay_reconciliation": data["recalculated"],
        "new_Test80_access": False,
        "selection_or_deployment_veto": False,
    })
    confusion_rows = []
    for name in order:
        value = metrics[name]
        confusion_rows.append({"model": name, "tn": value["tn"], "fp": value["fp"], "fn": value["fn"], "tp": value["tp"], "correct_cases": value["tn"] + value["tp"], "high_confidence_errors": value["high_confidence_errors"]})
    write_csv("confusion_matrix.csv", confusion_rows)

    acceptance = {
        "status": "PASS",
        "cohort": "old_Test200",
        "expected_cases": 200,
        "positive": 100,
        "negative": 100,
        "unique_case_ids": 200,
        "new_predictions": {
            "E18 G5": {"members": 2, "member_case_predictions": 400, "final_predictions": 200},
            "E18 G8": {"members": 2, "member_case_predictions": 400, "final_predictions": 200},
        },
        "E16 G2": {"members": 5, "paired_probabilities": 200, "formula": "0.5*SystemC + 0.5*E15G1", "member_weights": {"SystemC_seed503": 1/6, "SystemC_seed1208": 1/6, "SystemC_seed2026": 1/6, "E15G1_seed503": 1/4, "E15G1_seed1208": 1/4}},
        "source_modes": {"E16 G2 inputs": "VERIFIED_HISTORICAL_PREDICTION_REPLAY", "E18 G5/G8": "ACTUAL_FROZEN_MODEL_INFERENCE"},
        "weights": data["member_identity"],
        "all_probabilities_finite_and_in_range": True,
        "fixed_threshold": 0.5,
        "new_Test80_access": False,
    }
    write_json("inference_acceptance.json", acceptance)

    cross_cohort = cross_cohort_table()
    write_csv("cross_cohort_comparison.csv", cross_cohort)
    pairwise = paired_statistics(order, labels, probabilities, case_meta)
    write_json("paired_statistics.json", pairwise)
    subgroups = subgroup_metrics(order, labels, probabilities, cohort, case_meta)
    write_json("subgroup_metrics.json", subgroups)
    return {"cohort": cohort, "case_meta": case_meta, "labels": labels, "probabilities": probabilities, "metrics": metrics, "order": order, "descriptions": descriptions, "pairwise": pairwise, "subgroups": subgroups, "cross_cohort": cross_cohort}


def load_and_prepare():
    cohort, case_meta, data = make_historical_rows(load_cohort())
    return cohort, case_meta, data


def formal_metrics_entry(path: Path, key: str, nested: tuple[str, ...] = ()) -> dict:
    value = read_json(path)
    for part in nested:
        value = value[part]
    return value[key]


def cross_cohort_table() -> list[dict]:
    e14_oof = read_json(E14 / "results/oof_metrics.json")
    e14_val = read_json(E14 / "results/val_metrics.json")
    e15_oof = read_json(E15 / "results/oof_metrics.json")
    e15_val = read_json(E15 / "results/val_metrics.json")
    e16_oof = read_json(E16 / "results/oof_metrics.json")
    e16_val = read_json(E16 / "results/val_metrics.json")
    e18_oof = read_json(E18 / "results/oof_metrics.json")
    e18_val = read_json(E18 / "results/val_metrics.json")

    def e16_metric(name: str, cohort_key: str) -> dict:
        record = e16_oof if cohort_key == "oof" else e16_val
        if name == "System C":
            entry = record["groups"]["G1"]
        else:
            entry = record["groups"]["G2"]
        return entry.get("metrics", entry)

    def e15_metric(group: str, cohort_key: str) -> dict:
        record = e15_oof if cohort_key == "oof" else e15_val
        entry = record["groups"][group]
        return entry.get("ensemble", entry.get("metrics", entry))

    def e18_metric(group: str, cohort_key: str) -> dict:
        record = e18_oof if cohort_key == "oof" else e18_val
        return record["groups"][group]["metrics"]

    rows = []
    models = [
        ("System C", "E16", "System_C", None),
        ("E14 G4", "E14", "G4", None),
        ("E15 G1", "E15", "G1", None),
        ("E16 G2", "E16", "G2", None),
        ("E18 G5", "E18", "G5", None),
        ("E18 G8", "E18", "G8", None),
    ]
    for label, origin, group, _ in models:
        if origin == "E16":
            oof = e16_metric(label, "oof")
            val = e16_metric(label, "val")
        elif origin == "E14":
            oof = e14_oof["groups"][group]["ensemble"]
            val = e14_val["metrics"][group]["ensemble"]
        elif origin == "E15":
            oof = e15_metric(group, "oof")
            val = e15_metric(group, "val")
        elif origin == "E18":
            oof = e18_metric(group, "oof")
            val = e18_metric(group, "val")
        else:
            raise ValueError(origin)
        fields = ["auroc", "acc", "sen", "spe"]
        rows.append({
            "model": label,
            "oof_scope": "classifier-level fixed-generator OOF" if oof.get("n") in (158, 80, 78) else oof.get("scope", "formal OOF"),
            **{f"oof_{field}": oof.get(field) for field in fields},
            "val_scope": "Val40, frozen candidate evaluation" if val.get("n") == 40 else val.get("cohort", "formal Val40"),
            **{f"val_{field}": val.get(field) for field in fields},
            "old_Test200_auroc": None,
            "old_Test200_acc": None,
            "old_Test200_sen": None,
            "old_Test200_spe": None,
        })
    # Test200 metrics are joined from the already-computed E19 rows when writing.
    result_path = RESULTS / "historical_metrics.json"
    if result_path.exists():
        metrics = read_json(result_path)["models"]
        for row in rows:
            for name, field in (("auroc", "auroc"), ("acc", "acc"), ("sen", "sen"), ("spe", "spe")):
                row[f"old_Test200_{name}"] = metrics[row["model"]]["metrics"][field]
    return rows


def paired_bootstrap_delta(labels: np.ndarray, a: np.ndarray, b: np.ndarray, indices: np.ndarray) -> dict:
    left = metric_record(labels[indices], a[indices])
    right = metric_record(labels[indices], b[indices])
    return {field: float(left[field] - right[field]) for field in METRIC_FIELDS}


def paired_summary(name_a: str, name_b: str, labels: np.ndarray, a: np.ndarray, b: np.ndarray, meta: dict[str, dict]) -> dict:
    observed_a = metric_record(labels, a)
    observed_b = metric_record(labels, b)
    observed = {field: float(observed_a[field] - observed_b[field]) for field in METRIC_FIELDS}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = {field: [] for field in METRIC_FIELDS}
    n = len(labels)
    for _ in range(BOOTSTRAP_DRAWS):
        indices = rng.integers(0, n, size=n)
        result = paired_bootstrap_delta(labels, a, b, indices)
        for field in METRIC_FIELDS:
            samples[field].append(result[field])
    intervals = {field: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] for field, values in samples.items()}

    pred_a = a >= 0.5
    pred_b = b >= 0.5
    correct_a = pred_a == labels
    correct_b = pred_b == labels
    left_only = correct_a & ~correct_b
    right_only = correct_b & ~correct_a
    both_wrong = ~correct_a & ~correct_b
    pos = labels == 1
    neg = labels == 0
    fn_a = ~pred_a & pos
    fn_b = ~pred_b & pos
    fp_a = pred_a & neg
    fp_b = pred_b & neg
    discordant = int(left_only.sum() + right_only.sum())
    exact = float(binomtest(int(left_only.sum()), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    result = {
        "comparison": f"{name_a} minus {name_b}",
        "delta": observed,
        "paired_patient_bootstrap_95_ci": intervals,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "mcnemar_exact_two_sided_p": exact,
        "mcnemar_discordant_correct_a": int(left_only.sum()),
        "mcnemar_discordant_correct_b": int(right_only.sum()),
        "unique_correct_a_only": int(left_only.sum()),
        "unique_correct_b_only": int(right_only.sum()),
        "common_errors": int(both_wrong.sum()),
        "corrected_fn_vs_b": int((fn_b & ~fn_a).sum()),
        "introduced_fn_vs_b": int((fn_a & ~fn_b).sum()),
        "corrected_fp_vs_b": int((fp_b & ~fp_a).sum()),
        "introduced_fp_vs_b": int((fp_a & ~fp_b).sum()),
    }
    if name_b == "System C":
        result["hospital_cluster_bootstrap_95_ci"] = cluster_bootstrap(labels, a, b, meta)
    return result


def cluster_bootstrap(labels: np.ndarray, a: np.ndarray, b: np.ndarray, meta: dict[str, dict]) -> dict:
    hospitals = sorted({meta[case]["hospital"] for case in meta})
    groups = {hospital: np.asarray([i for i, case in enumerate(meta) if meta[case]["hospital"] == hospital], dtype=np.int64) for hospital in hospitals}
    if len(hospitals) < 2:
        return {"status": "NOT_APPLICABLE", "reason": "fewer than two hospital clusters"}
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
    samples = {field: [] for field in METRIC_FIELDS}
    valid = 0
    for _ in range(BOOTSTRAP_DRAWS):
        selected = rng.choice(hospitals, size=len(hospitals), replace=True)
        indices = np.concatenate([groups[hospital] for hospital in selected])
        if len(np.unique(labels[indices])) < 2:
            continue
        try:
            delta = paired_bootstrap_delta(labels, a, b, indices)
        except ValueError:
            continue
        valid += 1
        for field in METRIC_FIELDS:
            samples[field].append(delta[field])
    return {
        "status": "COMPLETE" if valid >= 1000 else "LOW_VALID_DRAWS",
        "clusters": len(hospitals),
        "draws_requested": BOOTSTRAP_DRAWS,
        "valid_draws": valid,
        "seed": BOOTSTRAP_SEED + 1,
        "ci_95": {field: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] for field, values in samples.items() if values},
    }


def paired_statistics(order: tuple[str, ...] | list[str], labels: np.ndarray, probabilities: dict[str, np.ndarray], case_meta: dict[str, dict]) -> dict:
    pairs = [
        ("E16 G2", "System C"),
        ("E18 G5", "System C"),
        ("E18 G8", "System C"),
        ("E16 G2", "E18 G5"),
        ("E16 G2", "E18 G8"),
        ("E18 G5", "E18 G8"),
        ("E18 G5", "E15 G1"),
        ("E18 G8", "E15 G1"),
    ]
    return {
        "status": "COMPLETE",
        "purpose": "descriptive paired comparisons on the repeated-use old_Test200 cohort",
        "mcnemar": "exact two-sided test on fixed-threshold paired correctness",
        "patient_bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "hospital_cluster_bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED + 1, "scope": "candidate versus System C comparisons"},
        "comparisons": [paired_summary(a, b, labels, probabilities[a], probabilities[b], case_meta) for a, b in pairs],
        "new_Test80_access": False,
        "confirmatory_model_selection": False,
    }


def subgroup_metrics(order: tuple[str, ...] | list[str], labels: np.ndarray, probabilities: dict[str, np.ndarray], cohort: list[dict], case_meta: dict[str, dict]) -> dict:
    selected = ("System C", "E14 G4", "E15 G1", "E16 G2", "E18 G5", "E18 G8")
    groups = {
        "hospital": {value: np.asarray([i for i, sample in enumerate(cohort) if case_meta[sample["case_id"]]["hospital"] == value], dtype=np.int64) for value in sorted({x["hospital"] for x in case_meta.values()})},
        "equipment": {value: np.asarray([i for i, sample in enumerate(cohort) if case_meta[sample["case_id"]]["equipment"] == value], dtype=np.int64) for value in sorted({x["equipment"] for x in case_meta.values()})},
        "spacing_z_mm": {
            "<=1.5": np.asarray([i for i, sample in enumerate(cohort) if case_meta[sample["case_id"]]["spacing_z_mm"] <= 1.5], dtype=np.int64),
            "1.5-3.0": np.asarray([i for i, sample in enumerate(cohort) if 1.5 < case_meta[sample["case_id"]]["spacing_z_mm"] <= 3.0], dtype=np.int64),
            ">3.0": np.asarray([i for i, sample in enumerate(cohort) if case_meta[sample["case_id"]]["spacing_z_mm"] > 3.0], dtype=np.int64),
        },
    }
    output = {"status": "COMPLETE", "models": {}, "notes": ["old_Test200 has been used for prior descriptive evaluations", "hospital, equipment and case composition are confounded", "subgroups with n<20 are small and unstable", "single-class AUROC is NOT_APPLICABLE"], "new_Test80_access": False}
    for model in selected:
        output["models"][model] = {}
        for dimension, subgroups in groups.items():
            output["models"][model][dimension] = {}
            for name, indices in subgroups.items():
                if len(indices) == 0:
                    continue
                measured = metric_record(labels[indices], probabilities[model][indices])
                measured["auroc_status"] = "NOT_APPLICABLE" if measured["auroc"] is None else "AVAILABLE"
                measured["small_sample_warning"] = len(indices) < 20
                output["models"][model][dimension][name] = measured
    return output


def write_report(result: dict) -> None:
    order = result["order"]
    metrics = result["metrics"]
    lines = [
        "# 实验19：冻结候选历史 Test200 复核",
        "",
        "状态：`COMPLETE_WITH_LIMITATIONS`。本轮按照当前用户指令对已冻结候选开展 old_Test200 描述性复核。E16 原有 `HISTORICAL_SAFETY_GATE_NOT_AUTHORIZED` 记录保持原样，E19 授权范围不包括候选选择或部署否决。old_Test200 已经用于多次冻结后描述性评价，结果不是首次盲测。new_Test80 未访问。",
        "",
        "E16 G2 由三成员 System C 概率与 E15 G1 概率按 0.5/0.5 融合。E15 G1 全量成员根据 E15 审计解析为 E14 G2 seed503/seed1208。最终五个成员权重分别为 1/6、1/6、1/6、1/4、1/4。E18 G5 是主动脉先验 Patch Gated MIL，E18 G8 是 Patch 内注意力和区域间注意力的两级 MIL。E18 的四个全量成员各自对 200 例进行真实 BF16 推理，系统概率为 sigmoid 后成员概率的 FP64 算术平均。所有组固定阈值 0.5。",
        "",
        "## Test200 全部历史正式模型",
        "",
        "| 模型 | 方法 | AUROC | ACC | BA | SEN | SPE | F1 | Brier | LogLoss | ECE | TN/FP/FN/TP | 高置信错误 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in order:
        value = metrics[name]
        description = result["descriptions"][name]
        lines.append(f"| {name} | {description} | {value['auroc']:.4f} | {value['acc']:.3f} | {value['ba']:.3f} | {value['sen']:.3f} | {value['spe']:.3f} | {value['f1']:.3f} | {value['brier']:.4f} | {value['logloss']:.4f} | {value['ece']:.4f} | {value['tn']}/{value['fp']}/{value['fn']}/{value['tp']} | {value['high_confidence_errors']} |")
    lines.extend([
        "",
        "## OOF、Val40 与 Test200",
        "",
        "OOF 列使用已冻结的分类器级、固定 V5 生成器 OOF 结果。Val40 沿用既有正式评价。Test200 是本轮历史描述性结果。",
        "",
        "| 模型 | OOF AUROC | OOF ACC | OOF SEN | OOF SPE | Val40 AUROC | Val40 ACC | Val40 SEN | Val40 SPE | Test200 AUROC | Test200 ACC | Test200 SEN | Test200 SPE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in result["cross_cohort"]:
        vals = [row.get(k) for k in ("oof_auroc", "oof_acc", "oof_sen", "oof_spe", "val_auroc", "val_acc", "val_sen", "val_spe", "old_Test200_auroc", "old_Test200_acc", "old_Test200_sen", "old_Test200_spe")]
        pretty = ["—" if v is None else f"{float(v):.3f}" for v in vals]
        lines.append("| " + row["model"] + " | " + " | ".join(pretty) + " |")
    lines.extend([
        "",
        "## 关键候选与 System C 的配对结果",
        "",
        "| 对比 | ΔAUROC (95% CI) | ΔACC | ΔBA | ΔSEN | ΔSPE | ΔF1 | ΔBrier | ΔLogLoss | McNemar p | Corrected FN | Introduced FN | Corrected FP | Introduced FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pair in result["pairwise"]["comparisons"]:
        ci = pair["paired_patient_bootstrap_95_ci"]["auroc"]
        d = pair["delta"]
        lines.append(f"| {pair['comparison']} | {d['auroc']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {d['acc']:+.3f} | {d['ba']:+.3f} | {d['sen']:+.3f} | {d['spe']:+.3f} | {d['f1']:+.3f} | {d['brier']:+.4f} | {d['logloss']:+.4f} | {pair['mcnemar_exact_two_sided_p']:.4f} | {pair['corrected_fn_vs_b']} | {pair['introduced_fn_vs_b']} | {pair['corrected_fp_vs_b']} | {pair['introduced_fp_vs_b']} |")
    lines.extend([
        "",
        "## 跨中心与分层观察",
        "",
        "医院、设备和病例构成存在混杂。小样本组结果仅作描述，单类别组 AUROC 标记为 NOT_APPLICABLE。完整医院、设备和层距指标在 `results/subgroup_metrics.json`。",
        "",
        "## 指标最高的模型",
        "",
    ])
    for metric, title, maximize in (("auroc", "最高历史 AUROC", True), ("acc", "最高历史 ACC", True), ("sen", "最高历史 SEN", True), ("spe", "最高历史 SPE", True), ("ba", "最高历史 BA", True), ("brier", "最佳概率质量（Brier）", False), ("logloss", "最佳概率质量（LogLoss）", False), ("ece", "最佳概率质量（ECE）", False)):
        chosen = sorted(order, key=lambda name: metrics[name][metric], reverse=maximize)[0]
        lines.append(f"- {title}：{chosen}（{metrics[chosen][metric]:.4f}）。")
    lines.extend([
        "",
        "## 运行与边界",
        "",
        "E18 G5/G8 四个全量模型成员共完成 800 次病例—模型成员推理，使用已审计 NCCT、V5 sCTA 分类缓存和旧队列 ROI Token 缓存，没有重新生成 V5。E16 G2 复用了已审计的 System C 和 E15 G1 逐例历史概率。双卡各运行两个模型，全部 200/200 完成，未发生 OOM，推理后 GPU 显存恢复为空闲。",
        "",
        "这些结果是固定旧队列上的描述性对比。不得据此反向调整阈值、权重、融合比例或架构，也不改变 E17 冻结部署系统。E18 G5/G8 不因本轮结果自动通过先前研究晋级门槛。",
        "",
        "详细逐例概率仅保存在本地授权服务器 E19 `results/historical_predictions.csv`。本轮新增 E18 成员预测以 JSONL 保存，文件哈希、配置和权重身份记录在 `inference_acceptance.json` 与 `historical_source_audit.json`。",
        "",
    ])
    (E19 / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    result = assemble()
    write_report(result)
    print(json.dumps({"status": "COMPLETE", "models": {name: result["metrics"][name] for name in result["order"]}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
