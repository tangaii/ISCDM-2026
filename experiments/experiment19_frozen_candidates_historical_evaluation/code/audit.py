#!/usr/bin/env python3
"""Create compact dependency, authorization, and model identity audits."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


ROOT = Path("/model/ISCDM-2026").resolve()
E19 = ROOT / "experiments/experiment19_frozen_candidates_historical_evaluation"
EXP = ROOT / "experiments"


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def asset(path: str, role: str, aliases: list[str] | None = None) -> dict:
    p = Path(path)
    record = {"path": str(p), "role": role, "exists": p.is_file(), "sha256": sha256(p)}
    if p.is_file():
        st = p.stat()
        record.update({"size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns})
    if aliases:
        record["aliases"] = aliases
    return record


def write(name: str, data: dict) -> None:
    out = E19 / "results" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    e10 = EXP / "experiment10_v5_cross_generator_joint_optimization"
    e07 = EXP / "experiment07_safe_recovery_innovation"
    assets = [
        asset(str(e10 / "runs/G2_V5_DeltaFusion/seed503/best.pt"), "System C seed503"),
        asset(str(e10 / "runs/G2_V5_DeltaFusion/seed1208/best.pt"), "System C seed1208"),
        asset(str(e10 / "runs/G2_V5_DeltaFusion/seed2026/best.pt"), "System C seed2026"),
        asset(str(EXP / "experiment13_aorta_aware_patch_evidence/runs/G4/seed503/best.pt"), "E13 G4 seed503"),
        asset(str(EXP / "experiment13_aorta_aware_patch_evidence/runs/G4/seed1208/best.pt"), "E13 G4 seed1208"),
        asset(str(EXP / "experiment14_residual_aorta_deltafusion/runs/G1/seed503/best.pt"), "E14 G1 seed503 dependency"),
        asset(str(EXP / "experiment14_residual_aorta_deltafusion/runs/G1/seed1208/best.pt"), "E14 G1 seed1208 dependency"),
        asset(str(EXP / "experiment14_residual_aorta_deltafusion/runs/G2/seed503/best.pt"), "E14 G2 and E15 G1 seed503 full member", ["E15 G1 seed503"]),
        asset(str(EXP / "experiment14_residual_aorta_deltafusion/runs/G2/seed1208/best.pt"), "E14 G2 and E15 G1 seed1208 full member", ["E15 G1 seed1208"]),
        asset(str(EXP / "experiment14_residual_aorta_deltafusion/runs/G4/seed503/best.pt"), "E14 G4 seed503"),
        asset(str(EXP / "experiment14_residual_aorta_deltafusion/runs/G4/seed1208/best.pt"), "E14 G4 seed1208"),
        asset(str(EXP / "experiment15_global_preserved_aortic_learning/runs/G3/seed503/best.pt"), "E15 G3 seed503 reference"),
        asset(str(EXP / "experiment15_global_preserved_aortic_learning/runs/G3/seed1208/best.pt"), "E15 G3 seed1208 reference"),
        asset(str(EXP / "experiment15_global_preserved_aortic_learning/runs/G6A/seed503/best.pt"), "E15 G6A seed503 reference"),
        asset(str(EXP / "experiment15_global_preserved_aortic_learning/runs/G6A/seed1208/best.pt"), "E15 G6A seed1208 reference"),
        asset(str(EXP / "experiment18_aorta_regional_mil_evidence/runs/full/G2/seed503/best.pt"), "E18 G2 seed503"),
        asset(str(EXP / "experiment18_aorta_regional_mil_evidence/runs/full/G2/seed1208/best.pt"), "E18 G2 seed1208"),
        asset(str(EXP / "experiment18_aorta_regional_mil_evidence/runs/full/G5/seed503/best.pt"), "E18 G5 seed503 E19"),
        asset(str(EXP / "experiment18_aorta_regional_mil_evidence/runs/full/G5/seed1208/best.pt"), "E18 G5 seed1208 E19"),
        asset(str(EXP / "experiment18_aorta_regional_mil_evidence/runs/full/G8/seed503/best.pt"), "E18 G8 seed503 E19"),
        asset(str(EXP / "experiment18_aorta_regional_mil_evidence/runs/full/G8/seed1208/best.pt"), "E18 G8 seed1208 E19"),
        asset(str(e07 / "recovery/official_weights/flexict/FlexiCT-3D.safetensors"), "official FlexiCT-3D"),
        asset(str(e10 / "vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt"), "V5 refiner"),
        asset(str(EXP / "experiment13_aorta_aware_patch_evidence/cache/region_token_masks.npz"), "E13 ROI token cache"),
        asset(str(EXP / "experiment13_aorta_aware_patch_evidence/cache/old_test_region_token_masks.npz"), "old_Test200 ROI token cache"),
    ]
    config_paths = [
        "experiment13_aorta_aware_patch_evidence/configs/final_system.json",
        "experiment13_aorta_aware_patch_evidence/configs/historical_evaluation_freeze.json",
        "experiment14_residual_aorta_deltafusion/configs/final_system.json",
        "experiment14_residual_aorta_deltafusion/configs/candidate_freeze.json",
        "experiment14_residual_aorta_deltafusion/configs/historical_evaluation_freeze.json",
        "experiment15_global_preserved_aortic_learning/configs/final_system.json",
        "experiment15_global_preserved_aortic_learning/configs/historical_evaluation_freeze.json",
        "experiment16_global_anchored_complementary_ensemble/configs/final_system.json",
        "experiment16_global_anchored_complementary_ensemble/configs/candidate_freeze.json",
        "experiment16_global_anchored_complementary_ensemble/results/historical_safety_gate.json",
        "experiment17_frozen_inference_reliability/configs/final_system.json",
        "experiment18_aorta_regional_mil_evidence/configs/final_system.json",
        "experiment18_aorta_regional_mil_evidence/configs/protocol.json",
        "experiment18_aorta_regional_mil_evidence/configs/dependencies.json",
    ]
    model_audit = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "E13-E18 plus explicitly referenced upstream formal assets",
        "assets": assets,
        "configs": [asset(str(EXP / p), "freeze/config/dependency") for p in config_paths],
        "protected_group_policy": {
            "E13": ["G4"],
            "E14": ["G1", "G2", "G4"],
            "E15": ["G1 resolved to E14 G2 full members", "G3", "G6A"],
            "E16": ["System C and E15 G1 are upstream, no E16 checkpoint is a formal member"],
            "E17": ["frozen production system and acceptance artifacts"],
            "E18": ["G2", "G5", "G8"],
        },
        "new_Test80_access": False,
    }
    write("model_audit.json", model_audit)
    e13 = json.loads((EXP / "experiment13_aorta_aware_patch_evidence/configs/historical_evaluation_freeze.json").read_text())
    e14 = json.loads((EXP / "experiment14_residual_aorta_deltafusion/configs/historical_evaluation_freeze.json").read_text())
    e15 = json.loads((EXP / "experiment15_global_preserved_aortic_learning/configs/historical_evaluation_freeze.json").read_text())
    e16 = json.loads((EXP / "experiment16_global_anchored_complementary_ensemble/results/historical_safety_gate.json").read_text())
    e18 = json.loads((EXP / "experiment18_aorta_regional_mil_evidence/configs/protocol.json").read_text())
    authorization = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "request_scope": "E19 descriptive old_Test200 evaluation of frozen E16 G2, E18 G5 and E18 G8 only",
        "user_instruction_authorization": True,
        "historical_queue": "old_Test200",
        "historical_queue_expected_cases": 200,
        "historical_queue_expected_labels": {"positive": 100, "negative": 100},
        "current_competition_queue": "new_Test80",
        "new_Test80_access": False,
        "source_records": {
            "E13_historical_audit": e13.get("status"),
            "E14_historical_freeze": {"status": e14.get("status"), "purpose": e14.get("purpose")},
            "E15_historical_freeze": {"status": e15.get("status"), "purpose": e15.get("purpose")},
            "E16_historical_safety_gate": e16,
            "E18_protocol_authorization": e18.get("authorization"),
        },
        "interpretation": {
            "allowed": "descriptive evaluation after configuration freeze, using existing authorized old_Test200 assets and fixed candidate formulas",
            "not_allowed": ["selection or deployment veto", "threshold/fusion/architecture changes", "training", "new_Test80 access"],
        },
        "decision": "AUTHORIZED_DESCRIPTIVE_EVALUATION_BY_CURRENT_REQUEST" ,
    }
    write("authorization_audit.json", authorization)
    print(json.dumps({"model_audit": len(assets), "authorization": authorization["decision"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
