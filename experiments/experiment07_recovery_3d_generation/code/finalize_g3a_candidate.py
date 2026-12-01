"""Freeze G3-A after its complete val40 end-to-end inference passes validation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from experiment import FINAL, RUNS, dev_cases, sha256, write_json


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    candidate_path = FINAL / "frozen_config_g3a_candidate.json"
    candidate = read_json(candidate_path)
    predictions = FINAL / "submission/e07_g3a_val40/predictions.csv"
    metrics_path = RUNS / "G3_aorta_3d_refinement/G3A_DeltaFusion/inference_val40_metrics.json"
    metrics = read_json(metrics_path)
    if metrics.get("status") != "COMPLETE" or metrics.get("n") != 40 or metrics.get("test_used") is not False:
        raise RuntimeError("G3-A must have a complete fixed-val40 inference evaluation")
    if sha256(predictions) != metrics.get("prediction_csv_sha256"):
        raise RuntimeError("G3-A val40 prediction CSV changed after metric evaluation")

    cases = dev_cases()
    expected_ids = {case_id for case_id, row in cases.items() if row["split"] == "val"}
    with predictions.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 40 or {row["case_id"] for row in rows} != expected_ids:
        raise RuntimeError("G3-A end-to-end predictions do not contain exactly the fixed val40 IDs")
    expected_hashes = {
        "generator_sha256": candidate["generator"]["sha256"],
        "classifier_sha256": candidate["classifier"]["sha256"],
        "refiner_sha256": candidate["generator"]["refiner_sha256"],
    }
    for row in rows:
        for key, value in expected_hashes.items():
            if row.get(key) != value:
                raise RuntimeError(f"prediction row model provenance mismatch for {key}")

    frozen = candidate.copy()
    frozen["status"] = "FROZEN"
    frozen["model_id"] = "E07_G3A_MADUNET_REFINEMENT_DELTAFUSION_TRAIN158_VAL40_20261202"
    frozen["external_evaluation_status"] = "MODEL_FROZEN"
    frozen["classifier"]["metrics_val40"] = metrics
    frozen["selection"] = {
        "basis": "G3-A achieved lower val40 generation MAE and higher PSNR/SSIM than G1, with a complete matched end-to-end train158/val40 classifier evaluation",
        "comparison": {
            "G1_generation": {"mae_hu": 66.19139274991892, "psnr_db": 27.825551973216612,
                              "ssim_local_3d": 0.8237575450317832},
            "G3A_generation": candidate["generator"]["metrics_val40"],
            "G1_classification_accuracy_val40": 0.975,
            "G3A_classification_accuracy_val40": metrics["accuracy"],
        },
        "test_used_for_selection": False,
        "classifier_validation_is_internal_not_five_fold_OOF": True,
    }
    frozen_path = FINAL / "frozen_config_g3a.json"
    write_json(frozen_path, frozen)
    frozen_path.with_suffix(".json.sha256").write_text(
        f"{sha256(frozen_path)}  {frozen_path.name}\n", encoding="ascii")

    manifest_path = FINAL / "model_manifest_g3a_candidate.json"
    manifest = read_json(manifest_path)
    manifest.update({
        "status": "FROZEN",
        "config": frozen_path.name,
        "config_sha256": sha256(frozen_path),
        "val40_prediction_csv_sha256": sha256(predictions),
        "val40_metrics_sha256": sha256(metrics_path),
        "end_to_end_validation": "40/40 unique val/plain inputs produced one geometry-verified sCTA and one valid probability each",
    })
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "FROZEN", "config": str(frozen_path),
                      "config_sha256": sha256(frozen_path),
                      "prediction_csv_sha256": sha256(predictions),
                      "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
