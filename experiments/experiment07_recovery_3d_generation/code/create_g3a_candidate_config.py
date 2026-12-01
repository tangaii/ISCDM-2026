"""Create a frozen-weight G3-A inference candidate from verified run manifests."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from experiment import FINAL, RUNS, sha256, write_json


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    base = read_json(FINAL / "frozen_config.json")
    refiner_dir = RUNS / "G3_aorta_3d_refinement/G3-A"
    classifier_dir = RUNS / "G3_aorta_3d_refinement/G3A_DeltaFusion"
    refiner_training = read_json(refiner_dir / "training.json")
    refiner_best = read_json(refiner_dir / "best_checkpoint.json")
    refiner_metrics = read_json(refiner_dir / "val40_metrics.json")
    classifier_training = read_json(classifier_dir / "training.json")
    classifier_metrics = read_json(classifier_dir / "best_metrics.json")
    cache_metadata = read_json(FINAL.parent / ".cache/E07_G3A_refinement/classifier/metadata.json")

    if any(item.get("status") != "COMPLETE" for item in
           (refiner_training, refiner_metrics, classifier_training, cache_metadata)):
        raise RuntimeError("G3-A model, matched cache, or val40 evaluation is incomplete")
    if (refiner_training.get("train_n"), refiner_training.get("val_n")) != (158, 40):
        raise RuntimeError("G3-A refiner was not trained under the fixed train158/val40 split")
    if (classifier_training.get("train_n"), classifier_training.get("val_n")) != (158, 40):
        raise RuntimeError("G3-A classifier was not trained under the fixed train158/val40 split")
    if cache_metadata.get("test_used") is not False or cache_metadata.get("train_n") != 158:
        raise RuntimeError("G3-A cache provenance is not limited to the development cohort")
    if cache_metadata.get("refiner_sha256") != refiner_training.get("best_checkpoint_sha256"):
        raise RuntimeError("G3-A classifier cache does not match the selected refiner")
    if classifier_training.get("generator_cache_metadata_sha256") != sha256(
            FINAL.parent / ".cache/E07_G3A_refinement/classifier/metadata.json"):
        raise RuntimeError("G3-A classifier training cache metadata SHA does not match the selected cache")

    candidate = deepcopy(base)
    candidate["status"] = "FROZEN_CANDIDATE"
    candidate["model_id"] = "E07_G3A_MADUNET_REFINEMENT_DELTAFUSION_TRAIN158_VAL40_20261202"
    candidate["freeze_time_utc"] = datetime.now(timezone.utc).isoformat()
    candidate["external_evaluation_status"] = "MODEL_FROZEN"
    candidate["generator"]["mode"] = "3D-mADUNet direct with G3-A 3D residual refinement"
    candidate["generator"]["refiner_checkpoint"] = "../runs/G3_aorta_3d_refinement/G3-A/refiner_best.pt"
    candidate["generator"]["refiner_sha256"] = sha256(refiner_dir / "refiner_best.pt")
    candidate["generator"]["refinement_training"] = {
        "training": "../runs/G3_aorta_3d_refinement/G3-A/training.json",
        "selected_epoch": refiner_best["epoch"],
        "training_checkpoint_sha256": refiner_training["best_checkpoint_sha256"],
        "matched_cache_metadata_sha256": sha256(FINAL.parent / ".cache/E07_G3A_refinement/classifier/metadata.json"),
        "source_cache_generator_sha256": cache_metadata["generator_sha256"],
        "mask": "none",
        "test_used": False,
    }
    candidate["generator"]["metrics_val40"] = {
        **refiner_metrics["aggregate"], "n": refiner_metrics["n"],
        "split": refiner_metrics["split"], "test_used": False,
    }
    candidate["classifier"]["checkpoint"] = "weights/g3a_deltafusion_classifier.pt"
    candidate["classifier"]["sha256"] = sha256(FINAL / "weights/g3a_deltafusion_classifier.pt")
    candidate["classifier"]["training_checkpoint_sha256"] = sha256(classifier_dir / "classifier_best.pt")
    candidate["classifier"]["source"] = "FlexiCT-3D DeltaFusion trained on the exact frozen G3-A refined sCTA cache"
    candidate["classifier"]["training"] = "../runs/G3_aorta_3d_refinement/G3A_DeltaFusion/training.json"
    candidate["classifier"]["best_epoch"] = classifier_training["best_epoch"]
    candidate["classifier"]["training_metrics_val40"] = classifier_metrics["val_metrics"]
    candidate["training"]["refinement_epochs"] = refiner_training["completed_epochs"]
    candidate["training"]["refinement_selected_epoch"] = refiner_best["epoch"]
    candidate["training"]["classifier_epochs"] = classifier_training["completed_epochs"]
    candidate["training"]["classifier_selection_epoch"] = classifier_training["best_epoch"]
    candidate["selection"] = {
        "basis": "G3-A generator and matched classifier selected only on fixed train158/val40 development evidence",
        "test_used_for_selection": False,
        "classifier_validation_is_internal_not_five_fold_OOF": True,
    }
    candidate_path = FINAL / "frozen_config_g3a_candidate.json"
    write_json(candidate_path, candidate)
    candidate_path.with_suffix(".json.sha256").write_text(
        f"{sha256(candidate_path)}  {candidate_path.name}\n", encoding="ascii")
    write_json(FINAL / "model_manifest_g3a_candidate.json", {
        "status": "VALIDATING",
        "model_id": candidate["model_id"],
        "config": candidate_path.name,
        "config_sha256": sha256(candidate_path),
        "generator_sha256": candidate["generator"]["sha256"],
        "generator_training_checkpoint_sha256": candidate["generator"]["training_checkpoint_sha256"],
        "refiner_sha256": candidate["generator"]["refiner_sha256"],
        "refiner_training_checkpoint_sha256": refiner_best["sha256"],
        "classifier_sha256": candidate["classifier"]["sha256"],
        "classifier_training_checkpoint_sha256": candidate["classifier"]["training_checkpoint_sha256"],
        "checkpoint_sources": "E07 retraining on the fixed train158/val40 development cohort",
        "test_used_for_selection": False,
        "official_schema": "OFFICIAL_SCHEMA_UNVERIFIED",
    })
    print(json.dumps({"status": candidate["status"], "config": str(candidate_path),
                      "generator_sha256": candidate["generator"]["sha256"],
                      "refiner_sha256": candidate["generator"]["refiner_sha256"],
                      "classifier_sha256": candidate["classifier"]["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
