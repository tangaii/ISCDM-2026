#!/usr/bin/env bash
set -euo pipefail

EXP="$(cd "$(dirname "$0")/.." && pwd)"
cd "$EXP"

SUMMARY="runs/G4_aorta_refinement/ncct_prior_masks/train_summary.json"
PROGRESS="runs/G4_aorta_refinement/ncct_prior_masks/train_progress.json"
while [[ ! -f "$SUMMARY" ]]; do
  if [[ -f "$PROGRESS" ]]; then
    status="$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$PROGRESS")"
    if [[ "$status" == "PARTIAL" || "$status" == "FAILED" ]]; then
      echo "NCCT prior segmentation finished with status $status" >&2
      exit 2
    fi
  fi
  sleep 20
done

status="$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$SUMMARY")"
if [[ "$status" != "COMPLETE" ]]; then
  echo "NCCT prior segmentation is not complete: $status" >&2
  exit 2
fi

PYTHONPATH=code envs/madunet/bin/python code/prepare_g4_aorta_prior_cache.py \
  --split train \
  --progress-path runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/progress.json
PYTHONPATH=code envs/madunet/bin/python code/train_g4_refinement.py \
  --device cuda:0 \
  --epochs 5 \
  --checkpoint-steps 50 \
  --learning-rate 0.00005 \
  --aorta-prior-cache-root runs/G4_aorta_refinement/aorta_prior_cache \
  --initial-checkpoint runs/G4_aorta_refinement/refiner_ctagan/best.pt \
  --output-dir runs/G4_aorta_refinement/refiner_ctagan_aorta_prior

G4B_CHECKPOINT="runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt"
G4B_FEATURE_ROOT="runs/G5_diagnosis/features_g4b"
G4B_QUEUE_PROGRESS="runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/progress.json"

gate="$(python - <<'PY'
import json
from pathlib import Path
training = Path("runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/training.json")
decision = Path("runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/decision.json")
payload = json.loads(training.read_text()) if training.is_file() else {}
candidate = payload.get("best_roi_mae_hu")
baseline = 134.99615927124904
improves = (payload.get("status") == "COMPLETE" and isinstance(candidate, (int, float))
            and float(candidate) < baseline)
decision.write_text(json.dumps({
    "status": "GO" if improves else "NO_GO",
    "selection": "fixed Val40 ROI MAE versus G4-A baseline",
    "g4a_val40_roi_mae_hu": baseline,
    "g4b_val40_roi_mae_hu": candidate,
    "matched_classifier_and_test200": bool(improves),
}, indent=2) + "\n")
print("GO" if improves else "NO_GO")
PY
 )"
if [[ "$gate" != "GO" ]]; then
  echo "G4-B does not improve fixed Val40 ROI MAE; retaining G4-A and ending queue." >&2
  exit 0
fi

for split in train val; do
  PYTHONPATH=code:vendor/flexict envs/madunet/bin/python code/extract_g4_flexict_features.py \
    --split "$split" \
    --device cuda:0 \
    --feature-root "$G4B_FEATURE_ROOT" \
    --refiner-checkpoint "$G4B_CHECKPOINT" \
    --progress-path "$G4B_QUEUE_PROGRESS"
done

PYTHONPATH=code:vendor/flexict envs/madunet/bin/python code/train_window_mil.py \
  --mode fusion \
  --pooling mil \
  --robust \
  --device cuda:0 \
  --epochs 80 \
  --patience 12 \
  --feature-root "$G4B_FEATURE_ROOT" \
  --output-root runs/G5_diagnosis/classifiers_g4b \
  --progress-path "$G4B_QUEUE_PROGRESS"

G4B_TEST_ROOT="runs/G6_final/g4b_test200_inference"
G4B_TEST_EVAL="runs/G6_final/g4b_test200_roi_eval"
echo "G4-B matched classifier is ready. Test200 inference/evaluation is scheduled separately after Val40 screening." >&2
