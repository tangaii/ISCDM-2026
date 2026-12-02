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
