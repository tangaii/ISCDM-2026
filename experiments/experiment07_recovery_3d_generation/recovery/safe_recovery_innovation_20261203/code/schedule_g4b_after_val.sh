#!/usr/bin/env bash
set -euo pipefail

EXP="$(cd "$(dirname "$0")/.." && pwd)"
cd "$EXP"
TASKS="runs/G0_recovery/active_tasks.json"
LOG="runs/G4_aorta_refinement/g4b_training_queue_v2/scheduler.log"
mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "scheduler_started $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# The watcher has no PPU allocation. It only hands the already registered
# G4-B queue to safe_runner after the PPU1 endpoint check releases its slot.
for attempt in $(seq 1 180); do
  state="$(python - "$TASKS" <<'PY'
import json, sys
path=sys.argv[1]
try:
    data=json.load(open(path))
except Exception:
    print("unreadable")
    raise SystemExit
active={item.get("task_id"): item for item in data.get("tasks", []) if item.get("active")}
print("VAL_ACTIVE" if "G4A_val40_full_endpoint_verification" in active else "VAL_FREE")
PY
)"
  if [[ "$state" == "VAL_FREE" ]]; then
    break
  fi
  sleep 20
done

if [[ "$state" != "VAL_FREE" ]]; then
  echo "scheduler_timeout waiting for Val40 endpoint task" >&2
  exit 3
fi

echo "launching_g4b_queue $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exec python code/safe_runner.py \
  --task-id G4B_roi_weighted_residual_train_queue_v2 \
  --experiment-group G4_aorta_refinement \
  --ppu 1 \
  --cpu-budget-gib 16 \
  --priority 70 \
  --task-type training \
  --checkpoint-path runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/latest.pt \
  --output-dir runs/G4_aorta_refinement/g4b_training_queue_v2 \
  --cwd "$EXP" \
  -- bash code/run_g4b_when_prior_complete.sh
