#!/usr/bin/env bash
set -u

EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$EXP_DIR/../../.." && pwd)"
TRAIN_PID="${1:-1168026}"
LOG_DIR="$EXP_DIR/logs"
RUN_DIR="$EXP_DIR/formal_run_hu_fixed"
EVAL_LOG="$LOG_DIR/formal_full_volume_eval.log"
EXIT_FILE="$LOG_DIR/formal_full_volume_eval.exit"

mkdir -p "$LOG_DIR"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 60
done

cd "$PROJECT_ROOT"
set +e
python -u experiments/experiment02_paper_backbones/G3_AEGIS/evaluate_full_volume.py \
    --checkpoint "$RUN_DIR/best.pt" \
    --device cuda:0 \
    --batch-size 4 \
    --ddim-steps 10 \
    --guidance-scale 1.0 \
    --seed 0 \
    --out "$RUN_DIR/generation_metrics" \
    2>&1 | tee "$EVAL_LOG"
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > "$EXIT_FILE"
exit "$status"
