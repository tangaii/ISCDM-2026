#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "usage: $0 INPUT_DIR OUTPUT_DIR [DEVICE] [--dev]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
INPUT_DIR="$(cd -- "$1" && pwd)"
OUTPUT_DIR="$2"
shift 2
DEVICE="cuda:0"
MODE="formal"
for argument in "$@"; do
  case "$argument" in
    --dev) MODE="development" ;;
    cuda:*) DEVICE="$argument" ;;
    *) echo "unknown argument: $argument" >&2; exit 2 ;;
  esac
done

if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$PACKAGE_ROOT/$OUTPUT_DIR"
fi
OUTPUT_DIR="$(realpath -m -- "$OUTPUT_DIR")"
OFFICIAL_RUN_DIR="$(realpath -m -- "$PACKAGE_ROOT/runtime/formal80")"
OFFICIAL_SUBMISSION_DIR="$(realpath -m -- "$PACKAGE_ROOT/submission")"
if [[ "$OUTPUT_DIR" == "$PACKAGE_ROOT" || "$OUTPUT_DIR" == "$OFFICIAL_RUN_DIR" \
      || "$OUTPUT_DIR" == "$OFFICIAL_SUBMISSION_DIR" \
      || "$OUTPUT_DIR" == "$OFFICIAL_SUBMISSION_DIR"/* ]]; then
  echo "choose a new reproduction output directory; protected official artifacts cannot be used as an output target" >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PACKAGE_ROOT/code/generation:$PACKAGE_ROOT/code/classification/flexi_ct:$PACKAGE_ROOT/code/classification:$PACKAGE_ROOT/code/geometry:$PACKAGE_ROOT/environment/totalsegmentator_pkgs"
mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/audit"
SUBMISSION_DIR="$OUTPUT_DIR/submission"

if [[ "$MODE" == "formal" ]]; then
  if [[ -e "$SUBMISSION_DIR/synthetic_CTA.zip" || -e "$SUBMISSION_DIR/predictions.csv" ]]; then
    if [[ -f "$SUBMISSION_DIR/synthetic_CTA.zip" && -f "$SUBMISSION_DIR/predictions.csv" ]]; then
      python "$PACKAGE_ROOT/code/verify_submission.py" \
        --run-dir "$OUTPUT_DIR" --input-dir "$INPUT_DIR" \
        --submission-dir "$SUBMISSION_DIR"
      exit 0
    fi
    echo "partial submission artifacts already exist in $SUBMISSION_DIR; preserving them and stopping" >&2
    exit 1
  fi
fi

MONITOR_PID=""
if [[ "$MODE" == "formal" ]]; then
  python "$PACKAGE_ROOT/code/utils/resource_monitor.py" \
    --output "$OUTPUT_DIR/resource_samples.jsonl" --disk-path "$PACKAGE_ROOT" &
  MONITOR_PID=$!
fi
cleanup() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

ARGS=(--input-dir "$INPUT_DIR" --output-dir "$OUTPUT_DIR"
      --config "$PACKAGE_ROOT/configs/final_system.json" --device "$DEVICE")
if [[ "$MODE" == "formal" ]]; then
  ARGS+=(--formal)
else
  echo "Running development cold-start mode, limited to four cases"
fi
python "$PACKAGE_ROOT/code/infer.py" "${ARGS[@]}" 2>&1 | tee "$OUTPUT_DIR/logs/inference.log"

if [[ "$MODE" == "formal" ]]; then
  python "$PACKAGE_ROOT/code/package_submission.py" \
    --run-dir "$OUTPUT_DIR" --input-dir "$INPUT_DIR" \
    --submission-dir "$SUBMISSION_DIR"
  python "$PACKAGE_ROOT/code/verify_submission.py" \
    --run-dir "$OUTPUT_DIR" --input-dir "$INPUT_DIR" \
    --submission-dir "$SUBMISSION_DIR" \
    --result-json "$OUTPUT_DIR/audit/submission_acceptance.json"
fi
