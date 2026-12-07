#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 INPUT_DIR OUTPUT_DIR" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
INPUT_DIR="$(cd -- "$1" && pwd)"
OUTPUT_DIR="$2"
if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$PACKAGE_ROOT/$OUTPUT_DIR"
fi
mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/shards"
export PYTHONPATH="$PACKAGE_ROOT/code/generation:$PACKAGE_ROOT/code/classification/flexi_ct:$PACKAGE_ROOT/code/classification:$PACKAGE_ROOT/code/geometry:$PACKAGE_ROOT/environment/totalsegmentator_pkgs"

python - "$PACKAGE_ROOT/audit/input_manifest.json" "$OUTPUT_DIR/shards" <<'PY'
import json, sys
from pathlib import Path
manifest=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
if manifest.get('status') != 'FROZEN_AUTHORIZED_TEST80' or len(manifest.get('records', [])) != 80:
    raise SystemExit('The frozen authorized Test80 input manifest is required')
ids=[row['case_id'] for row in manifest['records']]
if len(ids) != len(set(ids)):
    raise SystemExit('Duplicate IDs in frozen Test80 input manifest')
target=Path(sys.argv[2])
for index, shard in enumerate((ids[::2], ids[1::2])):
    path=target/f'gpu{index}.txt'
    path.write_text('\n'.join(shard)+'\n',encoding='utf-8')
PY

python "$PACKAGE_ROOT/code/utils/resource_monitor.py" \
  --output "$OUTPUT_DIR/resource_samples.jsonl" \
  --disk-path "$PACKAGE_ROOT" &
MONITOR_PID=$!
cleanup() {
  kill "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

python "$PACKAGE_ROOT/code/infer.py" \
  --input-dir "$INPUT_DIR" --output-dir "$OUTPUT_DIR" \
  --config "$PACKAGE_ROOT/configs/final_system.json" \
  --device cuda:0 --case-list "$OUTPUT_DIR/shards/gpu0.txt" --formal \
  >"$OUTPUT_DIR/logs/gpu0.log" 2>&1 &
GPU0_PID=$!
python "$PACKAGE_ROOT/code/infer.py" \
  --input-dir "$INPUT_DIR" --output-dir "$OUTPUT_DIR" \
  --config "$PACKAGE_ROOT/configs/final_system.json" \
  --device cuda:1 --case-list "$OUTPUT_DIR/shards/gpu1.txt" --formal \
  >"$OUTPUT_DIR/logs/gpu1.log" 2>&1 &
GPU1_PID=$!

STATUS=0
wait "$GPU0_PID" || STATUS=1
wait "$GPU1_PID" || STATUS=1
if [[ "$STATUS" -ne 0 ]]; then
  echo "At least one GPU shard failed. Completed case receipts were retained for resume." >&2
  exit "$STATUS"
fi

python "$PACKAGE_ROOT/code/package_submission.py" \
  --run-dir "$OUTPUT_DIR" \
  --submission-dir "$PACKAGE_ROOT/submission"
python "$PACKAGE_ROOT/code/verify_submission.py" \
  --run-dir "$OUTPUT_DIR" \
  --input-dir "$INPUT_DIR" \
  --submission-dir "$PACKAGE_ROOT/submission" \
  --result-json "$PACKAGE_ROOT/audit/submission_acceptance.json"
