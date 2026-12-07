#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
RUN_DIR="${1:-$PACKAGE_ROOT/runtime/formal80}"
INPUT_DIR="${2:-}"
if [[ -z "$INPUT_DIR" ]]; then
  echo "usage: $0 RUN_DIR INPUT_DIR" >&2
  exit 2
fi
export PYTHONPATH="$PACKAGE_ROOT/code/generation:$PACKAGE_ROOT/code/classification/flexi_ct:$PACKAGE_ROOT/code/classification:$PACKAGE_ROOT/code/geometry:$PACKAGE_ROOT/environment/totalsegmentator_pkgs"
python "$PACKAGE_ROOT/code/verify_submission.py" \
  --run-dir "$RUN_DIR" \
  --input-dir "$INPUT_DIR" \
  --submission-dir "$PACKAGE_ROOT/submission" \
  --result-json "$PACKAGE_ROOT/audit/submission_acceptance.json"
