#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "usage: $0 RUN_DIR INPUT_DIR [SUBMISSION_DIR] [--allow-legacy]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
RUN_DIR="$1"
INPUT_DIR="$2"
shift 2
SUBMISSION_DIR="$PACKAGE_ROOT/submission"
ALLOW_LEGACY=0
SUBMISSION_SET=0
VERIFY_ARGS=()
for argument in "$@"; do
  if [[ "$argument" == "--allow-legacy" ]]; then
    ALLOW_LEGACY=1
  elif [[ "$SUBMISSION_SET" -eq 0 ]]; then
    SUBMISSION_DIR="$argument"
    SUBMISSION_SET=1
  else
    echo "unexpected argument: $argument" >&2
    exit 2
  fi
done
if [[ "$ALLOW_LEGACY" -eq 1 ]]; then
  VERIFY_ARGS+=(--allow-legacy)
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PACKAGE_ROOT/code/generation:$PACKAGE_ROOT/code/classification/flexi_ct:$PACKAGE_ROOT/code/classification:$PACKAGE_ROOT/code/geometry:$PACKAGE_ROOT/environment/totalsegmentator_pkgs"
python "$PACKAGE_ROOT/code/verify_submission.py" \
  --run-dir "$RUN_DIR" --input-dir "$INPUT_DIR" \
  --submission-dir "$SUBMISSION_DIR" "${VERIFY_ARGS[@]}"
