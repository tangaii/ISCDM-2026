#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 INPUT_DIR OUTPUT_DIR [DEVICE]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
INPUT_DIR="$1"
OUTPUT_DIR="$2"
DEVICE="${3:-cuda:0}"

export PYTHONPATH="$PACKAGE_ROOT/code/generation:$PACKAGE_ROOT/code/classification/flexi_ct:$PACKAGE_ROOT/code/classification:$PACKAGE_ROOT/code/geometry:$PACKAGE_ROOT/environment/totalsegmentator_pkgs"
python "$PACKAGE_ROOT/code/infer.py" \
  --input-dir "$INPUT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --config "$PACKAGE_ROOT/configs/final_system.json" \
  --device "$DEVICE"
