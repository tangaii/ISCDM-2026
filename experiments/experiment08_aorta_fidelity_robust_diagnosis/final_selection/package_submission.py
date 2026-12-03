#!/usr/bin/env python3
"""Validate and package E08 inference shards."""
from pathlib import Path
import sys

code = Path(__file__).resolve().parents[2] / "experiment07_safe_recovery_innovation/code"
sys.path.insert(0, str(code))
sys.dont_write_bytecode = True
from package_submission import main

if __name__ == "__main__":
    raise SystemExit(main())
