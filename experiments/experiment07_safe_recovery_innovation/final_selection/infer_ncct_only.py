#!/usr/bin/env python3
"""Stable public entry point for NCCT-only experiment 07 inference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from infer_ncct_only import main


if __name__ == "__main__":
    raise SystemExit(main())
