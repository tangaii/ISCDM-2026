#!/usr/bin/env python3
"""Run the frozen E08 competition system on new NCCT NIfTI inputs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from competition import main

if __name__ == "__main__":
    raise SystemExit(main())
