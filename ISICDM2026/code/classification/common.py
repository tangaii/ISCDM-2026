"""Package-local classifier paths and runtime helpers."""
from pathlib import Path
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
FLEXICT = PACKAGE_ROOT / "weights/classification/FlexiCT-3D.safetensors"
DHW = (224, 160, 160)
GRID = (14, 10, 10)
PATCH = 16
SPACING = 1.5
AIR = -1000.0
