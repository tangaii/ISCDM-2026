"""Package-local compatibility constants for the original V5 source."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PROJECT = PACKAGE_ROOT.parent
E07 = PACKAGE_ROOT / "references/e07"
RUN = PACKAGE_ROOT / "runtime/generation/e07"
SPLITS = {
    "val": (PACKAGE_ROOT / "validation_data", 40),
    "test": (PACKAGE_ROOT / "authorized_test_data", 80),
}
PLAIN_SUFFIX = "_plain_0000.nii.gz"
CTA_SUFFIX = "_enhance.nii.gz"
COMMIT = "88de676a8c610669c8b46b27b410969d346e23ba"


def reference_module(_name):
    raise RuntimeError("The reproduction package contains inference code only")


def native_data(path):
    import nibabel as nib
    return nib.load(str(path), mmap=True)


def cases(_split):
    raise RuntimeError("Training and development cohort access is excluded from this package")
