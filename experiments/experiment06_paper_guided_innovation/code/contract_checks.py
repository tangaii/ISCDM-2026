"""Small executable boundary checks for generation restoration and delta math."""
from __future__ import annotations

import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from pipeline import restore_nifti
from train_classifier import domain_augment


def main():
    affine = np.asarray([[-0.8, 0, 0, 10], [0, 0.8, 0, -20], [0, 0, 1.0, -30], [0, 0, 0, 1]], dtype=float)
    reference = nib.Nifti1Image(np.zeros((12, 10, 8), dtype=np.int16), affine)
    source = torch.linspace(-0.2, 0.2, 8 * 6 * 6).reshape(8, 6, 6)
    target = source + 0.25
    generator = torch.Generator().manual_seed(106)
    source_aug, target_aug = domain_augment([source, target], generator)
    delta = (target_aug - source_aug) * 0.5
    interior = delta[1:-1, 1:-1, 1:-1]
    if not torch.isfinite(delta).all() or float(interior.std()) > 1e-5 or float(interior.mean()) <= 0:
        raise AssertionError("synchronized pair augmentation did not preserve the paired intensity change")
    restored = np.arange(12 * 10 * 8, dtype=np.float32).reshape(12, 10, 8)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "restored.nii.gz"
        output = restore_nifti(reference, restored, path)
        reloaded = nib.load(path)
        if reloaded.shape != reference.shape or not np.allclose(reloaded.affine, reference.affine, atol=1e-5):
            raise AssertionError("restored NIfTI geometry changed")
        if not np.isfinite(np.asarray(reloaded.dataobj)).all():
            raise AssertionError("restored NIfTI contains non-finite values")
    print("contract checks passed: synchronized delta augmentation and NIfTI geometry restoration")


if __name__ == "__main__":
    main()
