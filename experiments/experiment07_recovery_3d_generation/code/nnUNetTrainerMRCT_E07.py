"""Compute-budget adapter for nnUNet_translation's official 3d_fullres trainer."""
from nnunetv2.training.nnUNetTrainer.variants.translation.nnUNetTrainerMRCT import nnUNetTrainerMRCT


class nnUNetTrainerMRCT_E07(nnUNetTrainerMRCT):
    """Preserve its residual 3D U-Net and L1 objective with an E07 finite run budget."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_epochs = 40
        self.save_every = 5
