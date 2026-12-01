"""Launch the pinned nnU-Net Translation 3d_fullres development fold."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import os
import sys

EXP = Path(__file__).resolve().parents[1]
RUN = EXP / "runs/G2_nnunet_translation"
sys.path.insert(0, str(EXP / "vendor/nnUNet_translation"))
sys.path.insert(0, str(EXP / "code"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    os.environ["nnUNet_raw"] = str(RUN / "raw")
    os.environ["nnUNet_preprocessed"] = str(RUN / "preprocessed")
    os.environ["nnUNet_results"] = str(RUN / "results")
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args
    prep = json.loads((RUN / "preparation.json").read_text())
    torch.cuda.set_device(torch.device(args.device))
    trainer = get_trainer_from_args(prep["dataset_id"], "3d_fullres", args.fold,
                                    trainer_name="nnUNetTrainerMRCT",
                                    plans_identifier=prep["plans_identifier"], device=torch.device("cuda"))
    trainer.num_epochs = 40
    trainer.num_iterations_per_epoch = 80
    trainer.num_val_iterations_per_epoch = 20
    trainer.save_every = 5
    trainer.run_training()


if __name__ == "__main__":
    main()
