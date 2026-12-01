"""Train the pinned nnU-Net Translation model on the train158/val40 split."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
RUN = EXP / "runs/G2_nnunet_translation_fullres"
sys.path.insert(0, str(EXP / "vendor/nnUNet_translation"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=80)
    args = parser.parse_args()
    os.environ["nnUNet_raw"] = str(RUN / "raw")
    os.environ["nnUNet_preprocessed"] = str(RUN / "preprocessed")
    os.environ["nnUNet_results"] = str(RUN / "results")

    import torch
    from nnunetv2.run.run_training import get_trainer_from_args

    preparation = json.loads((RUN / "preparation.json").read_text())
    if preparation.get("status") != "COMPLETE" or preparation.get("statistics_fit_n") != 158:
        raise RuntimeError("strict G2 preparation is incomplete or its statistics did not use train158 only")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    trainer = get_trainer_from_args(preparation["dataset_id"], "3d_fullres", args.fold,
                                    trainer_name="nnUNetTrainerMRCT",
                                    plans_identifier=preparation["plans_identifier"],
                                    device=torch.device("cuda"))
    trainer.num_epochs = args.epochs
    trainer.num_iterations_per_epoch = args.iterations
    trainer.num_val_iterations_per_epoch = 20
    trainer.save_every = 5
    trainer.run_training()


if __name__ == "__main__":
    main()
