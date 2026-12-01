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
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=80)
    args = parser.parse_args()
    os.environ["nnUNet_raw"] = str(RUN / "raw")
    os.environ["nnUNet_preprocessed"] = str(RUN / "preprocessed")
    os.environ["nnUNet_results"] = str(RUN / "results")

    import torch
    from nnunetv2.run.run_training import get_trainer_from_args

    preparation_path = RUN / "preparation_memmap.json"
    if not preparation_path.is_file():
        preparation_path = RUN / "preparation.json"
    preparation = json.loads(preparation_path.read_text())
    if preparation.get("status") != "COMPLETE" or preparation.get("statistics_fit_n") != 158:
        raise RuntimeError("strict G2 preparation is incomplete or its statistics did not use train158 only")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    os.environ["nnUNet_compile"] = "false"
    from experiment import sha256, write_json
    write_json(RUN / "training_job.json", {
        "status": "RUNNING",
        "method": "official nnU-Net Translation 3d_fullres residual U-Net",
        "dataset": preparation["input_dataset"],
        "split": "fixed train158/val40",
        "statistics_fit_n": 158,
        "configuration": "3d_fullres",
        "patch_size_dhw": [112, 160, 112],
        "epochs": args.epochs,
        "iterations_per_epoch": args.iterations,
        "validation_iterations_per_epoch": 20,
        "device": args.device,
        "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "preparation_sha256": sha256(preparation_path),
        "trainer_code_sha256": sha256(Path(__file__).resolve()),
        "test_used": False,
    })
    trainer = get_trainer_from_args(preparation["input_dataset"], "3d_fullres", args.fold,
                                    trainer_name="nnUNetTrainerMRCT",
                                    plans_identifier=preparation["plans_identifier"],
                                    use_compressed=True,
                                    device=device)
    trainer.num_epochs = args.epochs
    trainer.num_iterations_per_epoch = args.iterations
    trainer.num_val_iterations_per_epoch = 20
    trainer.save_every = 5
    trainer.run_training()


if __name__ == "__main__":
    main()
