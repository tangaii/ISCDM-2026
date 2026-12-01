"""Run official full-volume validation with the selected nnU-Net checkpoint."""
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
        raise RuntimeError("G2 preparation must be complete with train158-only statistics")
    trainer_dir = RUN / "results" / preparation["input_dataset"] / (
        f"nnUNetTrainerMRCT__{preparation['plans_identifier']}__3d_fullres/fold_0")
    checkpoint = trainer_dir / "checkpoint_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"selected G2 checkpoint is missing: {checkpoint}")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    os.environ["nnUNet_compile"] = "false"
    trainer = get_trainer_from_args(
        preparation["input_dataset"], "3d_fullres", 0,
        trainer_name="nnUNetTrainerMRCT",
        plans_identifier=preparation["plans_identifier"],
        use_compressed=True,
        device=device,
    )
    trainer.load_checkpoint(str(checkpoint))
    trainer.perform_actual_validation()
    print(json.dumps({"status": "COMPLETE", "checkpoint": str(checkpoint),
                      "validation_dir": str(trainer_dir / "validation"),
                      "device": args.device}, indent=2), flush=True)


if __name__ == "__main__":
    main()
