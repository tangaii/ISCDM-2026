"""Evaluate full-volume nnU-Net Translation predictions for the fixed val40 split."""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from experiment import ROOT, RUNS, dev_cases, sha256, write_json
from evaluate_g1_madunet import generation_metrics_device


def canonical_dhw(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.as_closest_canonical(nib.load(str(path)))
    volume = np.asarray(image.dataobj, dtype=np.float32)
    return image, np.ascontiguousarray(volume.transpose(2, 1, 0))


def evaluate(validation_dir: Path, device_name: str) -> dict:
    cases = dev_cases()
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    if len(val_ids) != 40:
        raise RuntimeError(f"expected exactly 40 validation cases, received {len(val_ids)}")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    records = []
    for index, case_id in enumerate(val_ids, 1):
        prediction_path = validation_dir / f"{case_id}.nii.gz"
        target_path = ROOT / cases[case_id]["enhance"]["path"]
        if not prediction_path.is_file():
            raise FileNotFoundError(f"missing nnU-Net full-volume prediction for {case_id}")
        prediction_image, prediction = canonical_dhw(prediction_path)
        target_image, target = canonical_dhw(target_path)
        if prediction.shape != target.shape or not np.allclose(
                prediction_image.affine, target_image.affine, atol=1e-5):
            raise ValueError(f"prediction geometry differs from the paired CTA for {case_id}")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError(f"non-finite prediction or target values for {case_id}")
        spacing_z = float(cases[case_id]["plain"]["canonical_spacing_mm"][2])
        metrics = generation_metrics_device(prediction, target, device, spacing_z)
        records.append({"case_id": case_id, **metrics})
        if index % 5 == 0 or index == len(val_ids):
            print(f"G2 val {index}/{len(val_ids)}", flush=True)

    names = ("mae_hu", "psnr_db", "ssim_local_3d", "z_gradient_mae_hu_per_mm")
    output = {
        "status": "COMPLETE",
        "method": "nnU-Net Translation 3d_fullres residual U-Net",
        "split": "fixed val40; training and statistics fit on train158",
        "n": len(records),
        "validation_predictions": str(validation_dir),
        "validation_prediction_count": len(list(validation_dir.glob("*.nii.gz"))),
        "checkpoint_sha256": sha256(validation_dir.parent / "checkpoint_best.pth"),
        "evaluation": "canonical RAS, HU clipped [-1000,3000], PSNR range 4000, local 7x7x7 3D SSIM, equal case weighting",
        "aggregate": {name: float(np.mean([row[name] for row in records])) for name in names},
        "per_case": records,
        "device": device_name,
        "test_used": False,
    }
    write_json(validation_dir.parent / "val40_generation_metrics.json", output)
    print(output["aggregate"], flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    evaluate(args.validation_dir, args.device)


if __name__ == "__main__":
    main()
