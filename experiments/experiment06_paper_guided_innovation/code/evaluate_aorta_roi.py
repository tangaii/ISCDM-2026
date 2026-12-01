"""Evaluate generation error inside QC-passed TotalSegmentator aorta masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from experiment import EXP, ROOT, sha256
from pipeline import generate_cta, load_generator

MASK_QC = EXP / "runs/G0_foundation/mask_geometry_qc.json"
MASK_ROOT = EXP / "runs/G0_foundation/aorta_masks"
OUTPUT_ROOT = EXP / "runs/G1_dense_ctagan/aorta_roi"
LOW_HU = -1000.0
HIGH_HU = 3000.0


def load_ras(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.as_closest_canonical(nib.load(str(path)))
    volume = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(volume).all():
        raise ValueError(f"non-finite image data in {path}")
    return image, volume


def evaluate_case(case_id: str, model, device: torch.device, generator_batch: int) -> dict:
    plain_path = ROOT / "训练验证/val/plain" / f"{case_id}_plain_0000.nii.gz"
    target_path = ROOT / "训练验证/val/enhance" / f"{case_id}_enhance.nii.gz"
    mask_path = MASK_ROOT / case_id / "aorta.nii.gz"
    plain_image, plain = load_ras(plain_path)
    target_image, target = load_ras(target_path)
    mask_image, mask_raw = load_ras(mask_path)
    if plain.shape != target.shape or plain.shape != mask_raw.shape:
        raise ValueError(f"shape mismatch for {case_id}")
    if not np.allclose(plain_image.affine, target_image.affine, atol=1e-5):
        raise ValueError(f"NCCT/CTA geometry mismatch for {case_id}")
    if not np.allclose(plain_image.affine, mask_image.affine, atol=1e-5):
        raise ValueError(f"mask geometry mismatch for {case_id}")

    mask = mask_raw > 0.5
    if not mask.any():
        raise ValueError(f"empty aorta mask for {case_id}")
    spacing = tuple(float(value) for value in plain_image.header.get_zooms()[:3])
    prediction = generate_cta(model, plain, device, generator_batch, ("direct",), amp=True)["direct"]
    clipped_prediction = np.clip(prediction[mask], LOW_HU, HIGH_HU)
    clipped_target = np.clip(target[mask], LOW_HU, HIGH_HU)
    difference = clipped_prediction - clipped_target
    mse = float(np.mean(np.square(difference, dtype=np.float32), dtype=np.float64))
    raw_mae = float(np.mean(np.abs(prediction[mask] - target[mask]), dtype=np.float64))
    return {
        "id": case_id,
        "mask_voxels": int(mask.sum()),
        "mask_fraction": float(mask.mean()),
        "mae_hu_clipped": float(np.mean(np.abs(difference), dtype=np.float64)),
        "psnr_db_clipped_range4000": float(20 * np.log10(4000.0) - 10 * np.log10(max(mse, 1e-12))),
        "mae_hu_unclipped": raw_mae,
        "target_hu_min_in_mask": float(target[mask].min()),
        "target_hu_max_in_mask": float(target[mask].max()),
        "prediction_hu_min_in_mask": float(prediction[mask].min()),
        "prediction_hu_max_in_mask": float(prediction[mask].max()),
        "spacing_xyz_mm": list(spacing),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator-batch", type=int, default=1)
    args = parser.parse_args()

    qc = json.loads(MASK_QC.read_text(encoding="utf-8"))
    ids = [
        case["id"] for case in qc["cases"]
        if case["split"] == "val" and case["z_gaps"] == 0
    ]
    if len(ids) != 9:
        raise ValueError(f"expected nine gap-free val masks, found {len(ids)}")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = load_generator(args.checkpoint, device)
    records = []
    for index, case_id in enumerate(ids, start=1):
        records.append(evaluate_case(case_id, model, device, args.generator_batch))
        print(f"{args.model_name} {index}/{len(ids)} {case_id}", flush=True)

    result = {
        "status": "COMPLETE",
        "model_name": args.model_name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "physical_ppu": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        "device": str(device),
        "generator_batch": args.generator_batch,
        "mask_source": "TotalSegmentator Task291 aorta pseudo-labels",
        "mask_qc_source": str(MASK_QC.relative_to(EXP)),
        "split": "val only",
        "test_read": False,
        "n_cases": len(records),
        "n_masks_voxels": int(sum(record["mask_voxels"] for record in records)),
        "equal_case_mean_mae_hu_clipped": float(np.mean([r["mae_hu_clipped"] for r in records])),
        "equal_case_mean_psnr_db_clipped_range4000": float(np.mean([r["psnr_db_clipped_range4000"] for r in records])),
        "equal_case_mean_mae_hu_unclipped": float(np.mean([r["mae_hu_unclipped"] for r in records])),
        "per_case": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_case"}, indent=2))


if __name__ == "__main__":
    main()
