#!/usr/bin/env python3
"""Full 40-case G2-C evaluation using the audited E02 metric protocol."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
PROJECT_ROOT = EXP_DIR.parents[1]
E03_CODE = PROJECT_ROOT / "experiments/experiment03_aorta_generalization/code"
if str(E03_CODE) not in sys.path:
    sys.path.insert(0, str(E03_CODE))
VENDOR_DIR = E03_CODE / "vendor_ctagan"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from Model.HdGan import Generator  # noqa: E402
from common_generation_metrics import generation_metrics  # noqa: E402
from common_utils import physical_device_record, write_json  # noqa: E402

HU_LOW = -1024.0
HU_HIGH = 3071.0


def normalize(volume: np.ndarray) -> np.ndarray:
    return np.clip((volume.astype(np.float32) - HU_LOW) / (HU_HIGH - HU_LOW) * 2.0 - 1.0, -1.0, 1.0)


def denormalize(volume: np.ndarray) -> np.ndarray:
    return (np.clip(volume, -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


@torch.inference_mode()
def predict_volume(generator: torch.nn.Module, volume_xyz: np.ndarray, device: torch.device, batch_size: int, image_size: int, amp: bool) -> np.ndarray:
    slices = []
    for z in range(volume_xyz.shape[2]):
        plane = torch.from_numpy(np.ascontiguousarray(normalize(volume_xyz[:, :, z])))[None, None]
        if plane.shape[-1] != image_size or plane.shape[-2] != image_size:
            plane = F.interpolate(plane, size=(image_size, image_size), mode="bilinear", align_corners=False)
        slices.append(plane)
    outputs = []
    for start in range(0, len(slices), batch_size):
        batch = torch.cat(slices[start:start + batch_size], dim=0).to(device)
        context = torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.autocast("cpu", enabled=False)
        with context:
            prediction = generator(batch).float().cpu()
        if prediction.shape[-2] != volume_xyz.shape[0] or prediction.shape[-1] != volume_xyz.shape[1]:
            prediction = F.interpolate(prediction, size=(volume_xyz.shape[0], volume_xyz.shape[1]), mode="bilinear", align_corners=False)
        outputs.append(prediction[:, 0].numpy())
    return denormalize(np.transpose(np.concatenate(outputs, axis=0), (1, 2, 0)))


def canonical_pair(row: dict[str, object]) -> tuple[np.ndarray, np.ndarray, nib.Nifti1Image]:
    plain_image = nib.as_closest_canonical(nib.load(str(row["plain"]), mmap=True))
    target_image = nib.as_closest_canonical(nib.load(str(row["enhance"]), mmap=True))
    plain = np.asarray(plain_image.dataobj, dtype=np.float32)
    target = np.asarray(target_image.dataobj, dtype=np.float32)
    if plain.shape != target.shape:
        raise RuntimeError(f"shape mismatch for {row['id']}: {plain.shape} vs {target.shape}")
    return plain, target, plain_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    state = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    generator = Generator(1, 1).to(device)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()
    table = __import__("pandas").read_csv(PROJECT_ROOT / "selected_cases.csv")
    table = table[table["split"].eq("val")].copy().reset_index(drop=True)
    rows = []
    visual_cases = []
    for index, item in table.iterrows():
        case = {"id": str(item["id"]), "label": int(item["label"]), "plain": PROJECT_ROOT / "训练验证/val/plain" / f"{item['id']}_plain_0000.nii.gz", "enhance": PROJECT_ROOT / "训练验证/val/enhance" / f"{item['id']}_enhance.nii.gz"}
        plain, target, canonical = canonical_pair(case)
        prediction = predict_volume(generator, plain, device, max(1, args.batch_size), args.image_size, amp)
        metrics = generation_metrics(prediction, target)
        rows.append({"id": case["id"], "label": case["label"], **metrics})
        if args.visualize and ((case["label"] == 1 and sum(item["label"] == 1 for item in visual_cases) < 3) or (case["label"] == 0 and sum(item["label"] == 0 for item in visual_cases) < 3)):
            visual_cases.append({"id": case["id"], "label": case["label"], "plain": plain, "target": target, "prediction": prediction})
        print(f"{index + 1}/{len(table)} {case['id']} MAE={metrics['mae_hu']:.4f} PSNR={metrics['psnr_db']:.4f} SSIM={metrics['ssim_local_3d']:.6f}", flush=True)
    out = EXP_DIR / "runs/G3_ctagan_refine" / args.name / "full_val"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_case.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = ("mae_hu", "psnr_db", "ssim_local_3d")
    summary = {
        "status": "COMPLETE",
        "name": args.name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": state.get("epoch"),
        "device": physical_device_record(device),
        "amp": amp,
        "val_cases": len(rows),
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in keys},
        "per_case_csv": str(out / "per_case.csv"),
        "protocol": {"voxel_space": "canonical RAS patient space", "intensity": "common metrics clip both volumes to [-1000,3000] HU", "psnr_data_range": 4000, "ssim": "E02 common metrics 7x7x7 local 3-D SSIM", "roi": "no official aortic ROI used"},
    }
    write_json(out / "metrics.json", summary)
    if args.visualize:
        try:
            import matplotlib.pyplot as plt

            visual_dir = out / "visualizations"
            visual_dir.mkdir(exist_ok=True)
            for case in visual_cases:
                z = case["plain"].shape[2] // 2
                images = [case["plain"][:, :, z], case["target"][:, :, z], case["prediction"][:, :, z], np.abs(case["prediction"][:, :, z] - case["target"][:, :, z])]
                labels = ["NCCT", "CTA target", args.name, "absolute error"]
                figure, axes = plt.subplots(1, 4, figsize=(16, 4))
                for axis, image, title in zip(axes, images, labels):
                    axis.imshow(np.clip(image, -1000, 3000), cmap="gray", vmin=-1000, vmax=1000)
                    axis.set_title(title)
                    axis.axis("off")
                figure.suptitle(f"{case['id']} label={case['label']} z={z}")
                figure.tight_layout()
                figure.savefig(visual_dir / f"{case['id']}.png", dpi=120)
                plt.close(figure)
            summary["visualization_cases"] = [{"id": item["id"], "label": item["label"]} for item in visual_cases]
            write_json(out / "metrics.json", summary)
        except Exception as exc:
            summary["visualization_error"] = repr(exc)
            write_json(out / "metrics.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
