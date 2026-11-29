#!/usr/bin/env python3
"""Independent NCCT-only validation inference for the selected FlexiCT checkpoint.

This entry point intentionally reads only ``val/plain`` paths.  It does not use
the paired CTA files, so it exercises the same input contract available at test
time and leaves an auditable prediction CSV and preprocessing manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(EXP_DIR / "source"))
from flexi_ct import Flexi_CT_3D  # noqa: E402
from train_dissection import (  # noqa: E402
    FlexiDissectionClassifier,
    preprocess_ncct,
)


class NCCTDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, log):
        self.rows = rows.reset_index(drop=True)
        self.volumes: list[np.ndarray] = []
        self.infos: list[dict[str, object]] = []
        started = time.time()
        for index, row in self.rows.iterrows():
            path = PROJECT_ROOT / "训练验证" / "val" / "plain" / f"{row.id}_plain_0000.nii.gz"
            volume, info = preprocess_ncct(path)
            info["plain_path"] = str(path)
            info["enhance_path_read"] = False
            self.volumes.append(volume)
            self.infos.append(info)
            if (index + 1) % 20 == 0 or index + 1 == len(self.rows):
                log(f"preprocessed {index + 1}/{len(self.rows)} val/plain cases")
        log(f"preprocessing wall_sec={time.time() - started:.1f}")

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, index: int):
        volume = torch.from_numpy(np.ascontiguousarray(self.volumes[index].astype(np.float32)))
        return volume.unsqueeze(0), index


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, default=EXP_DIR / "checkpoints/G2_FlexiCT3D_seed0_best.pt")
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR / "runs/seed0")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    log_path = args.out_dir / "independent_val_plain_inference.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    started = time.time()
    rows = pd.read_csv(PROJECT_ROOT / "selected_cases.csv")
    rows = rows[rows.split == "val"].reset_index(drop=True)
    if len(rows) != 40 or rows.id.duplicated().any():
        raise RuntimeError(f"expected 40 unique val rows, got {len(rows)}")
    log(f"PID={__import__('os').getpid()} device={device} PPU={torch.cuda.get_device_name(device.index)}")
    log(f"checkpoint={args.checkpoint} sha256={sha256(args.checkpoint)}")
    dataset = NCCTDataset(rows, log)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    official = EXP_DIR / "weights/FlexiCT-3D.pth"
    backbone = Flexi_CT_3D(checkpoint_path=str(official), device="cpu")
    backbone.backbone.patch_embed_3D.set_patch_size(16)
    backbone.backbone.patch_size = 16
    model = FlexiDissectionClassifier(backbone).to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    probabilities = np.empty(len(dataset), dtype=np.float64)
    with torch.inference_mode():
        for volume_batch, indices in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(volume_batch.to(device, non_blocking=True))
            values = torch.sigmoid(logits.float()).cpu().numpy().astype(np.float64)
            probabilities[np.asarray(indices)] = values

    output = rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    output["probability"] = probabilities
    csv_path = args.out_dir / "independent_val_plain_inference.csv"
    output.to_csv(csv_path, index=False)
    finite = bool(np.isfinite(probabilities).all())
    shape_affine_checks = []
    for row in rows.itertuples(index=False):
        image = nib.load(str(PROJECT_ROOT / "训练验证" / "val" / "plain" / f"{row.id}_plain_0000.nii.gz"))
        shape_affine_checks.append({
            "id": row.id,
            "shape_xyz": [int(value) for value in image.shape[:3]],
            "affine_finite": bool(np.isfinite(image.affine).all()),
            "orientation_codes": list(nib.aff2axcodes(image.affine)),
        })
    result = {
        "status": "COMPLETE",
        "input_contract": "NCCT-only val/plain",
        "enhance_path_read": False,
        "n_cases": len(rows),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "official_pretrained_checkpoint": str(official),
        "device": str(device),
        "physical_device_name": torch.cuda.get_device_name(device.index),
        "batch_size": args.batch_size,
        "probabilities_finite": finite,
        "probability_min_max": [float(probabilities.min()), float(probabilities.max())],
        "shape_affine_checks": shape_affine_checks,
        "prediction_csv": str(csv_path),
        "elapsed_wall_sec": time.time() - started,
    }
    (args.out_dir / "independent_val_plain_inference.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log(json.dumps({k: result[k] for k in ("n_cases", "probabilities_finite", "probability_min_max", "elapsed_wall_sec")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
