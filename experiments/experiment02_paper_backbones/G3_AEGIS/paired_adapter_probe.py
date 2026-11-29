#!/usr/bin/env python3
"""Exercise the official CADE -> MMF path on one real validation NCCT.

This is a compatibility and data-adapter probe. It deliberately uses a small
volume and one DDIM step, so its output is excluded from the formal metrics.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENDOR = ROOT / "vendor"
COMMON = ROOT.parent / "common"
sys.path[:0] = [str(SOURCE), str(VENDOR), str(COMMON)]
os.environ.setdefault("AEGIS_CLIP_PATH", str(ROOT / "weights" / "clip-vit-large-patch14"))

from cldm.ddim_hacked import DDIMSampler  # noqa: E402
from cldm.model import create_model, load_state_dict  # noqa: E402
from data import read_cases  # noqa: E402
from MMF_UNet.unet3d.model import get_model  # noqa: E402


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CONFIG = SOURCE / "CADE_utils" / "z2_my_cldm_v15.yaml"
CADE_CKPT = ROOT / "weights" / "CADE.ckpt"
MMF_CKPT = ROOT / "weights" / "MMF_16_32_64_128.pth"
OUT = ROOT / "paired_adapter_probe.json"


def normalize_hu(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if int(np.nanmin(values)) == -1024:
        values = values + 1024.0
    return np.clip(values, 0.0, 2048.0) / 2048.0


def load_mmf() -> torch.nn.Module:
    config = {
        "name": "UNet3D",
        "in_channels": 3,
        "out_channels": 1,
        "layer_order": "gcr",
        "f_maps": [16, 32, 64, 128],
        "num_groups": 8,
        "is_segmentation": False,
    }
    model = get_model(config)
    raw = torch.load(MMF_CKPT, map_location="cpu", weights_only=False)
    state = {key[7:] if key.startswith("module.") else key: value for key, value in raw.items()}
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"MMF strict load returned missing={missing}, unexpected={unexpected}")
    return model.to(DEVICE).eval()


def cade_view(volume: np.ndarray, model: torch.nn.Module, sampler: DDIMSampler) -> np.ndarray:
    """Run the official CADE sampler on all slices of one view."""
    outputs = []
    model.control_scales = [1.0] * 13
    for start in range(0, volume.shape[0], 4):
        batch = volume[start : start + 4]
        source = torch.from_numpy(batch).to(DEVICE, dtype=torch.float32)
        source = F.interpolate(source[:, None], size=(64, 64), mode="bilinear", align_corners=False)
        control = source.repeat(1, 3, 1, 1)
        context = model.get_learned_conditioning(["transverse plane"] * len(batch))
        cond = {"c_concat": [control], "c_crossattn": [context]}
        with torch.inference_mode():
            samples, _ = sampler.sample(
                S=1,
                batch_size=len(batch),
                shape=(4, 8, 8),
                conditioning=cond,
                verbose=False,
                eta=0.0,
                unconditional_guidance_scale=1.0,
                unconditional_conditioning=None,
            )
            decoded = model.decode_first_stage(samples).mean(dim=1, keepdim=True)
            decoded = F.interpolate(decoded, size=batch.shape[-2:], mode="bilinear", align_corners=False)
        outputs.append(decoded[:, 0].float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def main() -> None:
    cases = read_cases(("val",))
    case = cases[0]
    started = time.time()
    report = {
        "status": "RUNNING",
        "case_id": case.case_id,
        "split": case.split,
        "plain_path": str(case.plain_path),
        "device": str(DEVICE),
        "formal_metrics_included": False,
        "target_cta_read": False,
        "target_shape_dhw": [8, 16, 16],
        "ddim_steps": 1,
    }
    try:
        plain_image = nib.as_closest_canonical(nib.load(str(case.plain_path)))
        plain = normalize_hu(np.asarray(plain_image.dataobj, dtype=np.float32))
        volume = torch.from_numpy(plain[None, None]).float()
        volume = F.interpolate(volume, size=(8, 16, 16), mode="trilinear", align_corners=False)[0, 0].numpy()
        report["input_shape_canonical"] = list(plain.shape)
        report["adapter_volume_shape_dhw"] = list(volume.shape)

        cade = create_model(str(CONFIG)).eval()
        state = load_state_dict(str(CADE_CKPT), location="cpu")
        missing, unexpected = cade.load_state_dict(state, strict=False)
        del state
        cade = cade.to(DEVICE).eval()
        sampler = DDIMSampler(cade)

        transverse = cade_view(volume, cade, sampler)
        coronal = np.transpose(cade_view(np.transpose(volume, (1, 0, 2)), cade, sampler), (1, 0, 2))
        sagittal = np.transpose(cade_view(np.transpose(volume, (2, 0, 1)), cade, sampler), (1, 2, 0))
        views = np.stack([transverse, sagittal, coronal], axis=0).astype(np.float32)
        mmf = load_mmf()
        with torch.inference_mode():
            contrast_map = mmf(torch.from_numpy(views[None]).to(DEVICE))
        prediction = volume + contrast_map[0, 0].float().cpu().numpy()
        report.update(
            {
                "cade_missing_key_count": len(missing),
                "cade_unexpected_key_count": len(unexpected),
                "view_tensor_shape_bcdhw": list(views[None].shape),
                "mmf_missing_key_count": 0,
                "mmf_unexpected_key_count": 0,
                "mmf_output_shape": list(contrast_map.shape),
                "prediction_shape": list(prediction.shape),
                "prediction_finite": bool(np.isfinite(prediction).all()),
                "contrast_map_min_max": [float(contrast_map.min().cpu()), float(contrast_map.max().cpu())],
                "prediction_normalized_min_max": [float(prediction.min()), float(prediction.max())],
                "status": "PASS",
            }
        )
    except Exception as exc:
        report.update({"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc)})
    report["elapsed_sec"] = time.time() - started
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
