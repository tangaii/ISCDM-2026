"""PIAD source compatibility and real forward/backward pilot.

PIAD's published training path requires CFD and four-class physical labels.
The local challenge data do not contain those labels, so the pilot keeps the
published TransBTS generator and classifier modules but disables those losses.
"""
from __future__ import annotations

import json
import os
import sys
import time
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/experiment06_paper_guided_innovation"
VENDOR = EXP / "vendor/PIAD"
sys.path.insert(0, str(VENDOR))


def main():
    result = {"status": "NO_GO", "adaptation": "PIAD-ADAPTED", "physical_supervision": "DISABLED: CFD and true/false lumen labels are absent"}
    started = time.monotonic()
    try:
        from model.net import UNetClassifier
        model = UNetClassifier(in_channels=1, out_channels=2).cuda()
        case = "CT201604050519"
        with (ROOT / "selected_cases.csv").open(newline="", encoding="utf-8-sig") as stream:
            label = int(next(row["label"] for row in csv.DictReader(stream) if row["id"] == case))
        source = np.asarray(nib.as_closest_canonical(nib.load(str(ROOT / "训练验证/train/plain" / f"{case}_plain_0000.nii.gz"))).dataobj)
        z = source.shape[2] // 2
        x = torch.from_numpy(source[:, :, z].astype(np.float32))[None, None, None]
        x = F.interpolate(x, size=(32, 128, 128), mode="trilinear", align_corners=False).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        logits = model(x)
        target = torch.full_like(logits, float(label))
        loss = F.binary_cross_entropy(logits, target)
        loss.backward()
        optimizer.step()
        checkpoint = EXP / "runs/G3_piad/piad_adapted_pilot.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "case": case, "label": label, "updates": 1}, checkpoint)
        from experiment import sha256
        result.update({"status": "PILOT_COMPLETE", "case": case, "label": label, "slice": z, "updates": 1, "input_shape": list(x.shape), "loss": float(loss.detach().cpu()), "model": "vendor/PIAD/model/net.py::UNetClassifier", "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": sha256(checkpoint)})
    except Exception as exc:
        result.update({"error_type": type(exc).__name__, "error": str(exc)})
    result["elapsed_seconds"] = time.monotonic() - started
    result["physical_ppu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    out = EXP / "runs/G3_piad/piad_adapted_pilot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
