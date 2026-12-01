"""One real AortaDiff conditional diffusion forward/backward on a dev pair.

This deliberately uses the upstream UNet and Gaussian diffusion modules.  It
does not fabricate the missing lumen/thrombus labels required by the official
OxAAA multitask loader.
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

# The upstream diffusion module imports wandb for optional visualization even
# when no logging is requested.  Keep that optional dependency inert for this
# local forward/backward pilot.
class _WandbStub:
    def log(self, *args, **kwargs):
        return None
    class Image:
        def __init__(self, *args, **kwargs):
            pass

sys.modules.setdefault("wandb", _WandbStub())

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/experiment06_paper_guided_innovation"
VENDOR = EXP / "vendor/AortaDiff"
sys.path.insert(0, str(VENDOR))

from configs import get_config  # noqa: E402
from models.unet import UNetModel  # noqa: E402
from utils.script_util import create_gaussian_diffusion  # noqa: E402


def norm(values):
    values = np.clip(values.astype(np.float32), -1024.0, 3071.0)
    return values / 2047.5 - 1.0


def main():
    case = "CT201604050519"
    plain = ROOT / "训练验证/train/plain" / f"{case}_plain_0000.nii.gz"
    target = ROOT / "训练验证/train/enhance" / f"{case}_enhance.nii.gz"
    source = np.asarray(nib.as_closest_canonical(nib.load(str(plain))).dataobj)
    truth = np.asarray(nib.as_closest_canonical(nib.load(str(target))).dataobj)
    z = source.shape[2] // 2
    x = torch.from_numpy(norm(source[:, :, z]))[None, None]
    y = torch.from_numpy(norm(truth[:, :, z]))[None, None]
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    y = F.interpolate(y, size=(256, 256), mode="bilinear", align_corners=False)
    config = get_config.file_from_dataset("oxaaa")
    config.diffusion.steps = 1000
    config.diffusion.noise_schedule = "cosine"
    config.score_model.num_input_channels = 1
    config.score_model.image_size = 256
    config.score_model.channel_mult = (1, 1, 2, 3, 4)
    config.score_model.attention_ds = [8, 16, 32]
    diffusion = create_gaussian_diffusion(config, timestep_respacing=False)
    model = UNetModel(
        in_channels=1, model_channels=config.score_model.num_channels,
        out_channels=1, num_res_blocks=config.score_model.num_res_blocks,
        attention_resolutions=tuple(config.score_model.attention_ds),
        dropout=config.score_model.dropout, channel_mult=config.score_model.channel_mult,
        use_checkpoint=False, use_fp16=False, num_heads=config.score_model.num_heads,
        num_head_channels=config.score_model.num_head_channels, num_heads_upsample=config.score_model.num_heads_upsample,
        use_scale_shift_norm=config.score_model.use_scale_shift_norm, resblock_updown=config.score_model.resblock_updown,
        image_level_cond=True,
    ).cuda()
    x, y = x.cuda(), y.cuda()
    t = torch.tensor([500], device="cuda", dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    noise = torch.randn_like(y)
    noisy = diffusion.q_sample(y, noise, t)
    prediction, aux = model(torch.cat((noisy, x), dim=1), diffusion._scale_timesteps(t))
    # The official second head predicts lumen masks.  No mask target is
    # available for this case, so its loss is disabled rather than fabricated.
    loss = F.l1_loss(prediction.float(), y.float())
    loss.backward()
    optimizer.step()
    checkpoint = EXP / "runs/G2_aortadiff/aortadiff_adapted_pilot.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config.to_dict(), "case": case, "slice": z, "steps": 1000}, checkpoint)
    result = {
        "status": "PILOT_COMPLETE",
        "adaptation": "AortaDiff-ADAPTED conditional score UNet, real CTA reconstruction pilot",
        "upstream_multitask_masks": "DISABLED: no fabricated lumen/thrombus labels",
        "case": case, "slice": z, "input_shape": list(x.shape), "diffusion_steps": 1000,
        "loss": float(loss.detach().cpu()), "elapsed_seconds": time.monotonic() - started,
        "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checkpoint": str(checkpoint.relative_to(ROOT)),
    }
    (EXP / "runs/G2_aortadiff/pilot_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
