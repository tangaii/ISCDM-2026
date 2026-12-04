"""G0 runtime validation of a real full-size FlexiCT backward pass."""
import time

from common import CACHE, PREP, amp, atomic_json, read_json, torch_runtime
from delta_fusion import DeltaFusionClassifier
from views import prepare_pair
import numpy as np
import torch
from torch.nn import functional as F


def main():
    torch_runtime()
    torch.manual_seed(503)
    device = torch.device("cuda:0")
    files = sorted((CACHE / "train/B").glob("*.npy"))[:4]
    inputs = []
    for fn in files:
        plain = CACHE / "train/NCCT" / fn.name
        meta = read_json(plain.with_suffix(".json"))
        a, b = [np.load(p, mmap_mode="r", allow_pickle=False) for p in (plain, fn)]
        inputs.append(prepare_pair(a, b, meta["bounds_dhw"], device, seed=503,
                                   source_spacing_z=meta["spacing_xyz"][2]))
    data = torch.stack(inputs, dim=1)
    model = DeltaFusionClassifier(pretrained=True).to(device).train()
    times = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tick = time.monotonic()
        with amp(device):
            logits = model(*data)
        loss = F.binary_cross_entropy_with_logits(logits.float(), logits.new_tensor([0, 1, 0, 1]).float())
        loss.backward()
        torch.cuda.synchronize()
        times.append(time.monotonic() - tick)
    result = {"status": "PASS", "batch": len(files), "input_dhw": list(data.shape[-3:]),
              "step_seconds_forward_backward": times, "bf16": torch.cuda.is_bf16_supported(),
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
              "encoder_gradient_norm": float(model.backbone.blocks[0].attn.qkv.weight.grad.float().norm())}
    atomic_json(PREP / "classification_step.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
