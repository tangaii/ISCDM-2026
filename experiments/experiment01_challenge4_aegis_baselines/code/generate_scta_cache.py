import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models import ResidualUNet2p5D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--slice-batch-size", type=int, default=32)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if args.shard_index < 0 or args.shard_index >= args.shards:
        raise ValueError("invalid shard index")
    device = torch.device(args.device)
    manifest = json.loads((Path(args.cache) / "manifest.json").read_text())
    cases = [r for r in manifest["cases"] if r["split"] in {"train", "val"}]
    cases = sorted(cases, key=lambda r: r["id"])[args.shard_index::args.shards]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.generator, map_location="cpu", weights_only=False)
    model = ResidualUNet2p5D(3, base=16).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    for row in cases:
        target = out / f"{row['id']}.npz"
        if target.exists() and target.stat().st_size > 1024:
            continue
        data = np.load(Path(args.cache) / f"{row['id']}.npz")
        plain = data["plain"].astype(np.float32)
        norm_plain = np.clip(plain, -1000, 3000) / 2000.0 - 0.5
        padded = np.pad(norm_plain, ((1, 1), (0, 0), (0, 0)), mode="edge")
        contexts = np.stack([padded[z:z + 3] for z in range(plain.shape[0])], axis=0)[:, :, None]
        delta = np.empty_like(plain, dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, plain.shape[0], args.slice_batch_size):
                end = min(start + args.slice_batch_size, plain.shape[0])
                x = torch.from_numpy(contexts[start:end]).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    delta[start:end] = model(x)[:, 0].float().cpu().numpy() * 4000.0
        scta = np.clip(plain + delta, -1000, 3000).astype(np.float16)
        tmp = out / f".{row['id']}.tmp.npz"
        np.savez_compressed(tmp, scta=scta)
        tmp.replace(target)
    print(f"generated {len(cases)} cases on {args.device} shard {args.shard_index}/{args.shards}", flush=True)


if __name__ == "__main__":
    main()
