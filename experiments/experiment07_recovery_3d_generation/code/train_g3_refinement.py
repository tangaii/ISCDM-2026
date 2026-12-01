"""Train G3-A as a 3D residual refinement of a fixed G1 sCTA generator."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from experiment import CACHE, RUNS, dev_cases, read_json, save_checkpoint, sha256, write_json
from g3_refinement import PATCH, ResidualRefiner


LOW, HIGH = -1024.0, 3000.0


class RefinementPatches(Dataset):
    def __init__(self, cases: dict, ids: list[str], seed: int, patches_per_case: int, augment: bool):
        self.cases = cases
        self.ids = ids
        self.seed = seed
        self.epoch = 0
        self.augment = augment
        self.items = []
        self.arrays = {}
        rng = np.random.default_rng(seed)
        cache_metadata = read_json(CACHE / "E07_G1_madunet_full_v2/metadata.json")
        for case_id in ids:
            paths = [CACHE / "madunet_1p5" / modality / f"{case_id}.npy"
                     for modality in ("plain", "enhance")]
            first_stage_path = CACHE / "E07_G1_madunet_full_v2/plain" / f"{case_id}.npy"
            metadata_path = first_stage_path.with_suffix(".json")
            if not metadata_path.is_file():
                raise FileNotFoundError(f"missing G3 per-case cache metadata for {case_id}")
            case_metadata = read_json(metadata_path)
            signature = case_metadata.get("signature", {})
            if (signature.get("plain_sha256") != cases[case_id]["plain"]["sha256"]
                    or signature.get("source_cache_sha256") != sha256(paths[0])
                    or signature.get("generator_sha256") != cache_metadata["generator_sha256"]
                    or signature.get("preprocessing_sha256") != cache_metadata["preprocessing_sha256"]
                    or case_metadata.get("cache_sha256") != sha256(first_stage_path)):
                raise RuntimeError(f"G3 cache provenance mismatch for {case_id}")
            paths.insert(1, first_stage_path)
            arrays = tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in paths)
            if len({array.shape for array in arrays}) != 1:
                raise ValueError(f"G3 cache shape mismatch for {case_id}")
            self.arrays[case_id] = arrays
            shape = np.asarray(arrays[0].shape)
            for _ in range(patches_per_case):
                maximum = np.maximum(shape - np.asarray(PATCH), 0)
                start = tuple(int(rng.integers(0, int(limit) + 1)) for limit in maximum)
                self.items.append((case_id, start))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        case_id, start = self.items[index]
        arrays = self.arrays[case_id]
        patches = []
        for array in arrays:
            patch = np.asarray(array[tuple(slice(s, s + size) for s, size in zip(start, PATCH))],
                               dtype=np.float32)
            padding = [(0, max(0, size - length)) for length, size in zip(patch.shape, PATCH)]
            if any(right for _, right in padding):
                patch = np.pad(patch, padding, mode="edge")
            patches.append(torch.from_numpy(np.ascontiguousarray(patch)))

        ncct, first_stage, target = patches
        if self.augment:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + index)
            if rng.random() < 0.5:
                ncct, first_stage, target = (value.flip(-1) for value in (ncct, first_stage, target))
            if rng.random() < 0.5:
                ncct, first_stage, target = (value.flip(-2) for value in (ncct, first_stage, target))
        return ncct[None], first_stage[None], target[None]


def losses(prediction: torch.Tensor, target: torch.Tensor):
    xy_edge = (F.l1_loss(torch.diff(prediction, dim=3), torch.diff(target, dim=3))
               + F.l1_loss(torch.diff(prediction, dim=4), torch.diff(target, dim=4))) * 0.5
    z_gradient = F.l1_loss(torch.diff(prediction, dim=2), torch.diff(target, dim=2))
    image = F.l1_loss(prediction, target)
    return image + 0.1 * xy_edge + 0.1 * z_gradient, image, xy_edge, z_gradient


def run(args: argparse.Namespace) -> None:
    cases = dev_cases()
    train_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "train")
    val_ids = sorted(case_id for case_id, row in cases.items() if row["split"] == "val")
    if (len(train_ids), len(val_ids)) != (158, 40):
        raise RuntimeError(f"expected train158/val40, received {len(train_ids)}/{len(val_ids)}")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    cache = CACHE / "E07_G1_madunet_full_v2"
    cache_metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if cache_metadata.get("status") != "COMPLETE" or cache_metadata.get("test_used") is not False:
        raise RuntimeError("G3 requires a complete train/val-only first-stage cache")
    generator_sha = cache_metadata["generator_sha256"]
    train_data = RefinementPatches(cases, train_ids, args.seed, args.patches_per_case, True)
    val_data = RefinementPatches(cases, val_ids, args.seed + 1000, 1, False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda",
                              generator=generator, persistent_workers=False)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda",
                            persistent_workers=args.workers > 0)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    model = ResidualRefiner().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    config = {
        "status": "RUNNING", "method": "G3-A 3D residual sCTA refinement",
        "source_idea": "2S-CEDiff-inspired two-stage structure refinement; original paper code not claimed",
        "generator_sha256": generator_sha, "generator_cache_metadata_sha256": sha256(cache / "metadata.json"),
        "train_n": len(train_ids), "val_n": len(val_ids), "patch_size_dhw": list(PATCH),
        "patches_per_case": args.patches_per_case, "epochs": args.epochs,
        "seed": args.seed, "device": args.device,
        "input": "NCCT plus fixed G1 sCTA, both normalized HU [-1024,3000]",
        "loss": "full L1 + 0.1 XY gradient L1 + 0.1 Z-gradient L1",
        "mask": "none; no reliable voxel-level aorta mask available",
        "test_used": False,
    }
    write_json(output / "config.json", config)
    best_val = float("inf")
    best_path = output / "refiner_best.pt"
    latest_path = output / "latest.pt"
    history = []
    start_epoch = 1
    if latest_path.is_file():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        saved_config = saved.get("config", {})
        for key in ("method", "generator_sha256", "train_n", "val_n", "patch_size_dhw",
                    "patches_per_case", "seed", "loss"):
            if saved_config.get(key) != config.get(key):
                raise ValueError(f"refusing G3 resume with a changed {key}")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        history = saved.get("history", [])
        start_epoch = int(saved["epoch"]) + 1
        if best_path.is_file():
            best_state = torch.load(best_path, map_location="cpu", weights_only=False)
            best_val = min(record["val_patch_l1"] for record in best_state.get("history", []))
        config["resumed_from_epoch"] = int(saved["epoch"])
        write_json(output / "config.json", config)
    started = time.monotonic()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for epoch in range(start_epoch, args.epochs + 1):
        train_data.epoch = epoch
        model.train()
        train_values = []
        for ncct, base, target in train_loader:
            ncct, base, target = (value.to(device, non_blocking=True) for value in (ncct, base, target))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                prediction = model(ncct, base)
                total, image, xy_edge, z_gradient = losses(prediction.float(), target)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_values.append([float(total.detach()), float(image.detach()),
                                 float(xy_edge.detach()), float(z_gradient.detach())])

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for ncct, base, target in val_loader:
                ncct, base, target = (value.to(device, non_blocking=True) for value in (ncct, base, target))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    prediction = model(ncct, base)
                val_losses.append(float(F.l1_loss(prediction.float(), target).cpu()))

        record = {
            "epoch": epoch, "train_loss": np.mean(train_values, axis=0).tolist(),
            "val_patch_l1": float(np.mean(val_losses)),
            "seconds": time.monotonic() - started,
            "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
        }
        history.append(record)
        state = {"model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                 "optimizer": optimizer.state_dict(), "epoch": epoch, "config": config,
                 "history": history}
        save_checkpoint(latest_path, state)
        if record["val_patch_l1"] < best_val:
            best_val = record["val_patch_l1"]
            save_checkpoint(best_path, state)
            write_json(output / "best_checkpoint.json", {"epoch": epoch, "sha256": sha256(best_path)})
        with (output / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    config.update({"status": "COMPLETE", "completed_epochs": args.epochs,
                  "training_seconds": time.monotonic() - started,
                  "best_checkpoint_sha256": sha256(best_path),
                  "latest_checkpoint_sha256": sha256(latest_path)})
    write_json(output / "training.json", config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patches-per-case", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=703)
    parser.add_argument("--output-dir", type=Path, default=RUNS / "G3_aorta_3d_refinement/G3-A")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
