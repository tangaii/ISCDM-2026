"""Train the official 3D-mADUNet architecture on the recovery NCCT/CTA pairs.

The data adapter keeps the authors' 96^3 patch GAN setup while using the
project's canonical RAS/HU arrays.  It records the exact source fingerprints,
does not read the test split, and keeps full checkpoints outside GitHub.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom
from torch.utils.data import Dataset, DataLoader

from experiment import CACHE, ROOT, RUNS, dev_cases, read_json, sha256, write_json
from prepare import native

VENDOR = Path(__file__).resolve().parents[1] / "vendor/3D-mADUNet"
import sys
sys.path.insert(0, str(VENDOR))
PATCH = (96, 96, 96)
LOW, HIGH = -1024.0, 3000.0
TARGET_SPACING = 1.5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cache_path(case_id: str, modality: str) -> Path:
    return CACHE / "madunet_1p5" / modality / f"{case_id}.npy"


def make_cache(case_id: str, modality: str, row: dict) -> np.ndarray:
    path = cache_path(case_id, modality)
    meta = path.with_suffix(".json")
    source = row[modality]
    fingerprint = {
        "source_sha256": source["sha256"],
        "spacing_xyz": source["canonical_spacing_mm"],
        "target_spacing_mm": TARGET_SPACING,
        "layout": "canonical RAS stored DHW",
        "dtype": "float16 normalized [0,1]",
        "code_sha256": sha256(Path(__file__).resolve()),
    }
    if path.exists() and meta.exists() and read_json(meta) == fingerprint:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    source_array = np.asarray(native(case_id, modality), dtype=np.float32)
    spacing_xyz = np.asarray(source["canonical_spacing_mm"], dtype=np.float32)
    factors_dhw = [float(spacing_xyz[2] / TARGET_SPACING),
                   float(spacing_xyz[1] / TARGET_SPACING),
                   float(spacing_xyz[0] / TARGET_SPACING)]
    resampled = zoom(source_array, factors_dhw, order=1, mode="nearest", prefilter=False)
    normalized = np.clip(resampled, LOW, HIGH)
    normalized = ((normalized - LOW) / (HIGH - LOW)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.save(stream, normalized, allow_pickle=False)
    os.replace(tmp, path)
    meta.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def prepare_cache(cases: dict) -> dict:
    manifest = {"status": "RUNNING", "target_spacing_mm": TARGET_SPACING,
                "case_n": len(cases), "cases": {}}
    for index, (case_id, row) in enumerate(sorted(cases.items()), 1):
        plain = make_cache(case_id, "plain", row)
        target = make_cache(case_id, "enhance", row)
        if plain.shape != target.shape or not np.isfinite(plain).all() or not np.isfinite(target).all():
            raise ValueError(f"invalid 1.5mm cache for {case_id}")
        manifest["cases"][case_id] = {"shape_dhw": list(plain.shape),
                                        "plain_sha256": row["plain"]["sha256"],
                                        "enhance_sha256": row["enhance"]["sha256"]}
        if index % 20 == 0 or index == len(cases):
            print(f"cache {index}/{len(cases)}", flush=True)
    manifest["status"] = "COMPLETE"
    manifest_path = CACHE / "madunet_1p5" / "manifest.json"
    write_json(manifest_path, manifest)
    return manifest


def random_patch(array: np.ndarray, start: tuple[int, int, int], patch=PATCH) -> np.ndarray:
    slices = tuple(slice(s, s + p) for s, p in zip(start, patch))
    patch_array = np.asarray(array[slices], dtype=np.float32)
    pad = [(0, max(0, p - n)) for p, n in zip(patch, patch_array.shape)]
    if any(right for _, right in pad):
        patch_array = np.pad(patch_array, pad, mode="edge")
    return patch_array


class PairedPatchDataset(Dataset):
    def __init__(self, cases: dict, ids: list[str], patches_per_case: int, seed: int):
        self.items = []
        self.arrays = {}
        rng = np.random.default_rng(seed)
        for case_id in ids:
            plain = np.load(cache_path(case_id, "plain"), mmap_mode="r", allow_pickle=False)
            target = np.load(cache_path(case_id, "enhance"), mmap_mode="r", allow_pickle=False)
            self.arrays[case_id] = (plain, target)
            shape = np.asarray(plain.shape)
            for _ in range(patches_per_case):
                max_start = np.maximum(shape - np.asarray(PATCH), 0)
                start = tuple(int(rng.integers(0, int(limit) + 1)) for limit in max_start)
                self.items.append((case_id, start))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        case_id, start = self.items[index]
        plain, target = self.arrays[case_id]
        source = random_patch(plain, start)
        target = random_patch(target, start)
        if np.random.random() < 0.5:
            source, target = source[:, :, ::-1], target[:, :, ::-1]
        if np.random.random() < 0.5:
            source, target = source[:, ::-1, :], target[:, ::-1, :]
        return {"source": torch.from_numpy(np.ascontiguousarray(source)),
                "target": torch.from_numpy(np.ascontiguousarray(target))}


def make_networks(device):
    from codes.model import AttentionDenseUNet, SimpleUNet
    activation = ("leakyrelu", {"negative_slope": 0.2, "inplace": True})
    kwargs = {"spatial_dims": 3, "in_channels": 1, "out_channels": 1,
              "deep_supervision": True, "multires_input": True,
              "act": activation, "upsample_mode": "nearest",
              "downsample_mode": "nearest", "last_pixelshuffle": False}
    generator = AttentionDenseUNet(base_channels=16, **kwargs).to(device)
    discriminator = SimpleUNet(base_channels=8, **kwargs).to(device)
    return generator, discriminator


def make_perception_loss(device):
    """Use the official ImageNet VGG19 feature loss when its weights are cached."""
    weight_file = Path(torch.hub.get_dir()) / "checkpoints/vgg19-dcbb9e9d.pth"
    if not weight_file.exists():
        return None
    from torchvision.models import vgg19
    from torchvision.models.feature_extraction import create_feature_extractor
    from codes.loss.generator_loss import PerceptionLoss3D

    backbone = vgg19(weights=None)
    backbone.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=True), strict=True)
    extractor = create_feature_extractor(backbone, {"features.35": "features_35"}).to(device)
    return PerceptionLoss3D(extractor, channel_dim=3, separate_channel=True, base_weight=1.0).to(device)


def as_levels(output):
    return output if isinstance(output, dict) else {"level_0": output}


def patch_loss(generator_output, discriminator_fake, target, discriminator_real):
    output = as_levels(generator_output)
    target_levels = {"level_0": target}
    pixel = 0.0
    for level, value in output.items():
        target_level = target if level == "level_0" else F.interpolate(target, size=value.shape[2:], mode="nearest")
        pixel = pixel + F.l1_loss(value, target_level)
    adv = 0.0
    for level, fake in as_levels(discriminator_fake).items():
        real = as_levels(discriminator_real)[level].detach()
        adv = adv + 0.5 * (F.binary_cross_entropy_with_logits(real - fake.detach().mean(), torch.zeros_like(real))
                           + F.binary_cross_entropy_with_logits(fake - real.detach().mean(), torch.ones_like(fake)))
    return pixel, adv


def discriminator_loss(fake, real):
    total = 0.0
    for level, fake_value in as_levels(fake).items():
        real_value = as_levels(real)[level]
        total = total + 0.5 * (F.binary_cross_entropy_with_logits(real_value - fake_value.detach().mean(), torch.ones_like(real_value))
                               + F.binary_cross_entropy_with_logits(fake_value - real_value.detach().mean(), torch.zeros_like(fake_value)))
    return total


def train(args):
    cases = dev_cases()
    train_ids = [case_id for case_id, row in cases.items() if row["split"] == "train"]
    val_ids = [case_id for case_id, row in cases.items() if row["split"] == "val"]
    prepare_cache(cases)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    seed_everything(args.seed)
    output = RUNS / args.output_name
    output.mkdir(parents=True, exist_ok=True)
    generator, discriminator = make_networks(device)
    perception_loss = make_perception_loss(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.9, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.999))
    loader = DataLoader(PairedPatchDataset(cases, train_ids, args.patches_per_case, args.seed),
                        batch_size=1, shuffle=True, num_workers=args.workers, pin_memory=True)
    amp = torch.cuda.is_bf16_supported()
    log = {"status": "RUNNING", "method": "official 3D-mADUNet WACV2025 architecture",
           "source_commit": "7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a", "train_n": len(train_ids),
           "val_n": len(val_ids), "patch_size": list(PATCH), "patches_per_case": args.patches_per_case,
           "epochs": args.epochs, "seed": args.seed, "device": args.device, "amp": "bf16" if amp else "off",
           "perception_loss": "WACV2025 official 3-plane VGG19 feature loss" if perception_loss else
                              "not used because official ImageNet VGG19 weights were unavailable; pixel+relativistic GAN losses retained",
           "trainer_script_sha256": sha256(Path(__file__).resolve()),
           "history": []}
    write_json(output / "training.json", log)
    latest_path = output / "latest.pt"
    start_epoch = 1
    if latest_path.exists():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        saved_config = saved.get("config", {})
        if (saved_config.get("method") != log["method"] or saved_config.get("train_n") != len(train_ids)
                or saved_config.get("val_n") != len(val_ids) or saved_config.get("patch_size") != list(PATCH)
                or saved_config.get("patches_per_case") != args.patches_per_case
                or saved_config.get("seed") != args.seed):
            raise ValueError("refusing to resume G1 checkpoint with a different training protocol")
        generator.load_state_dict(saved["generator"], strict=True)
        discriminator.load_state_dict(saved["discriminator"], strict=True)
        optimizer_g.load_state_dict(saved["optimizer_g"])
        optimizer_d.load_state_dict(saved["optimizer_d"])
        log["history"] = saved_config.get("history", [])
        start_epoch = int(saved["epoch"]) + 1
        log["resumed_from_epoch"] = int(saved["epoch"])
        log["rng_resume"] = "reseeded for continued training; previous RNG state was not saved"
    for epoch in range(start_epoch, args.epochs + 1):
        generator.train(); discriminator.train()
        sums = np.zeros(4, dtype=np.float64)
        started = time.monotonic()
        for batch in loader:
            source = batch["source"].to(device, dtype=torch.float32, non_blocking=True).unsqueeze(1)
            target = batch["target"].to(device, dtype=torch.float32, non_blocking=True).unsqueeze(1)
            optimizer_d.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                fake = generator(source)
                fake_detached = {key: value.detach() for key, value in as_levels(fake).items()}
                real_d = discriminator(target)
                fake_d = discriminator(fake_detached["level_0"])
                d_loss = discriminator_loss(fake_d, real_d)
            d_loss.backward(); optimizer_d.step()
            optimizer_g.zero_grad(set_to_none=True)
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                fake = generator(source)
                fake_d_for_g = discriminator(fake["level_0"])
                real_d_for_g = discriminator(target)
                pixel, adv = patch_loss(fake, fake_d_for_g, target, real_d_for_g)
                perceptual = perception_loss(fake, target) if perception_loss else torch.zeros((), device=device)
                g_loss = pixel + perceptual + 1e-4 * adv
            g_loss.backward(); optimizer_g.step()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)
            sums += [float(g_loss.detach()), float(d_loss.detach()), float(pixel.detach()), float(adv.detach())]
        count = len(loader)
        record = {"epoch": epoch, "g_loss": sums[0] / count, "d_loss": sums[1] / count,
                  "pixel_l1": sums[2] / count, "adv": sums[3] / count,
                  "seconds": time.monotonic() - started,
                  "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        log["history"].append(record)
        log["completed_epochs"] = epoch
        write_json(output / "training.json", log)
        state = {"generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                 "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict(),
                 "epoch": epoch, "config": log}
        tmp = latest_path.with_name(f".{latest_path.name}.{os.getpid()}.tmp")
        torch.save(state, tmp)
        os.replace(tmp, latest_path)
        print(json.dumps(record), flush=True)
    log["status"] = "COMPLETE"
    log["checkpoint"] = str(latest_path)
    log["checkpoint_sha256"] = sha256(latest_path)
    write_json(output / "training.json", log)
    final_generator = {"generator": generator.state_dict(), "epoch": args.epochs, "config": log}
    final_path = output / "generator_final.pt"
    tmp = final_path.with_name(f".{final_path.name}.{os.getpid()}.tmp")
    torch.save(final_generator, tmp)
    os.replace(tmp, final_path)
    log["generator_checkpoint"] = str(final_path)
    log["generator_sha256"] = sha256(final_path)
    write_json(output / "training.json", log)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patches-per-case", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--output-name", default="G1_3d_madunet")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
