#!/usr/bin/env python3
"""Train the official 3D-mADUNet architecture with bounded case-wise I/O."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, zoom


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
VENDOR = EXP / "vendor/3D-mADUNet"
CACHE = EXP / "runs/G2_madunet/cache"
OUTPUT = EXP / "runs/G2_madunet/training"
ROI_CACHE = EXP / "runs/G0_recovery/aorta_roi_cache"
EXCLUDED = {"CT202202080242", "CT202208040959"}
TARGET_SPACING_MM = 2.0
HU_MIN, HU_MAX = -1000.0, 3000.0
SEED = 0
STOP_REQUESTED = False


def request_safe_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return sha256(path)


def selected_ids(split: str) -> list[str]:
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in EXCLUDED)


def source_paths(split: str, case_id: str) -> tuple[Path, Path]:
    root = PROJECT / "训练验证" / split
    return (root / "plain" / f"{case_id}_plain_0000.nii.gz",
            root / "enhance" / f"{case_id}_enhance.nii.gz")


def advise_drop_file_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def output_shape_at_spacing(shape_xyz: tuple[int, ...], spacing_xyz: tuple[float, ...]) -> tuple[int, ...]:
    shape = np.asarray(shape_xyz, dtype=np.float64)
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    return tuple(int(value) for value in np.maximum(
        1, np.rint((shape - 1) * spacing / TARGET_SPACING_MM).astype(np.int64) + 1))


def resample_volume(volume: np.ndarray, output_shape_xyz: tuple[int, ...]) -> np.ndarray:
    factors = tuple(target / current for target, current in zip(output_shape_xyz, volume.shape))
    sigma = tuple(max(0.0, (1.0 / factor - 1.0) / 2.0) for factor in factors)
    if any(value > 0 for value in sigma):
        gaussian_filter(volume, sigma=sigma, mode="nearest", output=volume)
    sampled = zoom(volume, factors, order=1, mode="nearest", prefilter=False).astype(np.float32, copy=False)
    if sampled.shape != output_shape_xyz:
        target = np.zeros(output_shape_xyz, dtype=np.float32)
        common = tuple(slice(0, min(a, b)) for a, b in zip(sampled.shape, output_shape_xyz))
        target[common] = sampled[common]
        sampled = target
    return sampled


def cache_signature(split: str, case_id: str, source_path: Path, target_path: Path) -> dict:
    return {
        "preprocess_version": "madunet_2mm_antialias_ras_v2",
        "split": split,
        "case_id": case_id,
        "source_sha256": sha256(source_path),
        "target_sha256": sha256(target_path),
        "preprocess_code_sha256": sha256(Path(__file__)),
        "target_spacing_mm": TARGET_SPACING_MM,
        "ras_orientation": True,
        "pair_alignment": "enhance resampled to NCCT grid if shape or affine differs",
        "hu_clip": [HU_MIN, HU_MAX],
        "normalization": "(HU - HU_MIN) / (HU_MAX - HU_MIN)",
        "cache_layout": "float32 [modality,z,y,x], modality 0=NCCT 1=CTA",
    }


def prepare_case(split: str, case_id: str) -> dict:
    source_path, target_path = source_paths(split, case_id)
    output = CACHE / split / f"{case_id}.npy"
    metadata_path = output.with_suffix(".json")
    signature = cache_signature(split, case_id, source_path, target_path)
    if output.is_file() and metadata_path.is_file():
        try:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved.get("signature") == signature and saved.get("cache_sha256") == sha256(output):
                return {"status": "SKIPPED_VALID", "case_id": case_id}
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    source_original = nib.load(str(source_path), mmap=True)
    source = nib.as_closest_canonical(source_original)
    target_original = nib.load(str(target_path), mmap=True)
    target = nib.as_closest_canonical(target_original)
    if target.shape != source.shape or not np.allclose(target.affine, source.affine, atol=1e-4):
        from nibabel.processing import resample_from_to
        target = resample_from_to(target, (source.shape, source.affine), order=1)
    spacing_xyz = tuple(float(value) for value in source.header.get_zooms()[:3])
    output_shape_xyz = output_shape_at_spacing(source.shape, spacing_xyz)
    output_spacing_xyz = tuple(
        float((source_size - 1) * spacing / (target_size - 1))
        if source_size > 1 and target_size > 1 else float(spacing)
        for source_size, spacing, target_size in zip(source.shape, spacing_xyz, output_shape_xyz)
    )
    output_affine = source.affine.copy()
    directions = source.affine[:3, :3] / np.asarray(spacing_xyz)[None, :]
    output_affine[:3, :3] = directions * np.asarray(output_spacing_xyz)[None, :]
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.npy")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                      shape=(2, *output_shape_xyz[::-1]))
    for modality_index, image in enumerate((source, target)):
        volume = image.get_fdata(dtype=np.float32, caching="unchanged")
        volume = np.asarray(volume, dtype=np.float32)
        np.clip(volume, HU_MIN, HU_MAX, out=volume)
        volume -= HU_MIN
        volume /= HU_MAX - HU_MIN
        sampled = resample_volume(volume, output_shape_xyz)
        cache[modality_index] = np.ascontiguousarray(sampled.transpose(2, 1, 0))
        del volume, sampled
    cache.flush()
    del cache
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, output)
    record = {
        "status": "COMPLETE", "signature": signature,
        "source_shape_xyz": [int(value) for value in source.shape], "source_spacing_mm": spacing_xyz,
        "source_affine_ras": source.affine.tolist(),
        "resampled_spacing_mm": output_spacing_xyz, "resampled_affine_ras": output_affine.tolist(),
        "output_shape_dhw": list(output_shape_xyz[::-1]),
        "source_path": str(source_path.relative_to(PROJECT)),
        "target_path": str(target_path.relative_to(PROJECT)),
        "cache_path": str(output.relative_to(EXP)), "cache_sha256": sha256(output),
        "cache_bytes": output.stat().st_size,
    }
    atomic_json(metadata_path, record)
    advise_drop_file_cache(source_path)
    advise_drop_file_cache(target_path)
    del source, target, source_original, target_original
    return {"status": "COMPLETE", "case_id": case_id, "cache_bytes": record["cache_bytes"]}


def prepare_split(split: str) -> bool:
    case_ids = selected_ids(split)
    rows = []
    for index, case_id in enumerate(case_ids, start=1):
        result = prepare_case(split, case_id)
        rows.append(result)
        if index % 10 == 0 or index == len(case_ids):
            print(f"cache {split} {index}/{len(case_ids)} {case_id} {result['status']}", flush=True)
        if STOP_REQUESTED:
            atomic_json(CACHE / split / "partial.json", {
                "status": "RESOURCE_GUARD_STOPPED", "split": split,
                "completed_cases": len(rows), "requested_cases": len(case_ids),
                "last_case": case_id, "preprocess_code_sha256": sha256(Path(__file__)),
            })
            return False
    manifest = {
        "status": "COMPLETE", "split": split, "patients": len(case_ids),
        "cases": [{"case_id": case_id, "cache_sha256": sha256(CACHE / split / f"{case_id}.npy")}
                  for case_id in case_ids],
        "preprocess_code_sha256": sha256(Path(__file__)),
        "target_spacing_mm": TARGET_SPACING_MM,
        "cache_bytes": sum((CACHE / split / f"{case_id}.npy").stat().st_size for case_id in case_ids),
    }
    atomic_json(CACHE / split / "complete.json", manifest)
    return True


def patch_from_cache(cache: np.ndarray, rng: np.random.Generator,
                     patch_shape: tuple[int, int, int], center: tuple[int, int, int] | None = None):
    _, depth, height, width = cache.shape
    spatial_shape = (depth, height, width)
    if center is None:
        center = tuple(int(rng.integers(0, size)) for size in spatial_shape)
        for _ in range(64):
            candidate = tuple(int(rng.integers(0, size)) for size in spatial_shape)
            if float(cache[(0, *candidate)]) > 0.05:
                center = candidate
                break
    starts = tuple(max(0, min(size - patch, c - patch // 2))
                   for size, patch, c in zip(spatial_shape, patch_shape, center))
    ends = tuple(min(size, start + patch) for size, start, patch in zip(spatial_shape, starts, patch_shape))
    spatial_slices = tuple(slice(start, end) for start, end in zip(starts, ends))
    source = np.array(cache[(0, *spatial_slices)], dtype=np.float32, copy=True)
    target = np.array(cache[(1, *spatial_slices)], dtype=np.float32, copy=True)
    pad = tuple((0, max(0, patch - size)) for patch, size in zip(patch_shape, source.shape))
    if any(right for _, right in pad):
        source = np.pad(source, pad, mode="constant", constant_values=0.0)
        target = np.pad(target, pad, mode="constant", constant_values=0.0)
    return source, target


def build_models(device: torch.device):
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from codes.model import build_network
    generator = build_network({
        "type": "attentiondenseunet",
        "params": {"spatial_dims": 3, "in_channels": 1, "out_channels": 1,
                   "base_channels": 16, "deep_supervision": True, "multires_input": True,
                   "act": ["leakyrelu", {"negative_slope": 0.2, "inplace": True}],
                   "upsample_mode": "nearest", "downsample_mode": "nearest",
                   "last_pixelshuffle": False},
    }).to(device)
    discriminator = build_network({
        "type": "simpleunet",
        "params": {"spatial_dims": 3, "in_channels": 1, "out_channels": 1,
                   "base_channels": 8, "deep_supervision": True, "multires_input": True,
                   "act": ["leakyrelu", {"negative_slope": 0.2, "inplace": True}],
                   "upsample_mode": "nearest", "downsample_mode": "nearest"},
    }).to(device)
    return generator, discriminator


def build_losses():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from codes.loss.generator_loss import AdvLoss, BCEAdvLoss, GeneratorLoss, PixelLoss
    from codes.loss.discriminator_loss import BCEDiscLoss, DiscriminatorLoss
    level_weights = {"level_0": 1.0, "level_1": 1.0, "level_2": 1.0, "level_3": 1.0}
    generator_loss = GeneratorLoss(
        pixel_loss_fn=PixelLoss("l1", weight=level_weights),
        perception_loss_fn=None,
        adv_loss_fn=AdvLoss(BCEAdvLoss(relativistic=True, weight=level_weights)),
        weight={"pixel": 1.0, "adv": 1e-4},
    )
    discriminator_loss = DiscriminatorLoss(BCEDiscLoss(relativistic=True, weight=level_weights))
    return generator_loss, discriminator_loss


def clipped_outputs(output: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.clamp(0.0, 1.0) for name, value in output.items()}


@torch.inference_mode()
def validation_roi_metrics(generator, case_ids: list[str], patch_shape: tuple[int, int, int],
                           device: torch.device) -> dict[str, float]:
    from metrics_chunked import generation_metrics_roi_chunked
    from monai.inferers import sliding_window_inference

    generator.eval()
    rows = []
    for case_index, case_id in enumerate(case_ids, 1):
        if STOP_REQUESTED:
            break
        cache = np.load(CACHE / "val" / f"{case_id}.npy", mmap_mode="r", allow_pickle=False)
        roi = np.load(ROI_CACHE / "val" / f"{case_id}.npy", mmap_mode="r", allow_pickle=False)
        source = np.asarray(cache[0], dtype=np.float32)
        target = np.asarray(cache[1], dtype=np.float32)
        source_tensor = torch.from_numpy(np.ascontiguousarray(source))[None, None].to(device)
        prediction = sliding_window_inference(
            inputs=source_tensor,
            roi_size=patch_shape,
            sw_batch_size=1,
            predictor=lambda x: clipped_outputs(generator(x))["level_0"],
            overlap=0.25,
            mode="gaussian",
            sigma_scale=0.125,
            progress=False,
        )[0, 0].float().cpu().numpy()
        prediction_np = np.asarray(prediction, dtype=np.float32)
        prediction_hu = prediction_np * (HU_MAX - HU_MIN) + HU_MIN
        target_hu = target * (HU_MAX - HU_MIN) + HU_MIN
        rows.append(generation_metrics_roi_chunked(target_hu, prediction_hu, roi))
        atomic_json(OUTPUT / "progress.json", {
            "epoch_or_step": f"validation_roi_case={case_index}/{len(case_ids)}:{case_id}",
            "checkpoint_path": str(OUTPUT / "latest.pt"),
        })
        del cache, roi, source, target, source_tensor, prediction, prediction_np
        del prediction_hu, target_hu
    generator.train()
    if STOP_REQUESTED or len(rows) != len(case_ids):
        return None
    return {key: float(np.mean([row[key] for row in rows]))
            for key in ("roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d")}


def save_checkpoint(path: Path, state: dict) -> str:
    return atomic_torch_save(path, state)


def train(args: argparse.Namespace) -> int:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    patch_shape = tuple(args.patch_dhw)
    if len(patch_shape) != 3 or any(size % 8 for size in patch_shape):
        raise ValueError("3D-mADUNet patch dimensions must be three multiples of 8")
    train_ids, val_ids = selected_ids("train"), selected_ids("val")
    if not (CACHE / "train/complete.json").is_file() or not (CACHE / "val/complete.json").is_file():
        raise FileNotFoundError("run --prepare-only for train and val before training")
    roi_manifest = ROI_CACHE / "val_summary.json"
    roi_ready = roi_manifest.is_file()
    if not roi_ready and not args.defer_roi_validation:
        raise FileNotFoundError("build the fixed val40 aorta ROI cache before formal G2 training")
    if roi_ready and args.defer_roi_validation:
        raise ValueError("--defer-roi-validation is only valid until the fixed Val40 ROI cache exists")
    generator, discriminator = build_models(device)
    generator_loss, discriminator_loss = build_losses()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.9, 0.99))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.99))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    signature = {
        "source_commit": "7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a",
        "generator": "official AttentionDenseUNet spatial_dims=3 base_channels=16 deep_supervision multires_input",
        "discriminator": "official SimpleUNet spatial_dims=3 base_channels=8 deep_supervision multires_input",
        "losses": "official multiscale L1 and relativistic BCE adversarial; 2.5D VGG perceptual omitted because official weight hash validation failed",
        "train_split_manifest_sha256": sha256(CACHE / "train/complete.json"),
        "val_split_manifest_sha256": sha256(CACHE / "val/complete.json"),
        "evaluation_protocol": "reference_aorta_roi_patch_for_checkpoint_monitor; full_roi_metrics_post_epoch",
        "evaluation_protocol_config": str(EXP / "configs/official_evaluation_protocol.json"),
        "val_roi_manifest_sha256": sha256(roi_manifest) if roi_ready else None,
        "patch_dhw": list(patch_shape), "batch_size": 1, "patches_per_patient_per_epoch": 1,
        "effective_epoch_patients": len(train_ids),
        "target_spacing_mm": TARGET_SPACING_MM, "seed": SEED, "mixed_precision": "bfloat16" if use_bf16 else "float32",
        "num_workers": 0, "pin_memory": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / "config.json", {**signature, "training_budget_epochs": args.epochs,
                                           "validation_deferred": bool(args.defer_roi_validation)})
    latest, best = OUTPUT / "latest.pt", OUTPUT / "best.pt"
    progress_path = OUTPUT / "progress.json"
    log_path = OUTPUT / "epochs.jsonl"
    best_val, best_epoch, global_step = float("inf"), 0, 0
    start_epoch, start_position, saved_order = 1, 0, None
    rng = np.random.default_rng(SEED)
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        saved_signature = state.get("signature")
        saved_core = dict(saved_signature or {})
        current_core = dict(signature)
        saved_roi_hash = saved_core.pop("val_roi_manifest_sha256", None)
        current_roi_hash = current_core.pop("val_roi_manifest_sha256", None)
        saved_core.pop("epochs_requested", None)
        current_core.pop("epochs_requested", None)
        compatible_signature = saved_core == current_core and saved_roi_hash == current_roi_hash
        if saved_core == current_core and saved_roi_hash is None and current_roi_hash is not None:
            compatible_signature = True
        if not compatible_signature:
            raise ValueError("latest checkpoint signature does not match this training configuration")
        generator.load_state_dict(state["generator"], strict=True)
        discriminator.load_state_dict(state["discriminator"], strict=True)
        optimizer_g.load_state_dict(state["optimizer_g"])
        optimizer_d.load_state_dict(state["optimizer_d"])
        best_val, best_epoch = float(state["best_val_roi_mae_hu"]), int(state["best_epoch"])
        global_step = int(state["global_step"])
        start_epoch, start_position = int(state["epoch"]), int(state["patient_position"])
        saved_order = state["epoch_order"]
        rng.bit_generator.state = state["rng_numpy"]
        torch.set_rng_state(state["rng_torch"])
        if device.type == "cuda" and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        state["signature"] = signature
        # A first stage may train while the fixed reference masks are being
        # completed. On resume, score that saved model before taking another step.
        if roi_ready and best_val == float("inf"):
            initial_metrics = validation_roi_metrics(generator, val_ids, patch_shape, device)
            if initial_metrics is None:
                raise RuntimeError("initial Val40 ROI scoring was interrupted")
            best_val = initial_metrics["roi_mae_hu"]
            best_epoch = max(0, start_epoch - 1)
            state["signature"] = signature
            state["best_val_roi_mae_hu"] = best_val
            state["best_epoch"] = best_epoch
            save_checkpoint(best, state)
            save_checkpoint(latest, state)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"epoch": best_epoch, "global_step": global_step,
                                         **{f"val40_roi_{key}": value for key, value in initial_metrics.items()},
                                         "selected_on_resume": True}, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs + 1):
        order = saved_order if epoch == start_epoch and saved_order is not None else rng.permutation(len(train_ids)).tolist()
        position_begin = start_position if epoch == start_epoch else 0
        generator.train()
        discriminator.train()
        for position in range(position_begin, len(order)):
            case_id = train_ids[int(order[position])]
            cache_path = CACHE / "train" / f"{case_id}.npy"
            cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            source_patch, target_patch = patch_from_cache(cache, rng, patch_shape)
            del cache
            advise_drop_file_cache(cache_path)
            source = torch.from_numpy(source_patch)[None, None].to(device)
            target = torch.from_numpy(target_patch)[None, None].to(device)
            del source_patch, target_patch

            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                fake = clipped_outputs(generator(source))
                disc_fake = discriminator(fake["level_0"].detach())
                disc_real = discriminator(target)
                loss_d, loss_d_record = discriminator_loss({"disc_fake": disc_fake, "disc_real": disc_real})
            loss_d.backward()
            optimizer_d.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            optimizer_g.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                fake = clipped_outputs(generator(source))
                disc_fake_for_g = discriminator(fake["level_0"])
                disc_real_for_g = discriminator(target.detach())
                loss_g, loss_g_record = generator_loss({
                    "out": fake, "disc_fake": disc_fake_for_g, "disc_real": disc_real_for_g,
                }, target)
            loss_g.backward()
            optimizer_g.step()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)
            global_step += 1
            report_losses = global_step % max(args.checkpoint_steps, 25) == 0
            if report_losses:
                loss_d_value = float(loss_d.detach().cpu())
                loss_g_value = float(loss_g.detach().cpu())
            del source, target, fake, disc_fake, disc_real, disc_fake_for_g, disc_real_for_g
            del loss_d, loss_g, loss_d_record, loss_g_record

            next_position = position + 1
            if global_step % args.checkpoint_steps == 0 or STOP_REQUESTED:
                checkpoint = {
                    "signature": signature, "generator": generator.state_dict(),
                    "discriminator": discriminator.state_dict(),
                    "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict(),
                    "epoch": epoch, "patient_position": next_position, "epoch_order": order,
                    "global_step": global_step, "best_val_roi_mae_hu": best_val, "best_epoch": best_epoch,
                    "rng_numpy": rng.bit_generator.state, "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                }
                save_checkpoint(latest, checkpoint)
                atomic_json(progress_path, {
                    "epoch_or_step": f"epoch={epoch}/{args.epochs}; patient={next_position}/{len(order)}; step={global_step}",
                    "checkpoint_path": str(latest), "best_epoch": best_epoch,
                    "best_validation_roi_mae_hu": best_val if np.isfinite(best_val) else None,
                })
                if report_losses:
                    print(f"G2 epoch={epoch}/{args.epochs} patient={next_position}/{len(order)} step={global_step} "
                          f"D={loss_d_value:.4f} G={loss_g_value:.4f}", flush=True)
            if STOP_REQUESTED:
                break
        if STOP_REQUESTED:
            break
        val_metrics = None
        improved = False
        if not args.defer_roi_validation:
            val_metrics = validation_roi_metrics(generator, val_ids, patch_shape, device)
            if val_metrics is None:
                break
            val_mae = val_metrics["roi_mae_hu"]
            improved = val_mae < best_val
            if improved:
                best_val, best_epoch = val_mae, epoch
        checkpoint = {
            "signature": signature, "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict(),
            "epoch": epoch + 1, "patient_position": 0, "epoch_order": None,
            "global_step": global_step, "best_val_roi_mae_hu": best_val, "best_epoch": best_epoch,
            "rng_numpy": rng.bit_generator.state, "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        latest_hash = save_checkpoint(latest, checkpoint)
        if improved or (args.defer_roi_validation and not best.is_file()):
            best_hash = save_checkpoint(best, checkpoint)
        else:
            best_hash = sha256(best) if best.is_file() else None
        epoch_record = {"epoch": epoch, "global_step": global_step,
                        **({f"val40_roi_{key}": value for key, value in val_metrics.items()} if val_metrics else {}),
                        "validation_deferred": bool(args.defer_roi_validation),
                        "best_epoch": best_epoch, "best_checkpoint_sha256": best_hash,
                        "latest_checkpoint_sha256": latest_hash, "elapsed_seconds": time.monotonic() - started,
                        "ppu_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(epoch_record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(progress_path, {
            "epoch_or_step": f"epoch={epoch}/{args.epochs}; step={global_step}",
            "checkpoint_path": str(latest), "best_epoch": best_epoch,
            "best_validation_roi_mae_hu": best_val if np.isfinite(best_val) else None,
        })
        if val_metrics:
            print(f"G2 epoch={epoch}/{args.epochs} step={global_step} val_roi_MAE_HU={val_metrics['roi_mae_hu']:.4f} "
                  f"best_epoch={best_epoch}", flush=True)
        else:
            print(f"G2 epoch={epoch}/{args.epochs} step={global_step} "
                  "status=TRAINED_AWAITING_FIXED_VAL40_ROI", flush=True)
    status = "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else (
        "TRAINED_AWAITING_FIXED_VAL40_ROI" if args.defer_roi_validation else "COMPLETE")
    if best.is_file():
        best_hash = sha256(best)
    else:
        best_hash = None
    summary = {
        "status": status, "epochs_requested": args.epochs,
        "epochs_completed": min(args.epochs, int(json.loads((OUTPUT / "progress.json").read_text())
                                                   .get("epoch_or_step", "epoch=0").split(";")[0].split("=")[1].split("/")[0])),
        "global_step": global_step, "best_epoch": best_epoch, "best_checkpoint": str(best),
        "best_checkpoint_sha256": best_hash, "signature": signature,
        "elapsed_seconds": time.monotonic() - started,
        "ppu_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
    }
    atomic_json(OUTPUT / "training.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 75 if STOP_REQUESTED else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--split", choices=("train", "val"), action="append")
    parser.add_argument("--case-id")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patch-dhw", nargs=3, type=int, default=(64, 96, 96))
    parser.add_argument("--checkpoint-steps", type=int, default=25)
    parser.add_argument("--defer-roi-validation", action="store_true",
                        help="Train and checkpoint while fixed Val40 reference ROIs finish; no checkpoint selection is made")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    if args.prepare_only:
        if args.case_id:
            if not args.split or len(args.split) != 1:
                raise ValueError("--case-id requires exactly one --split")
            result = prepare_case(args.split[0], args.case_id)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return 0
        for split in args.split or ["train", "val"]:
            if not prepare_split(split):
                return 75
        return 0
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
