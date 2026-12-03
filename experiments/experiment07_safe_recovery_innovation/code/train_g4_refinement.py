#!/usr/bin/env python3
"""Train and select the G4 3D residual refiner from resumable disk caches."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from cohort import excluded_case_ids
from g4_refinement import AortaResidualRefiner, PATCH_DHW, refinement_losses, sample_patch


EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
G2_CACHE = EXP / "runs/G2_madunet/cache"
G4_CACHE = EXP / "runs/G4_aorta_refinement/coarse_cache"
ROI_CACHE = EXP / "runs/G0_recovery/aorta_roi_cache"
PRIOR_CACHE = EXP / "runs/G4_aorta_refinement/aorta_prior_cache"
G1_CHECKPOINT = EXP / "runs/G1_baseline/ctagan_official_continuation/best.pt"
OUTPUT_DEFAULT = EXP / "runs/G4_aorta_refinement/refiner_ctagan"
HU_MIN, HU_MAX = -1000.0, 3000.0
SEED = 703
STOP_REQUESTED = False
RESUMABLE_PREPATCH_TRAINING_CODE_SHA256 = "679139c40d6e91c3f336d498cd950a6b092a3b365dd04fe57b7b4c06049db283"


def request_safe_stop(_signal_number, _frame):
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
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(item) for item in value)
    return value


def atomic_checkpoint(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(to_cpu(payload), temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return sha256(path)


def selected_ids(split: str) -> list[str]:
    excluded = excluded_case_ids()
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return sorted(row["id"] for row in csv.DictReader(stream)
                      if row["split"] == split and row["id"] not in excluded)


def validate_inputs(roi_ready: bool, prior_cache_root: Path | None = None) -> tuple[list[str], list[str], dict]:
    train_ids, val_ids = selected_ids("train"), selected_ids("val")
    if (len(train_ids), len(val_ids)) != (158, 40):
        raise RuntimeError(f"expected train158/val40, found {len(train_ids)}/{len(val_ids)}")
    if not G1_CHECKPOINT.is_file():
        raise FileNotFoundError(G1_CHECKPOINT)
    expected_generator_sha = sha256(G1_CHECKPOINT)
    if prior_cache_root is not None:
        prior_manifest = prior_cache_root / "train" / "complete.json"
        if not prior_manifest.is_file():
            raise FileNotFoundError("NCCT aorta prior train cache is incomplete")
        saved_prior = json.loads(prior_manifest.read_text(encoding="utf-8"))
        expected_ids = set(train_ids)
        actual_ids = {row["case_id"] for row in saved_prior.get("cases", [])}
        if (saved_prior.get("status") != "COMPLETE" or actual_ids != expected_ids
                or saved_prior.get("reference_only") is not False):
            raise RuntimeError("NCCT aorta prior manifest does not match Train158")
        for row in saved_prior["cases"]:
            cache_path = prior_cache_root / "train" / f"{row['case_id']}.npy"
            metadata_path = prior_cache_root / "train" / f"{row['case_id']}.json"
            if (not cache_path.is_file() or sha256(cache_path) != row["cache_sha256"]
                    or not metadata_path.is_file()):
                raise RuntimeError("NCCT aorta prior cache hash validation failed")

    for split, case_ids in (("train", train_ids), ("val", val_ids)):
        g2_complete = G2_CACHE / split / "complete.json"
        g4_summary = G4_CACHE / split / "summary.json"
        if not g2_complete.is_file() or not g4_summary.is_file():
            raise FileNotFoundError(f"incomplete {split} cache manifest")
        if json.loads(g2_complete.read_text()).get("status") != "COMPLETE":
            raise RuntimeError(f"G2 {split} cache is not complete")
        if json.loads(g4_summary.read_text()).get("status") != "COMPLETE":
            raise RuntimeError(f"G4 {split} coarse cache is not complete")
        g2_manifest = json.loads(g2_complete.read_text())
        manifest_cases = {row["case_id"]: row["cache_sha256"] for row in g2_manifest.get("cases", [])}
        if split == "val":
            roi_summary_path = ROI_CACHE / "val_summary.json"
            if roi_ready:
                if not roi_summary_path.is_file():
                    raise FileNotFoundError("fixed Val40 reference ROI cache is not complete")
                roi_summary = json.loads(roi_summary_path.read_text())
                if roi_summary.get("status") != "COMPLETE" or set(roi_summary.get("cache_cases", [])) != set(val_ids):
                    raise RuntimeError("fixed Val40 ROI manifest does not contain the exact Val40 IDs")

        for case_id in case_ids:
            g2_path = G2_CACHE / split / f"{case_id}.npy"
            g2_meta_path = g2_path.with_suffix(".json")
            g4_path = G4_CACHE / split / f"{case_id}.npy"
            g4_meta_path = g4_path.with_suffix(".json")
            if not all(path.is_file() for path in (g2_path, g2_meta_path, g4_path, g4_meta_path)):
                raise FileNotFoundError(f"missing matched G2/G4 cache for {split}/{case_id}")
            g2_meta = json.loads(g2_meta_path.read_text())
            g4_meta = json.loads(g4_meta_path.read_text())
            if (g2_meta.get("status") != "COMPLETE" or g4_meta.get("status") != "COMPLETE"
                    or g4_meta.get("checkpoint_sha256") != expected_generator_sha
                    or g4_meta.get("mADUNet_cache_sha256") != g2_meta.get("cache_sha256")
                    or g2_meta.get("cache_sha256") != manifest_cases.get(case_id)
                    or g4_meta.get("normalization") != "clip HU to [-1000,3000], then (HU+1000)/4000"):
                raise RuntimeError(f"cache provenance or HU protocol mismatch for {split}/{case_id}")
            if (g2_path.stat().st_size != g2_meta.get("cache_bytes") or
                    g4_path.stat().st_size != g4_meta.get("output_bytes")):
                raise RuntimeError(f"cache file size mismatch for {split}/{case_id}")
            g2_array = np.load(g2_path, mmap_mode="r", allow_pickle=False)
            g4_array = np.load(g4_path, mmap_mode="r", allow_pickle=False)
            if (g2_array.ndim != 4 or g2_array.shape[0] != 2 or g4_array.ndim != 3
                    or g2_array.shape[1:] != g4_array.shape
                    or list(g4_array.shape) != g4_meta.get("output_shape_dhw")):
                raise RuntimeError(f"G2/G4 cache geometry mismatch for {split}/{case_id}")
            del g2_array, g4_array

    signature = {
        "method": "G4 3D enhancement residual refinement of fixed CTA-GAN coarse sCTA",
        "source_idea": "2S-CEDiff-inspired two-stage generation; no claim of direct paper reproduction",
        "model_code_sha256": sha256(Path(__file__).with_name("g4_refinement.py")),
        "training_code_sha256": sha256(Path(__file__)),
        "generator_checkpoint_sha256": expected_generator_sha,
        "g2_train_manifest_sha256": sha256(G2_CACHE / "train/complete.json"),
        "g2_val_manifest_sha256": sha256(G2_CACHE / "val/complete.json"),
        "g4_train_summary_sha256": sha256(G4_CACHE / "train/summary.json"),
        "g4_val_summary_sha256": sha256(G4_CACHE / "val/summary.json"),
        "val_reference_roi_manifest_sha256": sha256(ROI_CACHE / "val_summary.json") if roi_ready else None,
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "patch_dhw": list(PATCH_DHW),
        "batch_size": 1,
        "patches_per_patient_per_epoch": 1,
        "seed": SEED,
        "hu_clip": [HU_MIN, HU_MAX],
        "normalization": "(HU + 1000) / 4000",
        "model_input": "NCCT and matching G1 CTA-GAN coarse sCTA only",
        "target": "paired CTA on the shared G2 RAS 2 mm grid; training supervision only",
        "reference_roi_use": "Val40 fixed CTA-derived mask is used for checkpoint metrics only",
        "resampler_validation": "real_volume_result.json; PPU max difference 0.0106 HU, mean 0.000086 HU",
        "loss": "global L1 + enhancement-weighted L1 + Z-gradient and XY-gradient L1",
        "optimizer": "AdamW lr=2e-4 weight_decay=1e-4",
        "mixed_precision": "bfloat16 when supported",
        "num_workers": 0,
        "pin_memory": False,
    }
    if prior_cache_root is not None:
        prior_manifest = prior_cache_root / "train" / "complete.json"
        signature.update({
            "method": "G4-B NCCT-derived aorta-prior weighted 3D enhancement residual refinement",
            "training_prior_manifest_sha256": sha256(prior_manifest),
            "training_prior_source": "TotalSegmentator aorta proxy generated from NCCT",
            "training_prior_use": "patch sampling and aorta-plus-near-aorta weighted reconstruction loss",
            "official_true_false_lumen_labels": False,
            "loss": ("G4 global HU reconstruction, enhancement residual, physical Z/XY gradients, "
                     "plus NCCT-prior aortic region weighted reconstruction"),
            "model_inference_inputs": "NCCT and matched coarse CTA-GAN output; no reference CTA or labels",
        })
    return train_ids, val_ids, signature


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


def validate_roi_metrics(model: AortaResidualRefiner, val_ids: list[str], device: torch.device,
                         output: Path, checkpoint_path: Path, epoch: int) -> dict | None:
    from metrics_chunked import generation_metrics_roi_chunked

    from monai.inferers import sliding_window_inference

    model.eval()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rows = []
    for index, case_id in enumerate(val_ids, start=1):
        if STOP_REQUESTED:
            return None
        cache_path = G2_CACHE / "val" / f"{case_id}.npy"
        coarse_path = G4_CACHE / "val" / f"{case_id}.npy"
        roi_path = ROI_CACHE / "val" / f"{case_id}.npy"
        cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        coarse = np.load(coarse_path, mmap_mode="r", allow_pickle=False)
        roi = np.load(roi_path, mmap_mode="r", allow_pickle=False)
        inputs = np.stack((np.asarray(cache[0], dtype=np.float32),
                           np.asarray(coarse, dtype=np.float32)), axis=0)
        input_tensor = torch.from_numpy(np.ascontiguousarray(inputs))[None].to(device)

        def predictor(patch: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                return model(patch[:, 0:1], patch[:, 1:2])

        with torch.inference_mode():
            prediction = sliding_window_inference(
                input_tensor, roi_size=PATCH_DHW, sw_batch_size=1, predictor=predictor,
                overlap=0.25, mode="gaussian", sigma_scale=0.125, progress=False,
            )[0, 0].float().cpu().numpy()
        target_hu = np.asarray(cache[1], dtype=np.float32) * (HU_MAX - HU_MIN) + HU_MIN
        prediction_hu = prediction * (HU_MAX - HU_MIN) + HU_MIN
        metrics = generation_metrics_roi_chunked(target_hu, prediction_hu, roi)
        rows.append({"case_id": case_id, **metrics})
        with (output / "val_roi_cases.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"epoch": epoch, "case_id": case_id, **metrics},
                                    ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        atomic_json(output / "progress.json", {
            "epoch_or_step": f"validation_roi_case={index}/{len(val_ids)}:{case_id}",
            "checkpoint_path": str(checkpoint_path),
        })
        del cache, coarse, roi, inputs, input_tensor, prediction, target_hu, prediction_hu
        advise_drop_file_cache(cache_path)
        advise_drop_file_cache(coarse_path)
        advise_drop_file_cache(roi_path)
    model.train()
    if len(rows) != len(val_ids):
        return None
    summary = {key: float(np.mean([row[key] for row in rows])) for key in
               ("roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d")}
    summary["cases"] = len(rows)
    with (output / "val_roi_epochs.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return summary


def save_state(model, optimizer, signature, epoch, position, order, global_step,
               best_roi_mae, best_epoch, rng, path, evaluation=None) -> str:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "signature": signature,
        "epoch": epoch,
        "patient_position": position,
        "epoch_order": order,
        "global_step": global_step,
        "best_roi_mae_hu": best_roi_mae,
        "best_epoch": best_epoch,
        "evaluation": evaluation,
        "rng_numpy": rng.bit_generator.state,
        "rng_python": random.getstate(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return atomic_checkpoint(path, payload)


def train(args: argparse.Namespace) -> int:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM, request_safe_stop)
    signal.signal(signal.SIGINT, request_safe_stop)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    roi_summary_path = ROI_CACHE / "val_summary.json"
    roi_ready = False
    if roi_summary_path.is_file():
        roi_summary = json.loads(roi_summary_path.read_text())
        roi_ready = (roi_summary.get("status") == "COMPLETE" and
                     set(roi_summary.get("cache_cases", [])) == set(selected_ids("val")) and
                     all((ROI_CACHE / "val" / f"{case_id}.npy").is_file() for case_id in selected_ids("val")))
    if roi_ready == args.defer_roi_validation:
        raise RuntimeError("use --defer-roi-validation only while the fixed Val40 ROI cache is incomplete")
    prior_cache_root = args.aorta_prior_cache_root
    train_ids, val_ids, signature = validate_inputs(roi_ready, prior_cache_root)
    signature["learning_rate"] = args.learning_rate
    if args.initial_checkpoint:
        signature["initial_refiner_checkpoint_sha256"] = sha256(args.initial_checkpoint)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "config.json", {**signature, "epochs_requested_this_stage": args.epochs,
                                         "checkpoint_steps": args.checkpoint_steps})

    model = AortaResidualRefiner().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    latest_path = output / "latest.pt"
    best_path = output / "best.pt"
    rng = np.random.default_rng(SEED)
    best_roi_mae = float("inf")
    best_epoch = 0
    global_step = 0
    start_epoch = 1
    start_position = 0
    saved_order = None
    if latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        saved_signature = dict(state.get("signature") or {})
        current_signature = dict(signature)
        saved_training_code_hash = saved_signature.pop("training_code_sha256", None)
        current_training_code_hash = current_signature.pop("training_code_sha256", None)
        saved_roi_hash = saved_signature.pop("val_reference_roi_manifest_sha256", None)
        current_roi_hash = current_signature.pop("val_reference_roi_manifest_sha256", None)
        compatible_training_code = (saved_training_code_hash == current_training_code_hash or
                                    saved_training_code_hash == RESUMABLE_PREPATCH_TRAINING_CODE_SHA256)
        compatible_signature = (saved_signature == current_signature and compatible_training_code and
                                saved_roi_hash == current_roi_hash)
        if (saved_signature == current_signature and compatible_training_code and saved_roi_hash is None and
                current_roi_hash is not None):
            compatible_signature = True
        if not compatible_signature:
            raise RuntimeError("refusing to resume G4 with changed model, data, or preprocessing signatures")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        global_step = int(state["global_step"])
        best_roi_mae = float(state["best_roi_mae_hu"])
        best_epoch = int(state["best_epoch"])
        start_epoch = int(state["epoch"])
        start_position = int(state["patient_position"])
        saved_order = state.get("epoch_order")
        rng.bit_generator.state = state["rng_numpy"]
        random.setstate(state["rng_python"])
        torch.set_rng_state(state["rng_torch"])
        if device.type == "cuda" and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        state["signature"] = signature
        if roi_ready and best_roi_mae == float("inf"):
            initial_metrics = validate_roi_metrics(model, val_ids, device, output, best_path, max(0, start_epoch - 1))
            if initial_metrics is None:
                raise RuntimeError("initial G4 Val40 ROI scoring was interrupted")
            best_roi_mae = initial_metrics["roi_mae_hu"]
            best_epoch = max(0, start_epoch - 1)
            state["best_roi_mae_hu"] = best_roi_mae
            state["best_epoch"] = best_epoch
            state["evaluation"] = initial_metrics
            atomic_checkpoint(best_path, {"model": model.state_dict(), "signature": signature,
                                          "epoch": best_epoch, "global_step": global_step,
                                          "evaluation": initial_metrics, "best_roi_mae_hu": best_roi_mae})
            atomic_checkpoint(latest_path, state)
            with (output / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"epoch": best_epoch, "global_step": global_step,
                                         **initial_metrics, "selected_on_resume": True},
                                        ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
    elif args.initial_checkpoint:
        initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
        initial_signature = initial.get("signature", {})
        if initial_signature.get("generator_checkpoint_sha256") != signature["generator_checkpoint_sha256"]:
            raise RuntimeError("initial G4 checkpoint uses a different CTA-GAN generator")
        model.load_state_dict(initial["model"], strict=True)
        initial_evaluation = initial.get("evaluation")
        if roi_ready and isinstance(initial_evaluation, dict):
            best_roi_mae = float(initial_evaluation["roi_mae_hu"])
            best_epoch = 0
            atomic_checkpoint(best_path, {
                "model": model.state_dict(), "signature": signature,
                "epoch": 0, "global_step": 0,
                "evaluation": initial_evaluation, "best_roi_mae_hu": best_roi_mae,
            })
        save_state(model, optimizer, signature, 1, 0, None, 0, best_roi_mae,
                   best_epoch, rng, latest_path, evaluation=initial_evaluation)
        print(json.dumps({"status": "WARM_STARTED", "initial_checkpoint": str(args.initial_checkpoint),
                          "best_validation_roi_mae_hu": (best_roi_mae if np.isfinite(best_roi_mae) else None)},
                         ensure_ascii=False), flush=True)

    atomic_json(output / "progress.json", {
        "status": "STARTING",
        "epoch_or_step": f"starting_epoch={start_epoch}_step={global_step}",
        "epoch": start_epoch,
        "epochs_requested": args.epochs,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_roi_mae_hu": best_roi_mae if np.isfinite(best_roi_mae) else None,
    })

    amp_context = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)
    started = time.monotonic()
    epoch_history = []
    for epoch in range(start_epoch, args.epochs + 1):
        order = saved_order if epoch == start_epoch and saved_order is not None else rng.permutation(len(train_ids)).tolist()
        position_begin = start_position if epoch == start_epoch else 0
        model.train()
        epoch_losses = []
        for position in range(position_begin, len(order)):
            case_id = train_ids[int(order[position])]
            cache_path = G2_CACHE / "train" / f"{case_id}.npy"
            coarse_path = G4_CACHE / "train" / f"{case_id}.npy"
            cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            coarse = np.load(coarse_path, mmap_mode="r", allow_pickle=False)
            prior_path = None
            prior_array = None
            if prior_cache_root is not None:
                prior_path = prior_cache_root / "train" / f"{case_id}.npy"
                prior_array = np.load(prior_path, mmap_mode="r", allow_pickle=False)
                ncct_patch, target_patch, coarse_patch, prior_patch = sample_patch(
                    cache, coarse, rng, prior_array)
            else:
                ncct_patch, target_patch, coarse_patch = sample_patch(cache, coarse, rng)
            del cache, coarse
            for axis in range(3):
                if rng.random() < 0.5:
                    ncct_patch = np.flip(ncct_patch, axis=axis).copy()
                    target_patch = np.flip(target_patch, axis=axis).copy()
                    coarse_patch = np.flip(coarse_patch, axis=axis).copy()
                    if prior_cache_root is not None:
                        prior_patch = np.flip(prior_patch, axis=axis).copy()
            ncct = torch.from_numpy(ncct_patch)[None, None].to(device)
            target = torch.from_numpy(target_patch)[None, None].to(device)
            coarse_tensor = torch.from_numpy(coarse_patch)[None, None].to(device)
            prior_tensor = (torch.from_numpy(prior_patch)[None, None].to(device)
                            if prior_cache_root is not None else None)
            del ncct_patch, target_patch, coarse_patch
            if prior_cache_root is not None:
                del prior_patch

            optimizer.zero_grad(set_to_none=True)
            with amp_context():
                prediction = model(ncct, coarse_tensor)
            total, terms = refinement_losses(prediction, target, ncct, prior_tensor)
            total.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            epoch_losses.append(float(total.detach().cpu()))
            del ncct, target, coarse_tensor, prediction, total, terms
            if prior_tensor is not None:
                del prior_tensor
            advise_drop_file_cache(cache_path)
            advise_drop_file_cache(coarse_path)
            if prior_array is not None:
                del prior_array
                advise_drop_file_cache(prior_path)

            next_position = position + 1
            if global_step % args.checkpoint_steps == 0 or STOP_REQUESTED:
                checkpoint_hash = save_state(model, optimizer, signature, epoch, next_position,
                                             order, global_step, best_roi_mae, best_epoch,
                                             rng, latest_path)
                atomic_json(output / "progress.json", {
                    "status": "RUNNING", "epoch": epoch, "epochs_requested": args.epochs,
                    "epoch_or_step": f"epoch={epoch}_step={global_step}",
                    "patient_position": next_position, "patients_per_epoch": len(order),
                    "global_step": global_step, "latest_checkpoint_sha256": checkpoint_hash,
                    "best_epoch": best_epoch,
                    "best_roi_mae_hu": best_roi_mae if np.isfinite(best_roi_mae) else None,
                })
                print(json.dumps({"epoch": epoch, "step": global_step,
                                  "patient_position": next_position,
                                  "mean_recent_loss_norm": float(np.mean(epoch_losses[-args.checkpoint_steps:])),
                                  "checkpoint_sha256": checkpoint_hash}, ensure_ascii=False), flush=True)
            if STOP_REQUESTED:
                break

        if STOP_REQUESTED:
            break
        end_epoch_hash = save_state(model, optimizer, signature, epoch, len(order),
                                    order, global_step, best_roi_mae, best_epoch,
                                    rng, latest_path)
        atomic_json(output / "progress.json", {
            "status": "VALIDATING" if not args.defer_roi_validation else "TRAINED_AWAITING_FIXED_VAL40_ROI",
            "epoch_or_step": f"epoch={epoch}_val40_roi",
            "epoch": epoch, "epochs_requested": args.epochs,
            "global_step": global_step, "latest_checkpoint_sha256": end_epoch_hash,
            "best_epoch": best_epoch,
            "best_roi_mae_hu": best_roi_mae if np.isfinite(best_roi_mae) else None,
        })
        validation = None
        improved = False
        if not args.defer_roi_validation:
            validation = validate_roi_metrics(model, val_ids, device, output, best_path, epoch)
            if validation is None:
                break
            improved = validation["roi_mae_hu"] < best_roi_mae
            if improved:
                best_roi_mae = validation["roi_mae_hu"]
                best_epoch = epoch
        checkpoint_hash = save_state(model, optimizer, signature, epoch + 1, 0, None,
                                     global_step, best_roi_mae, best_epoch, rng,
                                     latest_path, validation)
        if improved:
            atomic_checkpoint(best_path, {
                "model": model.state_dict(), "signature": signature,
                "epoch": epoch, "global_step": global_step,
                "evaluation": validation, "best_roi_mae_hu": best_roi_mae,
            })
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss_norm_mean": float(np.mean(epoch_losses)) if epoch_losses else None,
            **(validation or {}),
            "validation_deferred": bool(args.defer_roi_validation),
            "best_epoch": best_epoch,
            "best_checkpoint_sha256": sha256(best_path) if best_path.is_file() else None,
            "latest_checkpoint_sha256": checkpoint_hash,
            "epoch_wall_seconds": time.monotonic() - started,
            "ppu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
            if device.type == "cuda" else None,
        }
        epoch_history.append(record)
        with (output / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(output / "progress.json", {
            "status": "RUNNING" if not args.defer_roi_validation else "TRAINED_AWAITING_FIXED_VAL40_ROI",
            "epoch_or_step": f"epoch={epoch}_step={global_step}",
            "epoch": epoch, "epochs_requested": args.epochs,
            "global_step": global_step, "best_epoch": best_epoch,
            "best_validation_roi_mae_hu": best_roi_mae if np.isfinite(best_roi_mae) else None,
            "best_checkpoint_sha256": sha256(best_path) if best_path.is_file() else None,
        })
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        saved_order = None
        start_position = 0

    status = "RESOURCE_GUARD_STOPPED" if STOP_REQUESTED else (
        "TRAINED_AWAITING_FIXED_VAL40_ROI" if args.defer_roi_validation else "COMPLETE")
    summary = {
        "status": status,
        "method": signature["method"],
        "epochs_requested_this_stage": args.epochs,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_roi_mae_hu": best_roi_mae if np.isfinite(best_roi_mae) else None,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": sha256(best_path) if best_path.is_file() else None,
        "latest_checkpoint": str(latest_path),
        "latest_checkpoint_sha256": sha256(latest_path) if latest_path.is_file() else None,
        "signature": signature,
        "elapsed_seconds": time.monotonic() - started,
        "ppu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda" else None,
    }
    atomic_json(output / "training.json", summary)
    atomic_json(output / "progress.json", {
        "status": status,
        "epoch_or_step": f"finished_step={global_step}",
        "epoch": epoch_history[-1]["epoch"] if epoch_history else start_epoch - 1,
        "epochs_requested": args.epochs,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": sha256(best_path) if best_path.is_file() else None,
    })
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 75 if STOP_REQUESTED else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--checkpoint-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--aorta-prior-cache-root", type=Path,
                        help="Use QC-passed aorta masks derived from NCCT for patch sampling and weighted loss")
    parser.add_argument("--initial-checkpoint", type=Path,
                        help="Warm-start this refinement stage from a compatible G4 checkpoint")
    parser.add_argument("--defer-roi-validation", action="store_true",
                        help="Train and checkpoint while the fixed Val40 reference ROI is being completed")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    return train(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
