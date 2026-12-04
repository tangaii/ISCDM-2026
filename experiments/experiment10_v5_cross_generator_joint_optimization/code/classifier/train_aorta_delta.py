"""Train the prespecified 600-update NCCT-aorta-weighted DeltaFusion model."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F

from aorta_views import prepare_pair_with_mask
from classification_metrics import metrics, score
from common import G1, ROOT, atomic_json, cases, drop_cache, read_json, torch_runtime, write_csv
from ctagan_core import sha256
from delta_fusion import AortaDeltaFusionClassifier, DeltaFusionClassifier
from prepare_classifier import V5, lineage
from train_classifier import samples as classifier_samples

EFFECTIVE_BATCH = 4
MASK_ROOT = ROOT / "runs/G5_aorta_delta/masks"


def mask_sample(split: str, variant: str, signature: dict):
    result = []
    source_root = ROOT.parent.parent / "训练验证" / split / "plain"
    for row, n_path, s_path, bounds, spacing_z in classifier_samples(split, variant, signature):
        mask_path = MASK_ROOT / split / f"{row['id']}.npz"
        sidecar = mask_path.with_suffix(".json")
        if not mask_path.is_file() or not sidecar.is_file():
            raise FileNotFoundError(mask_path)
        metadata = read_json(sidecar)
        if metadata.get("protocol") != "v5-hard-prior-native-canonical-then-e09-1p5mm-center-mask-v1":
            raise ValueError(f"aorta mask protocol mismatch for {split}/{row['id']}")
        if metadata.get("input_dhw") != [224, 160, 160] or metadata.get("bounds_dhw") != bounds:
            raise ValueError(f"aorta mask geometry mismatch for {split}/{row['id']}")
        source = source_root / f"{row['id']}_plain_0000.nii.gz"
        source_stat = source.stat()
        expected_source = {"path": str(source.resolve()), "size": source_stat.st_size,
                           "mtime_ns": source_stat.st_mtime_ns}
        if metadata.get("source_identity") != expected_source:
            raise ValueError(f"aorta mask source identity mismatch for {split}/{row['id']}")
        with np.load(mask_path, allow_pickle=False) as packed:
            mask_sha = hashlib.sha256(packed["packed"].tobytes()).hexdigest()
        if metadata.get("packed_mask_sha256") != mask_sha:
            raise ValueError(f"aorta mask cache checksum mismatch for {split}/{row['id']}")
        result.append((row, n_path, s_path, mask_path, bounds, spacing_z))
    return result


def unpack_mask(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as record:
        packed = record["packed"]
        shape = tuple(int(v) for v in record["shape"])
    return np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(np.float32)


def model_inputs(sample, device, seed=None):
    _, n_path, s_path, mask_path, bounds, spacing_z = sample
    n = np.load(n_path, mmap_mode="r", allow_pickle=False)
    s = np.load(s_path, mmap_mode="r", allow_pickle=False)
    mask = unpack_mask(mask_path)
    inputs = prepare_pair_with_mask(n, s, mask, bounds, device, seed, spacing_z)
    del n, s, mask
    drop_cache(n_path)
    drop_cache(s_path)
    drop_cache(mask_path)
    return inputs


@torch.inference_mode()
def predict(model, data, device):
    model.eval()
    output = []
    for sample in data:
        inputs = model_inputs(sample, device)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            logit = float(model(*(value[None] for value in inputs)).float().item())
        probability = float(expit(np.float64(logit)))
        row = sample[0]
        output.append({"case_id": row["id"], "label": int(row["label"]), "probability": probability,
                       "predicted_label_0_5": int(probability >= 0.5), "logit": logit,
                       "equipment": row["equipment"], "hospital": row["hospital"],
                       "spacing_z_mm": sample[-1]})
    return output


def evaluate(model, split, variant, signature, output, device):
    data = mask_sample(split, variant, signature)
    rows = predict(model, data, device)
    write_csv(output / f"{split}_predictions.csv", rows)
    atomic_json(output / f"{split}_metrics.json", {"status": "COMPLETE", "metrics": metrics(
        [row["label"] for row in rows], [row["probability"] for row in rows]), "checkpoint": str(output / "best.pt"),
        "lineage": signature, "n": len(rows)})
    return rows


def save(path: Path, payload: dict):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    drop_cache(path)


def matched_initialization(seed: int, device: torch.device) -> AortaDeltaFusionClassifier:
    """Expand E09 initialization while preserving every shared tensor and RNG stream."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    base = DeltaFusionClassifier(pretrained=True).to(device)
    cpu_rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    expanded = AortaDeltaFusionClassifier(pretrained=False).to(device)
    state = expanded.state_dict()
    for name, value in base.state_dict().items():
        if name == "delta_projection.0.weight":
            weight = torch.zeros_like(state[name])
            weight[:, :value.shape[1]].copy_(value)
            state[name] = weight
        else:
            state[name] = value
    expanded.load_state_dict(state, strict=True)
    torch.set_rng_state(cpu_rng)
    if device_rng is not None:
        torch.cuda.set_rng_state(device_rng, device)
    return expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", default="V5")
    parser.add_argument("--seed", type=int, default=503)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--microbatch", type=int, default=4, choices=(1, 2, 4))
    args = parser.parse_args()
    torch_runtime()
    device = torch.device(args.device)
    if args.epochs != 15:
        parser.error("G5-B is prespecified as 600 updates, equal to 15 Train158 epochs")
    signature = lineage(args.variant, sha256(G1), sha256(V5))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"lineage": signature, "input_dhw": [224, 160, 160], "spacing_mm": 1.5,
                "pretrained": str(ROOT.parent / "experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors"),
                "pretrained_sha256": sha256(ROOT.parent / "experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors"),
                "backbone_lr": 8e-6, "head_lr": 2e-4, "weight_decay": 0.05,
                "seed": args.seed, "effective_batch": EFFECTIVE_BATCH, "microbatch": args.microbatch,
                "training_cohort": "Train158", "updates": 600, "epochs": args.epochs,
                "aorta_pool": "adaptive average pooling of NCCT-only hard prior and masked Delta to 4x4x4",
                "mask_protocol": "v5-hard-prior-native-canonical-then-e09-1p5mm-center-mask-v1",
                "precision": "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"}
    atomic_json(args.output_dir / "config.json", settings)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_data = mask_sample("train", args.variant, signature)
    val_data = mask_sample("val", args.variant, signature)
    model = matched_initialization(args.seed, device)
    head_params = [*model.head.parameters(), *model.delta_projection.parameters(), *model.delta_gate.parameters()]
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 8e-6},
                                   {"params": head_params, "lr": 2e-4}], weight_decay=0.05)
    tracked = model.backbone.blocks[0].attn.qkv.weight
    initial = tracked.detach().flatten()[::4096].float().cpu().clone()
    history, best, global_step, total_seconds = [], None, 0, 0.0
    started = time.monotonic()
    progress = args.output_dir / "progress.json"
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + 100003 * epoch).permutation(len(train_data))
        losses = []
        epoch_start = time.monotonic()
        for position in range(0, len(order), EFFECTIVE_BATCH):
            indices = order[position:position + EFFECTIVE_BATCH]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(indices), args.microbatch):
                micro = indices[start:start + args.microbatch]
                batch = torch.stack([model_inputs(train_data[i], device,
                                                  args.seed + 100003 * epoch + int(i)) for i in micro], dim=1)
                labels = torch.tensor([float(train_data[i][0]["label"]) for i in micro], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                    logits = model(*batch)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels, reduction="sum") / len(indices)
                loss.backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            if global_step in (200, 400, 600):
                candidate = args.output_dir / f"candidate_{global_step:04d}.pt"
                save(candidate, {
                    "signature": settings, "model": model.state_dict(), "candidate_step": global_step,
                    "cohort": "Train158"})
                if global_step == 600:
                    val_600 = predict(model, val_data, device)
                    write_csv(args.output_dir / "val_predictions_0600.csv", val_600)
                    atomic_json(args.output_dir / "val_metrics_0600.json", {
                        "status": "COMPLETE", "step": 600,
                        "metrics": metrics([row["label"] for row in val_600],
                                           [row["probability"] for row in val_600])})
        epoch_row = {"epoch": epoch, "steps": global_step, "loss": float(np.mean(losses)),
                     "seconds": time.monotonic() - epoch_start}
        if epoch in (5, 10, 15):
            val_rows = predict(model, val_data, device)
            val_metrics = metrics([row["label"] for row in val_rows], [row["probability"] for row in val_rows])
            epoch_row["val40"] = val_metrics
            candidate_score = score(val_metrics)
            if best is None or candidate_score > best["score"]:
                best = {"epoch": epoch, "steps": global_step, "score": candidate_score, "metrics": val_metrics}
                write_csv(args.output_dir / "val_predictions.csv", val_rows)
                save(args.output_dir / "best.pt", {"signature": settings, "model": model.state_dict(), "best": best})
        total_seconds = time.monotonic() - started
        drift = float((tracked.detach().flatten()[::4096].float().cpu() - initial).norm().item())
        history.append(epoch_row)
        save(args.output_dir / "latest.pt", {"signature": settings, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "next_position": 0,
             "steps": global_step, "history": history, "best": best, "seconds": total_seconds,
             "encoder_weight_delta_l2": drift, "rng_cpu": torch.get_rng_state(),
             "rng_device": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
        atomic_json(progress, {"status": "TRAINING", "epoch": epoch, "steps": global_step,
                              "seconds": total_seconds,
                              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
                              "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None,
                              "encoder_weight_delta_l2": drift, "val40": epoch_row.get("val40")})
        print({"epoch": epoch, "steps": global_step, "seconds": round(total_seconds, 2),
               "val_auroc": epoch_row.get("val40", {}).get("auroc")}, flush=True)
    summary = {"status": "COMPLETE", "fit_n": len(train_data), "epochs": args.epochs,
               "steps": global_step, "seconds": total_seconds, "best": best,
               "history": history, "encoder_weight_delta_l2": drift,
               "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None}
    atomic_json(args.output_dir / "training.json", summary)
    best_state = torch.load(args.output_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"], strict=True)
    del best_state
    evaluate(model, "test", args.variant, signature, args.output_dir, device)
    fixed = torch.load(args.output_dir / "candidate_0600.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(fixed["model"], strict=True)
    rows = evaluate(model, "test", args.variant, signature, args.output_dir / "step_0600", device)
    atomic_json(args.output_dir / "step_0600" / "run.json", {
        "status": "COMPLETE", "training_updates": 600, "training_cohort": "Train158",
        "metrics": metrics([row["label"] for row in rows], [row["probability"] for row in rows]),
        "checkpoint_sha256": sha256(args.output_dir / "candidate_0600.pt")})


if __name__ == "__main__":
    main()
