#!/usr/bin/env python3
"""Fine-tune the official AEGIS CADE ControlLDM on paired project NIfTI data.

The author model is trained on 2-D slices and predicts a CTA-CT contrast map.
This adapter keeps that objective and the official ControlNet/Stable-Diffusion
backbone while selecting a small, deterministic set of slices per case and
view for each epoch.  Checkpoints contain the trainable control module only.
The official CADE checkpoint is loaded again by the inference adapter.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENDOR = ROOT / "vendor"
COMMON = ROOT.parent / "common"
sys.path[:0] = [str(SOURCE), str(VENDOR), str(COMMON)]
os.environ.setdefault("AEGIS_CLIP_PATH", str(ROOT / "weights" / "clip-vit-large-patch14"))

from cldm.model import create_model, load_state_dict  # noqa: E402
from data import Case, read_cases  # noqa: E402


CONFIG = SOURCE / "CADE_utils" / "z2_my_cldm_v15.yaml"
OFFICIAL_CKPT = ROOT / "weights" / "CADE.ckpt"
RUN_DIR = ROOT / "formal_run"


def normalize_hu(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    # The project volumes contain scanner-specific minima below -1024 HU.
    # Apply the author's fixed [-1024, 1024] window to every case rather than
    # inferring an offset from a volume minimum.
    return np.clip(values + 1024.0, 0.0, 2048.0) / 2048.0


def fixed_slice(image: np.ndarray, view: int, index: int) -> np.ndarray:
    """Return an author's 512x512 slice for axial, coronal, or sagittal view."""
    if view == 0:
        result = image[index, :, :]
    elif view == 1:
        result = image[:, index, :]
    elif view == 2:
        result = image[:, :, index]
    else:
        raise ValueError(f"unsupported view {view}")
    result = np.asarray(result, dtype=np.float32)
    height, width = result.shape
    pad_h = max(0, 512 - height)
    pad_w = max(0, 512 - width)
    if pad_h or pad_w:
        result = np.pad(result, ((0, pad_h), (0, pad_w)), mode="constant")
    return result[:512, :512]


class CaseSliceDataset(Dataset):
    def __init__(self, cases: list[Case], slices_per_case: int, seed: int, image_size: int = 512):
        if image_size != 512:
            raise ValueError("The official AEGIS CADE adapter uses 512x512 slices")
        self.cases = cases
        self.slices_per_case = slices_per_case
        self.seed = seed
        self.epoch = 0
        self.items: list[tuple[int, int, int]] = []
        self.cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = np.random.default_rng(self.seed + epoch)
        items: list[tuple[int, int, int]] = []
        for case_index, case in enumerate(self.cases):
            plain_image = nib.load(str(case.plain_path))
            canonical = nib.orientations.ornt_transform(
                nib.orientations.io_orientation(plain_image.affine),
                nib.orientations.axcodes2ornt(("R", "A", "S")),
            )
            canonical_shape = tuple(plain_image.shape[int(axis)] for axis in canonical[:, 0])
            shape = tuple(reversed(canonical_shape))
            for view in range(3):
                view_length = shape[view]
                count = min(self.slices_per_case, view_length)
                indices = rng.choice(view_length, size=count, replace=False)
                items.extend((case_index, view, int(index)) for index in sorted(indices))
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def _load_case(self, case_index: int) -> tuple[np.ndarray, np.ndarray]:
        if case_index in self.cache:
            plain, target = self.cache.pop(case_index)
            self.cache[case_index] = (plain, target)
            return plain, target
        case = self.cases[case_index]
        plain = np.asarray(nib.as_closest_canonical(nib.load(str(case.plain_path))).dataobj, dtype=np.float32)
        target = np.asarray(nib.as_closest_canonical(nib.load(str(case.enhance_path))).dataobj, dtype=np.float32)
        if plain.shape != target.shape:
            raise ValueError(f"shape mismatch for {case.case_id}")
        plain = np.transpose(normalize_hu(plain), (2, 1, 0))
        target = np.transpose(normalize_hu(target), (2, 1, 0))
        self.cache.clear()
        self.cache[case_index] = (plain, target)
        return plain, target

    def __getitem__(self, index: int) -> dict[str, object]:
        case_index, view, slice_index = self.items[index]
        plain, target = self._load_case(case_index)
        source = fixed_slice(plain, view, slice_index)
        cta = fixed_slice(target, view, slice_index)
        contrast = cta - source
        source = np.repeat(source[..., None], 3, axis=2)
        contrast = np.repeat(contrast[..., None], 3, axis=2)
        cta = np.repeat(cta[..., None], 3, axis=2)
        prompt = ("transverse plane", "coronal plane", "sagittal plane")[view]
        return {"jpg": contrast, "txt": prompt, "hint": source, "origin_jpg": cta}


def load_official_model(device: torch.device) -> torch.nn.Module:
    model = create_model(str(CONFIG)).to(device)
    state = load_state_dict(str(OFFICIAL_CKPT), location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_unexpected = {"cond_stage_model.transformer.text_model.embeddings.position_ids"}
    if missing or set(unexpected) != expected_unexpected:
        raise RuntimeError(f"unexpected CADE checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del state
    for parameter in model.model.diffusion_model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.control_model.parameters():
        parameter.requires_grad_(True)
    model.control_scales = [1.0] * 13
    model.train()
    return model


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    best_val_loss: float,
    best_epoch: int,
    config: dict,
) -> None:
    state = {
        "epoch": epoch,
        "loss": loss,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "control_model": model.control_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
        "official_checkpoint": str(OFFICIAL_CKPT),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--slices-per-case", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument(
        "--reset-best-on-resume",
        action="store_true",
        help="discard validation-best metadata from a checkpoint trained under a changed data protocol",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.slices_per_case < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, slices-per-case, batch-size, and patience must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_device(args.device)
    device = torch.device(args.device)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config |= {"config_path": str(CONFIG), "official_checkpoint": str(OFFICIAL_CKPT)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    log_path = run_dir / "train_log.jsonl"
    started = time.time()
    cases = read_cases(("train",))
    dataset = CaseSliceDataset(cases, args.slices_per_case, args.seed)
    model = load_official_model(device)
    trainable = [parameter for parameter in model.control_model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best_loss = float("inf")
    best_epoch = -1
    start_epoch = 0
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.control_model.load_state_dict(checkpoint["control_model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"])
        if not args.reset_best_on_resume:
            best_loss = float(checkpoint.get("best_val_loss", checkpoint["loss"]))
            best_epoch = int(checkpoint.get("best_epoch", start_epoch))
        print(f"Resumed from {args.resume} at completed epoch {start_epoch}", flush=True)
    print(json.dumps({"status": "START", "cases": len(cases), "samples_per_epoch": len(dataset), "device": str(device), **config}), flush=True)
    val_dataset = CaseSliceDataset(read_cases(("val",)), args.slices_per_case, args.seed + 100000)
    with log_path.open("a", encoding="utf-8") as log_stream:
        for epoch in range(start_epoch, args.epochs):
            dataset.set_epoch(epoch)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
            model.train()
            total_loss = 0.0
            count = 0
            epoch_start = time.time()
            for batch_index, batch in enumerate(loader):
                batch = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                    loss, loss_dict = model.shared_step(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite CADE loss at epoch={epoch} batch={batch_index}: {loss}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_value = float(loss.detach().cpu())
                total_loss += loss_value
                count += 1
                if batch_index % 10 == 0:
                    print(f"epoch={epoch + 1}/{args.epochs} batch={batch_index + 1}/{len(loader)} loss={loss_value:.6f}", flush=True)
            mean_loss = total_loss / max(1, count)
            model.eval()
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
            val_total = 0.0
            val_count = 0
            with torch.inference_mode():
                for val_batch in val_loader:
                    val_batch = move_batch(val_batch, device)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                        val_loss, _ = model.shared_step(val_batch)
                    val_total += float(val_loss.cpu())
                    val_count += 1
            val_loss = val_total / max(1, val_count)
            record = {
                "epoch": epoch + 1,
                "train_loss": mean_loss,
                "val_slice_loss": val_loss,
                "train_batches": count,
                "val_batches": val_count,
                "elapsed_sec": time.time() - epoch_start,
            }
            log_stream.write(json.dumps(record) + "\n")
            log_stream.flush()
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                save_checkpoint(run_dir / "best.pt", model, optimizer, epoch + 1, val_loss, best_loss, best_epoch, config)
            else:
                epochs_without_improvement += 1
            save_checkpoint(run_dir / "last.pt", model, optimizer, epoch + 1, val_loss, best_loss, best_epoch, config)
            model.train()
            print(json.dumps(record), flush=True)
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {args.patience} epochs without validation improvement", flush=True)
                break
    summary = {
        "status": "COMPLETE",
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_slice_loss": best_loss,
        "training_time_sec": time.time() - started,
        "cases": len(cases),
        "slices_per_case_per_view": args.slices_per_case,
        "samples_per_epoch": len(dataset),
        "device": str(device),
        "batch_size": args.batch_size,
        "official_checkpoint": str(OFFICIAL_CKPT),
        "trainable_module": "official CADE ControlNet only, Stable Diffusion UNet and CLIP frozen",
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
