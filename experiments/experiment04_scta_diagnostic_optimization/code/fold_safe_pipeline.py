#!/usr/bin/env python3
"""One strict outer-fold of the Experiment 04 synthetic-CTA pipeline.

The generator is initialized only from the external CTA-GAN generator state
and is trained on the current fold's 128 outer-train paired cases.  The
outer-test CTA files are never opened by this program.  The resulting sCTA
cache is then used by fixed-budget sCTA-only and NCCT+sCTA FlexiCT models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
E04_DIR = CODE_DIR.parent
ROOT = E04_DIR.parents[1]
E03_CODE = ROOT / "experiments/experiment03_aorta_generalization/code"
if str(E03_CODE) not in sys.path:
    sys.path.insert(0, str(E03_CODE))

from common_utils import (  # noqa: E402
    GEN_CLIP_HU,
    TARGET_SHAPE_DHW,
    classification_metrics,
    crop_or_pad_center,
    physical_device_record,
    preprocess_ncct,
    write_json,
)
from ctagan_refine import (  # noqa: E402
    HU_HIGH,
    HU_LOW,
    denorm_hu,
    focus_l1_loss,
    norm_hu,
    smoothness_loss,
)
from ctagan_refine import autocast_context as generator_autocast_context  # noqa: E402
from Model.HdGan import Discriminator, Generator  # noqa: E402
from trainer.reg import Reg  # noqa: E402
from trainer.transformer import Transformer_2D  # noqa: E402
from scta_classify import (  # noqa: E402
    CacheDataset,
    FusionClassifier,
    SctaClassifier,
    build_backbone,
)
from flexict_cv import autocast_context, lr_scale  # noqa: E402

FIXED_MANIFEST = E03_CODE.parent / "configs/g1_folds_seed0.json"
OFFICIAL_GENERATOR = ROOT / "experiments/experiment02_paper_backbones/G1_CTA_GAN/source/output/Hd/model/netG_A2B_45_32.6358_0.939.pth"
OFFICIAL_FLEXICT = ROOT / "experiments/experiment02_paper_backbones/G2_FlexiCT/weights/FlexiCT-3D.pth"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def read_manifest(fold: int) -> dict[str, object]:
    payload = json.loads(FIXED_MANIFEST.read_text(encoding="utf-8"))
    for item in payload["folds"]:
        if int(item["fold"]) == fold:
            return item
    raise KeyError(fold)


def table_rows() -> pd.DataFrame:
    table = pd.read_csv(ROOT / "selected_cases.csv")
    rows = table[table["split"].eq("train")].copy().reset_index(drop=True)
    if len(rows) != 160 or rows["id"].duplicated().any():
        raise RuntimeError("train table is not the audited 160-case unique table")
    rows["plain_path"] = rows["id"].map(lambda value: str(ROOT / "训练验证/train/plain" / f"{value}_plain_0000.nii.gz"))
    rows["enhance_path"] = rows["id"].map(lambda value: str(ROOT / "训练验证/train/enhance" / f"{value}_enhance.nii.gz"))
    return rows


class FoldSliceDataset(Dataset):
    """Numpy slice cache for the fold's paired training cases."""

    def __init__(self, rows: pd.DataFrame, image_size: int = 256, slice_step: int = 32, seed: int = 0):
        self.image_size = image_size
        self.rng = random.Random(seed)
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        for case in rows.itertuples(index=False):
            plain_image = nib.load(case.plain_path, mmap=True)
            target_image = nib.load(case.enhance_path, mmap=True)
            if plain_image.shape != target_image.shape or not np.allclose(plain_image.affine, target_image.affine, atol=1e-4):
                raise ValueError(f"paired geometry mismatch for {case.id}")
            plain = np.asarray(plain_image.get_fdata(dtype=np.float32, caching="unchanged"))
            target = np.asarray(target_image.get_fdata(dtype=np.float32, caching="unchanged"))
            indexes = list(range(0, plain.shape[2], max(1, slice_step)))
            if indexes[-1] != plain.shape[2] - 1:
                indexes.append(plain.shape[2] - 1)
            for z in indexes:
                self.samples.append((norm_hu(plain[:, :, z]).astype(np.float16), norm_hu(target[:, :, z]).astype(np.float16)))
            del plain, target
        if not self.samples:
            raise RuntimeError("empty fold generator dataset")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source, target = self.samples[index]
        x = torch.from_numpy(np.ascontiguousarray(source)).float()[None, None]
        y = torch.from_numpy(np.ascontiguousarray(target)).float()[None, None]
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            y = F.interpolate(y, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x, y = x[0], y[0]
        if self.rng.random() < 0.5:
            x, y = torch.flip(x, (2,)), torch.flip(y, (2,))
        if self.rng.random() < 0.5:
            x, y = torch.flip(x, (1,)), torch.flip(y, (1,))
        return x, y


def train_fold_generator(train_rows: pd.DataFrame, fold_dir: Path, device: torch.device, epochs: int, batch_size: int, seed: int) -> Path:
    checkpoint = fold_dir / "checkpoints/generator_final.pt"
    if checkpoint.is_file():
        return checkpoint
    (fold_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    dataset = FoldSliceDataset(train_rows, image_size=256, slice_step=32, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True, pin_memory=True, generator=torch.Generator().manual_seed(seed))
    generator = Generator(1, 1).to(device)
    discriminator = Discriminator(1).to(device)
    registration = Reg(256, 256, 1, 1).to(device)
    spatial = Transformer_2D().to(device)
    raw_state = torch.load(str(OFFICIAL_GENERATOR), map_location="cpu", weights_only=True)
    if "state_dict" in raw_state:
        raw_state = raw_state["state_dict"]
    generator.load_state_dict(raw_state, strict=True)
    optimizer_g = torch.optim.Adam(list(generator.parameters()) + list(registration.parameters()), lr=5e-6, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=5e-6, betas=(0.5, 0.999))
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    latest = fold_dir / "checkpoints/generator_latest.pt"
    start_epoch = 1
    if latest.is_file():
        state = torch.load(str(latest), map_location="cpu", weights_only=False)
        generator.load_state_dict(state["generator"])
        registration.load_state_dict(state["registration"])
        discriminator.load_state_dict(state["discriminator"])
        optimizer_g.load_state_dict(state["optimizer_g"])
        optimizer_d.load_state_dict(state["optimizer_d"])
        start_epoch = int(state["epoch"]) + 1
        if start_epoch > epochs:
            torch.save({"epoch": epochs, "generator": generator.state_dict(), "registration": registration.state_dict(), "discriminator": discriminator.state_dict(), "source": "external_official_generator_only"}, checkpoint)
            return checkpoint
    log_path = fold_dir / "generator_train.jsonl"
    started = time.time()
    for epoch in range(start_epoch, epochs + 1):
        generator.train()
        discriminator.train()
        registration.train()
        sums: dict[str, float] = {key: 0.0 for key in ("g", "d", "reg", "smooth", "adv", "direct", "focus")}
        count = 0
        for source, target in loader:
            source = source.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer_g.zero_grad(set_to_none=True)
            with generator_autocast_context(device, amp):
                fake = generator(source)
                flow = registration(fake, target)
                warped = spatial(fake, flow)
                reg_loss = F.l1_loss(warped, target)
                smooth_loss = smoothness_loss(flow)
                fake_score_for_generator = discriminator(fake)
                adv_loss = F.mse_loss(fake_score_for_generator, torch.ones_like(fake_score_for_generator))
                direct_loss = F.l1_loss(fake, target)
                focus_loss, _ = focus_l1_loss(fake, target, source, 2.0)
                g_loss = 20.0 * reg_loss + 10.0 * smooth_loss + adv_loss + 10.0 * direct_loss + 10.0 * focus_loss
            g_loss.backward()
            optimizer_g.step()
            optimizer_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_for_d = generator(source)
            with generator_autocast_context(device, amp):
                fake_score = discriminator(fake_for_d)
                real_score = discriminator(target)
                d_loss = 0.5 * (F.mse_loss(fake_score, torch.zeros_like(fake_score)) + F.mse_loss(real_score, torch.ones_like(real_score)))
            d_loss.backward()
            optimizer_d.step()
            batch_n = int(source.shape[0])
            count += batch_n
            for key, value in {"g": g_loss, "d": d_loss, "reg": reg_loss, "smooth": smooth_loss, "adv": adv_loss, "direct": direct_loss, "focus": focus_loss}.items():
                sums[key] += float(value.detach().float().cpu()) * batch_n
        record = {"epoch": epoch, "seconds": time.time() - started, "train": {key: value / max(count, 1) for key, value in sums.items()}, "n_slices": len(dataset), "fold_train_n": len(train_rows)}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        torch.save({"epoch": epoch, "generator": generator.state_dict(), "registration": registration.state_dict(), "discriminator": discriminator.state_dict(), "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict(), "record": record, "source": "external_official_generator_only"}, latest)
        print(f"fold generator epoch {epoch}/{epochs} {json.dumps(record['train'])}", flush=True)
    torch.save({"epoch": epochs, "generator": generator.state_dict(), "registration": registration.state_dict(), "discriminator": discriminator.state_dict(), "source": "external_official_generator_only", "external_generator_sha256": sha256(OFFICIAL_GENERATOR), "fold_train_ids": train_rows["id"].tolist()}, checkpoint)
    latest.unlink(missing_ok=True)
    return checkpoint


@torch.inference_mode()
def predict_volume(generator: nn.Module, volume_xyz: np.ndarray, device: torch.device, image_size: int = 256, batch_size: int = 8, amp: bool = True) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for start in range(0, volume_xyz.shape[2], batch_size):
        end = min(start + batch_size, volume_xyz.shape[2])
        planes = np.stack([norm_hu(volume_xyz[:, :, z]) for z in range(start, end)], axis=0)
        batch = torch.from_numpy(planes[:, None]).float()
        if batch.shape[-2:] != (image_size, image_size):
            batch = F.interpolate(batch, size=(image_size, image_size), mode="bilinear", align_corners=False)
        with generator_autocast_context(device, amp):
            prediction = generator(batch.to(device, non_blocking=True)).float().cpu()
        if prediction.shape[-2:] != volume_xyz.shape[:2]:
            prediction = F.interpolate(prediction, size=volume_xyz.shape[:2], mode="bilinear", align_corners=False)
        pieces.append(prediction[:, 0].numpy())
    return (np.clip(np.transpose(np.concatenate(pieces, axis=0), (1, 2, 0)), -1.0, 1.0) + 1.0) * 0.5 * (HU_HIGH - HU_LOW) + HU_LOW


def preprocess_scta(volume_xyz: np.ndarray, spacing_xyz: tuple[float, float, float]) -> np.ndarray:
    volume_xyz = np.clip(np.asarray(volume_xyz, dtype=np.float32), *GEN_CLIP_HU)
    factors = tuple(float(spacing) / 1.5 for spacing in spacing_xyz)
    native_target_xyz = tuple(max(1, int(round(target * 1.5 / spacing))) for target, spacing in zip((TARGET_SHAPE_DHW[2], TARGET_SHAPE_DHW[1], TARGET_SHAPE_DHW[0]), spacing_xyz))
    slices = []
    for current, wanted in zip(volume_xyz.shape, native_target_xyz):
        start = max((current - wanted) // 2, 0)
        slices.append(slice(start, start + min(current, wanted)))
    volume_xyz = volume_xyz[tuple(slices)]
    if not all(abs(factor - 1.0) < 1e-3 for factor in factors):
        from scipy.ndimage import zoom
        volume_xyz = zoom(volume_xyz, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
    volume_dhw = np.transpose(volume_xyz, (2, 1, 0))
    volume_dhw = (volume_dhw - float(volume_dhw.mean(dtype=np.float64))) / max(float(volume_dhw.std(dtype=np.float64)), 1e-6)
    return np.nan_to_num(crop_or_pad_center(volume_dhw, TARGET_SHAPE_DHW), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def generate_fold_cache(generator_checkpoint: Path, all_rows: pd.DataFrame, fold_item: dict[str, object], fold_dir: Path, device: torch.device) -> tuple[Path, Path, dict[str, int]]:
    (fold_dir / "cache").mkdir(parents=True, exist_ok=True)
    ncct_path = fold_dir / "cache/ncct.npy"
    scta_path = fold_dir / "cache/scta.npy"
    meta_path = fold_dir / "cache/metadata.json"
    id_to_index = {str(case_id): index for index, case_id in enumerate(all_rows["id"].tolist())}
    train_ids = [str(value) for value in fold_item["train_ids"]]
    test_ids = [str(value) for value in fold_item["test_ids"]]
    if ncct_path.is_file() and scta_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("generator_checkpoint_sha256") == sha256(generator_checkpoint) and meta.get("ids") == all_rows["id"].tolist():
            return ncct_path, scta_path, id_to_index
    ncct = np.lib.format.open_memmap(ncct_path, mode="w+", dtype=np.float16, shape=(len(all_rows), 1, *TARGET_SHAPE_DHW))
    scta = np.lib.format.open_memmap(scta_path, mode="w+", dtype=np.float16, shape=(len(all_rows), 1, *TARGET_SHAPE_DHW))
    state = torch.load(str(generator_checkpoint), map_location="cpu", weights_only=False)
    generator = Generator(1, 1).to(device)
    generator.load_state_dict(state["generator"], strict=True)
    generator.eval()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    allowed_test = set(test_ids)
    started = time.time()
    for index, row in all_rows.iterrows():
        case_id = str(row["id"])
        plain = nib.as_closest_canonical(nib.load(str(row["plain_path"]), mmap=True))
        volume = np.asarray(plain.dataobj, dtype=np.float32)
        ncct[index, 0] = preprocess_ncct(Path(row["plain_path"]))[0]
        scta[index, 0] = preprocess_scta(predict_volume(generator, volume, device, amp=amp), tuple(float(value) for value in plain.header.get_zooms()[:3]))
        print(f"fold cache {index + 1}/{len(all_rows)} {case_id} source=NCCT_ONLY test={case_id in allowed_test}", flush=True)
    ncct.flush()
    scta.flush()
    meta = {"status": "COMPLETE", "ids": all_rows["id"].tolist(), "train_ids": train_ids, "test_ids": test_ids, "generator_checkpoint_sha256": sha256(generator_checkpoint), "source_contract": "generator reads NCCT only; no CTA files opened during cache generation", "elapsed_sec": time.time() - started, "shape": list(ncct.shape), "dtype": "float16"}
    write_json(meta_path, meta)
    return ncct_path, scta_path, id_to_index


def train_classifier(mode: str, fold_item: dict[str, object], fold_dir: Path, ncct_path: Path, scta_path: Path, all_rows: pd.DataFrame, device: torch.device, epochs: int = 20, seed: int = 0) -> Path:
    model_name = "r1_scta_only" if mode == "R1" else "r2_ncct_scta_fusion"
    model_dir = fold_dir / model_name
    checkpoint = model_dir / "final.pt"
    prediction_path = model_dir / "test_predictions.csv"
    if checkpoint.is_file() and prediction_path.is_file():
        return prediction_path
    seed_everything(seed)
    ncct = np.load(ncct_path, mmap_mode="r")
    scta = np.load(scta_path, mmap_mode="r")
    id_index = {str(value): index for index, value in enumerate(all_rows["id"].tolist())}
    train_indices = [id_index[str(value)] for value in fold_item["train_ids"]]
    test_indices = [id_index[str(value)] for value in fold_item["test_ids"]]
    train_rows = all_rows.iloc[train_indices].reset_index(drop=True)
    test_rows = all_rows.iloc[test_indices].reset_index(drop=True)
    fusion = mode == "R2"
    train_ncct = ncct[train_indices] if fusion else None
    test_ncct = ncct[test_indices] if fusion else None
    train_scta = scta[train_indices]
    test_scta = scta[test_indices]
    train_dataset = CacheDataset(train_ncct, train_scta, train_rows["label"].to_numpy(), fusion, True, seed)
    test_dataset = CacheDataset(test_ncct, test_scta, test_rows["label"].to_numpy(), fusion, False, seed + 1)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0, pin_memory=True, generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    backbone = build_backbone()
    model: nn.Module = FusionClassifier(backbone) if fusion else SctaClassifier(backbone)
    model = model.to(device)
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 8e-6}, {"params": model.head.parameters(), "lr": 2e-4}], weight_decay=0.05)
    model_dir.mkdir(parents=True, exist_ok=True)
    latest = model_dir / "latest.pt"
    start_epoch = 1
    if latest.is_file():
        state = torch.load(str(latest), map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
    config = {"status": "RUNNING", "mode": mode, "fold": int(fold_item["fold"]), "epochs": epochs, "batch_size": 4, "seed": seed, "device": physical_device_record(device), "outer_test_not_used_for_training_or_selection": True, "official_flexict_sha256": sha256(OFFICIAL_FLEXICT), "source_scta_cache": str(scta_path)}
    write_json(model_dir / "config.json", config)
    for epoch in range(start_epoch, epochs + 1):
        scale = lr_scale(epoch)
        optimizer.param_groups[0]["lr"] = 8e-6 * scale
        optimizer.param_groups[1]["lr"] = 2e-4 * scale
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if fusion:
                x_ncct, x_scta, labels = batch
                x_ncct = x_ncct.to(device, non_blocking=True)
                x_scta = x_scta.to(device, non_blocking=True)
            else:
                x_scta, labels = batch
            x_scta = x_scta.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast_context(device):
                logits = model(x_ncct, x_scta) if fusion else model(x_scta)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().float().cpu()))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr_backbone": optimizer.param_groups[0]["lr"], "lr_head": optimizer.param_groups[1]["lr"]}
        with (model_dir / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        if epoch % 5 == 0 or epoch == epochs:
            torch.save({"epoch": epoch, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "optimizer": optimizer.state_dict(), "config": config}, latest)
        print(f"fold {fold_item['fold']} {mode} epoch {epoch}/{epochs} loss={record['train_loss']:.6f}", flush=True)
    torch.save({"epoch": epochs, "epochs_completed": epochs, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "config": config}, checkpoint)
    latest.unlink(missing_ok=True)
    model.eval()
    probabilities: list[float] = []
    with torch.inference_mode():
        for batch in test_loader:
            if fusion:
                x_ncct, x_scta, _ = batch
                logits = model(x_ncct.to(device, non_blocking=True), x_scta.to(device, non_blocking=True))
            else:
                x_scta, _ = batch
                logits = model(x_scta.to(device, non_blocking=True))
            probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    output = test_rows[["id", "patient_group", "label", "equipment", "spacing_z_nifti"]].copy()
    output["probability"] = np.asarray(probabilities, dtype=np.float64)
    output["prediction"] = (output["probability"] >= 0.5).astype(np.int64)
    output.to_csv(prediction_path, index=False)
    metrics = classification_metrics(output["label"].to_numpy(), output["probability"].to_numpy(), 0.5)
    write_json(model_dir / "metrics.json", {"status": "COMPLETE", "metrics_threshold_0_5": metrics, "prediction_csv": str(prediction_path), "outer_test_case_ids": output["id"].tolist()})
    return prediction_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator-epochs", type=int, default=2)
    parser.add_argument("--classifier-epochs", type=int, default=20)
    parser.add_argument("--generator-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.generator_epochs != 2 or args.classifier_epochs != 20:
        raise ValueError("E04 fixed fold-safe budgets are generator=2 and classifier=20")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    fold_item = read_manifest(args.fold)
    all_rows = table_rows()
    train_rows = all_rows[all_rows["id"].isin(fold_item["train_ids"])].copy().reset_index(drop=True)
    if len(train_rows) != 128 or len(fold_item["test_ids"]) != 32:
        raise RuntimeError("fold is not 128/32")
    fold_dir = E04_DIR / "runs/G1_fold_safe_cv" / f"fold{args.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    write_json(fold_dir / "fold_config.json", {"fold": args.fold, "train_ids": fold_item["train_ids"], "test_ids": fold_item["test_ids"], "train_n": len(train_rows), "test_n": len(fold_item["test_ids"]), "seed": args.seed, "device": physical_device_record(device), "external_generator_sha256": sha256(OFFICIAL_GENERATOR), "official_flexict_sha256": sha256(OFFICIAL_FLEXICT), "fixed_budgets": {"generator_epochs": args.generator_epochs, "classifier_epochs": args.classifier_epochs}})
    started = time.time()
    generator_checkpoint = train_fold_generator(train_rows, fold_dir, device, args.generator_epochs, args.generator_batch_size, args.seed + args.fold)
    ncct_path, scta_path, _ = generate_fold_cache(generator_checkpoint, all_rows, fold_item, fold_dir, device)
    train_classifier("R1", fold_item, fold_dir, ncct_path, scta_path, all_rows, device, args.classifier_epochs, args.seed)
    train_classifier("R2", fold_item, fold_dir, ncct_path, scta_path, all_rows, device, args.classifier_epochs, args.seed)
    write_json(fold_dir / "status.json", {"status": "COMPLETE", "fold": args.fold, "elapsed_sec": time.time() - started, "generator_checkpoint": str(generator_checkpoint), "cache": {"ncct": str(ncct_path), "scta": str(scta_path)}, "device": physical_device_record(device), "source_contract": "strict fold-safe generator train and NCCT-only sCTA inference"})
    print(json.dumps({"status": "COMPLETE", "fold": args.fold, "elapsed_sec": time.time() - started}, indent=2), flush=True)


if __name__ == "__main__":
    main()
