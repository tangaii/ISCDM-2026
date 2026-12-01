"""Fold-isolated CTA-teacher distillation for NCCT+sCTA diagnosis.

The teacher sees real CTA only from the outer training partition.  The student
sees NCCT and the fold-specific synthetic CTA.  Augmentation is applied to the
paired student modalities first and delta is recomputed from that pair.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiment import CACHE, RUNS, dev_cases, folds, save_checkpoint, sha256, write_csv, write_json
from flexict_cv import autocast_context, classification_metrics, maybe_bootstrap_auc
from scta_classify import build_backbone
from train_classifier import DeltaFusionClassifier, domain_augment


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = build_backbone()
        self.head = nn.Sequential(nn.LayerNorm(864), nn.Linear(864, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 1))

    def forward_features(self, volume):
        feature = self.backbone(volume)["cls_token"]
        return self.head(feature).squeeze(1), feature

    def forward(self, volume):
        return self.forward_features(volume)[0]


class Student(DeltaFusionClassifier):
    def __init__(self):
        super().__init__(build_backbone())
        self.feature_projection = nn.Sequential(nn.LayerNorm(1728), nn.Linear(1728, 864))

    def forward_features(self, ncct, scta, delta):
        ncct_features = self.backbone(ncct)["cls_token"]
        scta_features = self.backbone(scta)["cls_token"]
        base = torch.cat((ncct_features, scta_features), dim=1)
        pooled_delta = self.delta_pool(delta).flatten(1)
        residual = self.delta_projection(pooled_delta) * self.delta_gate(base)
        logits = self.head(torch.cat((base, residual), dim=1)).squeeze(1)
        return logits, self.feature_projection(base)


class FoldTrainDataset(Dataset):
    def __init__(self, fold: int, ids: list[str], cases: dict, augment: bool, seed: int, cache_name: str, teacher_cache_name: str):
        self.fold = fold
        self.ids = ids
        self.cases = cases
        self.augment = augment
        self.seed = seed
        self.ncct = CACHE / "classifier_ncct"
        self.scta = CACHE / cache_name / f"fold{fold}" / "classifier"
        self.teacher = CACHE / teacher_cache_name / f"fold{fold}" / "teacher_real"

    def __len__(self):
        return len(self.ids)

    def set_epoch(self, epoch: int):
        self.seed = self.seed + epoch * 100003

    def __getitem__(self, index):
        case_id = self.ids[index]
        ncct_values = np.load(self.ncct / f"{case_id}.npy", mmap_mode="r")
        scta_values = np.load(self.scta / f"{case_id}.npy", mmap_mode="r")
        teacher_values = np.load(self.teacher / f"{case_id}.npy", mmap_mode="r")
        ncct = torch.from_numpy(np.array(ncct_values[0], dtype=np.float32, order="C", copy=True))
        scta = torch.from_numpy(np.array(scta_values[0], dtype=np.float32, order="C", copy=True))
        delta = torch.from_numpy(np.array((scta_values[1].astype(np.float32) - ncct_values[1].astype(np.float32)) / 2000.0, dtype=np.float32, order="C", copy=True)).clamp(-2.0, 2.0)
        real_cta = torch.from_numpy(np.array(teacher_values[0], dtype=np.float32, order="C", copy=True))
        if self.augment:
            generator = torch.Generator().manual_seed(self.seed + index)
            # Every modality follows the same spatial and acquisition transform.
            ncct, scta, real_cta = domain_augment([ncct, scta, real_cta], generator)
            delta = ((scta - ncct) * 0.5).clamp(-2.0, 2.0)
        label = torch.tensor(float(self.cases[case_id]["label"]))
        return ncct.unsqueeze(0), scta.unsqueeze(0), delta.unsqueeze(0), real_cta.unsqueeze(0), label


class FusionEvalDataset(Dataset):
    def __init__(self, fold: int, ids: list[str], cases: dict, cache_name: str):
        self.ids, self.cases = ids, cases
        self.ncct = CACHE / "classifier_ncct"
        self.scta = CACHE / cache_name / f"fold{fold}" / "classifier"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        case_id = self.ids[index]
        ncct = np.load(self.ncct / f"{case_id}.npy", mmap_mode="r")
        scta = np.load(self.scta / f"{case_id}.npy", mmap_mode="r")
        a = torch.from_numpy(np.array(ncct[0], dtype=np.float32, order="C", copy=True))
        b = torch.from_numpy(np.array(scta[0], dtype=np.float32, order="C", copy=True))
        delta = torch.from_numpy(np.array((scta[1].astype(np.float32) - ncct[1].astype(np.float32)) / 2000.0, dtype=np.float32, order="C", copy=True)).clamp(-2.0, 2.0)
        return a.unsqueeze(0), b.unsqueeze(0), delta.unsqueeze(0), torch.tensor(float(self.cases[case_id]["label"]))


def teacher_loss(logits, labels):
    return F.binary_cross_entropy_with_logits(logits.float(), labels)


def kd_loss(student_logits, teacher_logits, temperature=2.0):
    student_pair = torch.stack((student_logits / temperature, -student_logits / temperature), dim=1)
    teacher_pair = torch.stack((teacher_logits / temperature, -teacher_logits / temperature), dim=1)
    return F.kl_div(F.log_softmax(student_pair, dim=1), F.softmax(teacher_pair.detach(), dim=1), reduction="batchmean") * temperature**2


@torch.inference_mode()
def predict_student(model, loader, device):
    model.eval()
    probabilities = []
    for ncct, scta, delta, _ in loader:
        with autocast_context(device):
            logits, _ = model.forward_features(ncct.to(device), scta.to(device), delta.to(device))
        probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return np.asarray(probabilities, dtype=np.float64)


def train_fold(fold: int, device: torch.device, teacher_epochs: int, student_epochs: int, batch_size: int, workers: int, seed: int, cache_name: str, teacher_cache_name: str, out_root: Path):
    cases = dev_cases()
    _, train_ids, held_ids = folds(cases)[fold - 1]
    cache = CACHE / cache_name / f"fold{fold}" / "classifier/metadata.json"
    real = CACHE / teacher_cache_name / f"fold{fold}" / "teacher_real/metadata.json"
    if not cache.exists() or not real.exists():
        raise RuntimeError(f"fold {fold} cache is incomplete: {cache} {real}")
    out = out_root / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    loader_dataset = FoldTrainDataset(fold, train_ids, cases, True, seed, cache_name, teacher_cache_name)
    loader = DataLoader(loader_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=False, generator=torch.Generator().manual_seed(seed))
    teacher = Teacher().to(device)
    teacher_optimizer = torch.optim.AdamW(teacher.parameters(), lr=8e-6, weight_decay=0.05)
    teacher_history = []
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, teacher_epochs + 1):
        loader_dataset.set_epoch(epoch)
        teacher.train()
        losses = []
        for _, _, _, real_cta, labels in loader:
            teacher_optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                logits = teacher(real_cta.to(device, non_blocking=True))
                loss = teacher_loss(logits, labels.to(device, non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            teacher_optimizer.step()
            losses.append(float(loss.detach().float().cpu()))
        teacher_history.append({"epoch": epoch, "loss": float(np.mean(losses))})
        print(f"G4 fold={fold} teacher epoch={epoch}/{teacher_epochs} loss={teacher_history[-1]['loss']:.6f}", flush=True)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    student = Student().to(device)
    student_optimizer = torch.optim.AdamW(student.parameters(), lr=8e-6, weight_decay=0.05)
    student_history = []
    for epoch in range(1, student_epochs + 1):
        loader_dataset.set_epoch(100 + epoch)
        student.train()
        losses = []
        components = []
        for ncct, scta, delta, real_cta, labels in loader:
            student_optimizer.zero_grad(set_to_none=True)
            ncct, scta, delta, real_cta, labels = (v.to(device, non_blocking=True) for v in (ncct, scta, delta, real_cta, labels))
            with autocast_context(device):
                teacher_logits, teacher_features = teacher.forward_features(real_cta)
                student_logits, student_features = student.forward_features(ncct, scta, delta)
                bce = F.binary_cross_entropy_with_logits(student_logits.float(), labels)
                kd = kd_loss(student_logits.float(), teacher_logits.float())
                feat = (1.0 - F.cosine_similarity(student_features.float(), teacher_features.float().detach(), dim=1)).mean()
                loss = bce + 0.5 * kd + 0.1 * feat
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            student_optimizer.step()
            losses.append(float(loss.detach().float().cpu()))
            components.append((float(bce.detach().float().cpu()), float(kd.detach().float().cpu()), float(feat.detach().float().cpu())))
        mean_components = np.asarray(components).mean(axis=0).tolist()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "bce": mean_components[0], "kd": mean_components[1], "feature": mean_components[2]}
        student_history.append(row)
        print(f"G4 fold={fold} student epoch={epoch}/{student_epochs} loss={row['loss']:.6f} bce={row['bce']:.6f} kd={row['kd']:.6f} feat={row['feature']:.6f}", flush=True)
    held_loader = DataLoader(FusionEvalDataset(fold, held_ids, cases, cache_name), batch_size=2, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=False)
    probability = predict_student(student, held_loader, device)
    labels = np.asarray([cases[i]["label"] for i in held_ids], dtype=np.int64)
    metrics = classification_metrics(labels, probability, threshold=0.5)
    checkpoint = out / "student_kd_final.pt"
    save_checkpoint(checkpoint, {"model": student.state_dict(), "teacher": teacher.state_dict(), "fold": fold, "train_ids": train_ids, "held_ids": held_ids, "teacher_epochs": teacher_epochs, "student_epochs": student_epochs, "batch_size": batch_size, "inference_batch_size": 2, "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES")})
    records = [{"id": i, "patient_group": cases[i]["patient_group"], "label": int(cases[i]["label"]), "equipment": cases[i]["equipment"], "spacing_z_nifti": float(cases[i]["plain"]["canonical_spacing_mm"][2]), "probability": float(p)} for i, p in zip(held_ids, probability)]
    write_csv(out / "student_predictions.csv", records)
    write_json(out / "metrics.json", {"status": "COMPLETE", "fold": fold, "train_n": len(train_ids), "held_n": len(held_ids), "teacher_history": teacher_history, "student_history": student_history, "metrics": metrics, "bootstrap_auc": maybe_bootstrap_auc(labels, probability, seed=fold, n_boot=1000), "checkpoint_sha256": sha256(checkpoint), "cache_metadata_sha256": sha256(cache), "real_cta_cache_metadata_sha256": sha256(real), "elapsed_seconds": time.monotonic() - started, "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"), "amp": amp})
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--teacher-epochs", type=int, default=4)
    parser.add_argument("--student-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--cache-name", default="G4_fold_safe_cv")
    parser.add_argument("--teacher-cache-name", default="G4_cta_teacher_kd")
    parser.add_argument("--out-root", type=Path, default=RUNS / "G4_cta_teacher_kd")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(4)
    train_fold(args.fold, device, args.teacher_epochs, args.student_epochs, args.batch_size, args.workers, args.seed + args.fold, args.cache_name, args.teacher_cache_name, args.out_root)


if __name__ == "__main__":
    main()
