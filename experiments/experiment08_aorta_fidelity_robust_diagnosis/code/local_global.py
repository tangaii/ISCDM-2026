"""Two-stage high-resolution and full-scan patient feature fusion."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from common import E07, FLEXICT, G1, REFINERS, ROOT, Stop, STOP_TRAIN_AT
from common import amp, atomic_json, cases, drop_cache, read_json, test_case_ids_without_labels
from common import torch_runtime, write_csv
from classification_metrics import metrics, score
from delta_fusion import load_local
from prepare_classifier import cache_path, lineage
from train_classifier import model_inputs
from ctagan_core import sha256
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FEATURES = E07 / "runs/G5_diagnosis/features_g4b"
TEST_FEATURES = ROOT / "runs/G4_local_global/global_features"
MODEL_DIGESTS = {}


def model_digest(path):
    key = str(Path(path).resolve())
    if key not in MODEL_DIGESTS:
        MODEL_DIGESTS[key] = sha256(Path(key))
    return MODEL_DIGESTS[key]


class LocalGlobalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_projection = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 256), nn.GELU(), nn.Dropout(0.15))
        self.global_projection = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 256), nn.GELU(), nn.Dropout(0.15))
        self.attention_v = nn.Linear(256, 128)
        self.attention_u = nn.Linear(256, 128)
        self.attention_score = nn.Linear(128, 1)
        self.gate = nn.Sequential(nn.Linear(512, 256), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.30), nn.Linear(256, 1))

    def forward(self, local, global_features):
        local = self.local_projection(local)
        windows = self.global_projection(global_features)
        scores = self.attention_score(torch.tanh(self.attention_v(windows)) *
                                      torch.sigmoid(self.attention_u(windows))).squeeze(1)
        global_ = (torch.softmax(scores, dim=0)[:, None] * windows).sum(0, keepdim=True)
        gate = self.gate(torch.cat((local, global_), dim=1))
        return self.head(gate * local + (1 - gate) * global_).squeeze(1)


def local_path(split, case_id):
    return ROOT / "runs/G4_local_global/features" / split / f"{case_id}.npy"


def global_features(split, case_id):
    feature_root = TEST_FEATURES if split == "test" else FEATURES
    path = feature_root / split / "ncct" / f"{case_id}.npy"
    if not path.is_file():
        raise FileNotFoundError(path)
    metadata = read_json(path.with_suffix(".json"))
    signature = metadata.get("signature", {})
    if (metadata.get("status") != "COMPLETE"
            or metadata.get("feature_sha256") != sha256(path)
            or signature.get("case_id") != case_id
            or signature.get("generator_sha256") != model_digest(G1)
            or signature.get("refiner_sha256") != model_digest(REFINERS["C"])
            or signature.get("encoder_sha256") != model_digest(FLEXICT)):
        raise ValueError(f"wrong global feature lineage for {case_id}")
    features = np.load(path, mmap_mode="r", allow_pickle=False)
    if split == "test" and features.ndim == 2:
        features = features[None]
    if features.ndim != 3 or features.shape[1] == 0 or features.shape[2] != 1792:
        raise ValueError(f"unexpected global feature shape for {case_id}: {features.shape}")
    return features


def extract_local(model_path, model, split, device):
    rows = test_case_ids_without_labels() if split == "test" else cases(split)
    checkpoint_sha = model_digest(model_path)
    out = ROOT / "runs/G4_local_global/features" / split
    out.mkdir(parents=True, exist_ok=True)
    for number, row in enumerate(rows, 1):
        target = local_path(split, row["id"])
        if target.is_file():
            record = read_json(target.with_suffix(".json"))
            if record.get("local_checkpoint_sha256") == checkpoint_sha:
                continue
        ncct = cache_path(split, "NCCT", row["id"])
        scta = cache_path(split, "C", row["id"])
        metadata = read_json(ncct.with_suffix(".json"))
        inputs = model_inputs((row, ncct, scta, metadata["bounds_dhw"],
                               metadata["spacing_xyz"][2]), device)
        with torch.inference_mode(), amp(device):
            vector = model.features(*(value[None] for value in inputs)).float().cpu().numpy()[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{__import__('os').getpid()}.tmp.npy")
        np.save(temporary, vector.astype(np.float32), allow_pickle=False)
        temporary.replace(target)
        atomic_json(target.with_suffix(".json"), {"case_id": row["id"], "split": split,
                    "local_checkpoint_sha256": checkpoint_sha,
                    "ncct_cache_sha256": metadata.get("cache_sha256") or sha256(ncct),
                    "scta_cache_sha256": read_json(scta.with_suffix(".json")).get("cache_sha256") or sha256(scta),
                    "feature_shape": list(vector.shape)})
        del vector, inputs
        drop_cache(ncct)
        drop_cache(scta)
        if number == 1 or number % 20 == 0:
            print({"stage": "local_features", "split": split, "cases": number,
                   "total": len(rows)}, flush=True)


def val_predictions(model, rows, device):
    model.eval()
    output = []
    for row in rows:
        local = torch.from_numpy(np.load(local_path("val", row["id"]),
                                         mmap_mode="r").astype(np.float32))[None].to(device)
        global_ = torch.from_numpy(global_features("val", row["id"])[0].astype(np.float32)).to(device)
        with torch.inference_mode(), amp(device):
            probability = float(torch.sigmoid(model(local, global_).float()).item())
        output.append({"case_id": row["id"], "label": int(row["label"]), "probability": probability})
    return output


def predict_split(model, split, rows, device):
    model.eval()
    output = []
    for row in rows:
        local = torch.from_numpy(np.load(local_path(split, row["id"]),
                                         mmap_mode="r").astype(np.float32))[None].to(device)
        global_ = torch.from_numpy(global_features(split, row["id"])[0].astype(np.float32)).to(device)
        with torch.inference_mode(), amp(device):
            probability = float(torch.sigmoid(model(local, global_).float()).item())
        output.append({"case_id": row["id"], "label": int(row["label"]), "probability": probability})
    return output


def run(args):
    device = torch.device(args.device)
    torch_runtime()
    output = args.output_dir
    if args.evaluate_only:
        state = torch.load(output / "best.pt", map_location=device, weights_only=False)
        fusion = LocalGlobalFusion().to(device)
        fusion.load_state_dict(state["model"], strict=True)
        test_rows = cases("test")
        predictions = predict_split(fusion, "test", test_rows, device)
        result = metrics([row["label"] for row in predictions],
                         [row["probability"] for row in predictions])
        write_csv(output / "test_predictions.csv", predictions)
        atomic_json(output / "test_metrics.json", {"status": "COMPLETE", "metrics": result,
                    "evaluation_role": "permitted old-Test200 development tuning"})
        return
    local_checkpoint = args.local_checkpoint.resolve()
    expected = lineage("C", model_digest(G1), model_digest(REFINERS["C"]))
    local, _ = load_local(local_checkpoint, device, expected)
    if args.prepare_test_only:
        extract_local(local_checkpoint, local, "test", device)
        return
    extract_local(local_checkpoint, local, "train", device)
    extract_local(local_checkpoint, local, "val", device)
    if args.prepare_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    signature = {"local_checkpoint_sha256": model_digest(local_checkpoint), "lineage": expected,
                 "global_encoder_sha256": model_digest(FLEXICT), "global_refiner_sha256": model_digest(REFINERS["C"]),
                 "global_feature_root": str(FEATURES), "training_n": 158,
                 "epochs": args.epochs, "seed": 1208, "staged_frozen_local_backbone": True}
    atomic_json(output / "config.json", signature)
    fusion = LocalGlobalFusion().to(device)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=2e-4, weight_decay=0.05)
    train, val = cases("train"), cases("val")
    latest = output / "latest.pt"
    start_epoch, earlier_seconds, history, best = 1, 0.0, [], None
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved.get("signature") != signature:
            raise ValueError("latest checkpoint signature differs from this run")
        fusion.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["completed_epoch"]) + 1
        earlier_seconds = float(saved["seconds"])
        history, best = saved["history"], saved["best"]
    started = time.monotonic()

    def elapsed():
        return earlier_seconds + time.monotonic() - started

    def save_latest(completed_epoch):
        temporary = output / ".latest.pt.tmp"
        torch.save({"signature": signature, "model": fusion.state_dict(),
                    "optimizer": optimizer.state_dict(), "completed_epoch": completed_epoch,
                    "seconds": elapsed(), "history": history, "best": best}, temporary)
        temporary.replace(latest)

    stop = Stop(STOP_TRAIN_AT)
    for epoch in range(start_epoch, args.epochs + 1):
        fusion.train()
        order = np.random.default_rng(1208 + epoch).permutation(len(train))
        total = 0.0
        for index in order:
            row = train[index]
            local_ = torch.from_numpy(np.load(local_path("train", row["id"]),
                                              mmap_mode="r").astype(np.float32))[None].to(device)
            values = global_features("train", row["id"])
            variant = int(np.random.default_rng([1208, epoch, int(index)]).integers(values.shape[0]))
            global_ = torch.from_numpy(values[variant].astype(np.float32)).to(device)
            label = torch.tensor([float(row["label"])], device=device)
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                logit = fusion(local_, global_)
            loss = F.binary_cross_entropy_with_logits(logit.float().reshape(1), label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
        predictions = val_predictions(fusion, val, device)
        result = metrics([r["label"] for r in predictions], [r["probability"] for r in predictions])
        record = {"epoch": epoch, "train_bce_sum": total, "val40": result}
        history.append(record)
        if best is None or score(result) > best["score"]:
            best = {"epoch": epoch, "score": score(result), "metrics": result}
            write_csv(output / "val_predictions.csv", predictions)
            temporary = output / ".best.pt.tmp"
            torch.save({"signature": signature, "model": fusion.state_dict(), "best": best}, temporary)
            temporary.replace(output / "best.pt")
        atomic_json(output / "progress.json", {"epoch_or_step": f"epoch={epoch}",
                    "seconds": elapsed(), **record})
        if epoch % 5 == 0:
            save_latest(epoch)
            print(record, flush=True)
        if stop:
            save_latest(epoch)
            break
    if not latest.is_file() or start_epoch + len(history) - 1 < args.epochs:
        save_latest(history[-1]["epoch"])
    atomic_json(output / "training.json", {"status": "COMPLETE" if history[-1]["epoch"] == args.epochs else "PARTIAL",
                "epochs": len(history), "seconds": elapsed(),
                "best": best, "history": history})
    if args.evaluate_test and len(history) == args.epochs:
        state = torch.load(output / "best.pt", map_location=device, weights_only=False)
        fusion.load_state_dict(state["model"], strict=True)
        test_rows = cases("test")
        predictions = predict_split(fusion, "test", test_rows, device)
        result = metrics([row["label"] for row in predictions],
                         [row["probability"] for row in predictions])
        write_csv(output / "test_predictions.csv", predictions)
        atomic_json(output / "test_metrics.json", {"status": "COMPLETE", "metrics": result,
                    "evaluation_role": "permitted old-Test200 development tuning"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/G4_local_global/fusion_C")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepare-test-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
