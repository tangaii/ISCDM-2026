"""Self-contained NCCT-only submission inference using the frozen local bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import nibabel as nib
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))

from pipeline import (  # noqa: E402
    WINDOW_NCCT, WINDOW_SCTA, canonical_ncct, classifier_views,
    generate_cta, load_generator, restore_nifti,
)

sys.path.insert(0, str(HERE.parent / "vendor/flexict"))
from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS  # noqa: E402
from flexi_ct.models import flexi_ct_backbone_base  # noqa: E402


PLAIN_SUFFIX = "_plain_0000.nii.gz"


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
        self.backbone.patch_embed_3D.set_patch_size(16)
        self.backbone.patch_size = 16

    def forward(self, volume):
        return {"cls_token": self.backbone(volume, is_training=True)["x_norm_clstoken"]}


class SctaClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.head = nn.Sequential(nn.LayerNorm(864), nn.Linear(864, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 1))

    def forward(self, scta):
        return self.head(self.backbone(scta)["cls_token"]).squeeze(1)


class DeltaFusionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.delta_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        self.delta_projection = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.15))
        self.delta_gate = nn.Sequential(nn.Linear(1728, 64), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 1))

    def forward(self, ncct, scta, delta):
        ncct_features = self.backbone(ncct)["cls_token"]
        scta_features = self.backbone(scta)["cls_token"]
        base = torch.cat((ncct_features, scta_features), dim=1)
        residual = self.delta_projection(self.delta_pool(delta).flatten(1)) * self.delta_gate(base)
        return self.head(torch.cat((base, residual), dim=1)).squeeze(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def case_files(plain_dir: Path):
    found = {}
    for path in sorted(plain_dir.glob(f"*{PLAIN_SUFFIX}")):
        case_id = path.name[:-len(PLAIN_SUFFIX)]
        if not case_id or case_id in found or not re.fullmatch(r"[A-Za-z0-9-]+", case_id):
            raise ValueError(f"invalid or duplicate case ID derived from {path.name}")
        found[case_id] = path
    if not found:
        raise FileNotFoundError(f"no {PLAIN_SUFFIX} inputs found in {plain_dir}")
    return found


def build_classifier(checkpoint: Path, mode: str, device: torch.device):
    model = SctaClassifier() if mode == "scta" else DeltaFusionClassifier()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model


def predict_probability(model, mode: str, ncct_xyz: np.ndarray, scta_xyz: np.ndarray, spacing, device):
    ncct_norm, ncct_raw, _ = classifier_views(ncct_xyz, spacing, WINDOW_NCCT)
    scta_norm, scta_raw, _ = classifier_views(scta_xyz, spacing, WINDOW_SCTA)
    a = torch.from_numpy(np.ascontiguousarray(ncct_norm, dtype=np.float32))[None, None].to(device)
    b = torch.from_numpy(np.ascontiguousarray(scta_norm, dtype=np.float32))[None, None].to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
        if mode == "scta":
            logits = model(b)
        else:
            delta = np.clip((scta_raw.astype(np.float32) - ncct_raw.astype(np.float32)) / 2000.0, -2.0, 2.0)
            c = torch.from_numpy(np.ascontiguousarray(delta))[None, None].to(device)
            logits = model(a, b, c)
        return float(torch.sigmoid(logits.float()).item())


def infer_case(case_id, source, model, generator, classifier_mode, output_dir, device, generator_batch, threshold, output_name=None):
    original, ncct_xyz, spacing = canonical_ncct(source)
    scta_xyz = generate_cta(generator, ncct_xyz, device, generator_batch, ("direct",), amp=True)["direct"]
    if scta_xyz.shape != ncct_xyz.shape or not np.isfinite(scta_xyz).all():
        raise ValueError(f"generated CTA shape or finite-value failure for {case_id}")
    output_path = output_dir / (output_name or f"{case_id}_scta.nii.gz")
    restore_nifti(original, scta_xyz, output_path)
    reloaded = nib.load(output_path)
    if reloaded.shape != original.shape or not np.allclose(reloaded.affine, original.affine, atol=1e-5):
        raise ValueError(f"saved CTA geometry mismatch for {case_id}")
    saved = np.asarray(reloaded.dataobj, dtype=np.float32)
    if not np.isfinite(saved).all() or float(saved.min()) < -1024.1 or float(saved.max()) > 3071.1:
        raise ValueError(f"saved CTA value range invalid for {case_id}")
    probability = predict_probability(model, classifier_mode, ncct_xyz, scta_xyz, spacing, device)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"invalid classifier probability for {case_id}")
    return {"case_id": case_id, "probability": probability, "predicted_label": int(probability >= threshold),
            "threshold": threshold, "status": "COMPLETE",
            "plain_sha256": sha256(source), "scta_file": output_path.name}


def merge_predictions(output_dir: Path, expected_count: int):
    rows = []
    for path in sorted(output_dir.glob("shard_*_predictions.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    ids = [row["case_id"] for row in rows]
    if len(rows) != expected_count or len(set(ids)) != expected_count:
        raise RuntimeError(f"expected {expected_count} unique predictions, found {len(rows)} rows and {len(set(ids))} IDs")
    for row in rows:
        probability = float(row["probability"])
        if not np.isfinite(probability) or not 0 <= probability <= 1 or row["status"] != "COMPLETE":
            raise RuntimeError(f"invalid prediction row: {row}")
        if not (output_dir / row["scta_file"]).is_file():
            raise RuntimeError(f"missing generated volume: {row['scta_file']}")
    rows.sort(key=lambda item: item["case_id"])
    path = output_dir / "predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "probability", "predicted_label", "threshold", "status", "plain_sha256", "scta_file"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "frozen_config.json")
    parser.add_argument("--plain-dir", type=Path, required=False)
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=False)
    parser.add_argument("--output-cta", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--expected-count", type=int, default=200)
    args = parser.parse_args()
    output_dir = args.output_dir or HERE / "submission/scta"
    if args.merge:
        path = merge_predictions(output_dir, args.expected_count)
        print(json.dumps({"status": "COMPLETE", "predictions": str(path), "sha256": sha256(path)}))
        return
    if args.input_file is None and (args.shard_index is None or args.plain_dir is None):
        parser.error("provide --input-file for one case or both --plain-dir and --shard-index for batch inference")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("official_schema") != "OFFICIAL_SCHEMA_UNVERIFIED":
        raise RuntimeError("frozen config does not carry the required schema status")
    if config.get("external_evaluation_status") not in {"MODEL_FROZEN", "FROZEN_PREDICTIONS_ONLY"}:
        raise RuntimeError("frozen config is not in a valid inference state")
    generator_path = (args.config.parent / config["generator"]["checkpoint"]).resolve()
    classifier_path = (args.config.parent / config["classifier"]["checkpoint"]).resolve()
    for path, key in ((generator_path, "generator"), (classifier_path, "classifier")):
        if sha256(path) != config[key]["sha256"]:
            raise RuntimeError(f"frozen checkpoint hash mismatch for {path}")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    generator = load_generator(generator_path, device)
    classifier_mode = config["classifier"]["mode"]
    classifier = build_classifier(classifier_path, classifier_mode, device)
    if args.input_file is not None:
        source = args.input_file
        suffix = "_plain_0000.nii.gz"
        case_id = source.name[:-len(suffix)] if source.name.endswith(suffix) else source.name.removesuffix(".nii.gz").removesuffix(".nii")
        if not case_id or not re.fullmatch(r"[A-Za-z0-9-]+", case_id):
            raise ValueError(f"cannot derive a valid case ID from {source.name}")
        output_path = args.output_cta or ((args.output_dir or HERE / "submission/scta") / f"{case_id}_scta.nii.gz")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        threshold = float(config["inference"]["classifier_threshold_fixed"])
        record = infer_case(case_id, source, classifier, generator, classifier_mode, output_path.parent, device,
                            config["inference"]["generator_batch_size"], threshold, output_path.name)
        payload = {**record, "scta_path": str(output_path.resolve()), "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES")}
        json_path = args.output_json or output_path.with_suffix("").with_suffix(".json")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return
    cases = case_files(args.plain_dir)
    if len(cases) != args.expected_count:
        raise RuntimeError(f"expected {args.expected_count} NCCT-only cases, found {len(cases)}")
    ids = sorted(cases)
    start = len(ids) * args.shard_index // 2
    stop = len(ids) * (args.shard_index + 1) // 2
    shard_ids = ids[start:stop]
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.monotonic()
    for index, case_id in enumerate(shard_ids, 1):
        records.append(infer_case(case_id, cases[case_id], classifier, generator, classifier_mode,
                                  output_dir, device, config["inference"]["generator_batch_size"],
                                  float(config["inference"]["classifier_threshold_fixed"])))
        if index % 10 == 0 or index == len(shard_ids):
            print(f"shard={args.shard_index} {index}/{len(shard_ids)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    path = output_dir / f"shard_{args.shard_index}_predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"status": "COMPLETE", "shard_index": args.shard_index, "ids": shard_ids,
               "elapsed_seconds": time.monotonic() - started,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
               "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"), "predictions": str(path),
               "predictions_sha256": sha256(path)}
    (output_dir / f"shard_{args.shard_index}_run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
