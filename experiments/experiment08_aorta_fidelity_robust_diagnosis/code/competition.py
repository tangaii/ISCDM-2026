"""Frozen NCCT-only inference and actual-shape NIfTI export for E08."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from common import ROOT, Stop, amp, atomic_json, drop_cache, read_json, torch_runtime, write_csv
from delta_fusion import build_encoder, load_local
from generation import GeneratorPipeline, load_volume, prepare_low, restore, save_scta, sha256
from views import VERSION, physical_view, prepare_pair
from extract_g4_flexict_features import extract_window_features, resample_flexict
from train_window_mil import AttentionMIL
import nibabel as nib
import numpy as np
from scipy.special import expit, logit
import torch


def model_path(value):
    return (ROOT / value).resolve() if value else None


def case_id(path):
    for suffix in (".nii.gz", ".nii"):
        if path.name.lower().endswith(suffix):
            return path.name[:-len(suffix)].removesuffix("_plain_0000")
    raise ValueError(f"not a NIfTI filename: {path.name}")


def generate(pipeline, source, spacing, work, refiner, restoration):
    coarse = pipeline.coarse(source, work)
    if restoration == "coarse":
        return coarse, None, None
    if restoration not in {"full", "residual"} or refiner is None:
        raise ValueError("invalid generation mode or refiner")
    low_n = prepare_low(source, spacing, pipeline.device)
    low_c = prepare_low(coarse, spacing, pipeline.device, low_n.shape)
    refined = pipeline.refine(refiner, low_n, low_c)
    values = restore(refined, low_c, coarse, source.shape, pipeline.device, restoration)
    coarse._mmap.close()
    drop_cache(work)
    work.unlink(missing_ok=True)
    return values, low_n, refined


def physical_spacing(native_shape, native_spacing, low_shape):
    return tuple((size - 1) * step / (n - 1) if size > 1 and n > 1 else step
                 for size, step, n in zip(native_shape, native_spacing, low_shape))


def global_features(encoder, device, source, prediction, spacing, low_ncct, low_scta):
    if low_ncct is not None:
        spacing = physical_spacing(source.shape, spacing, low_ncct.shape)
        source, prediction = low_ncct * 4000 - 1000, low_scta * 4000 - 1000
    ncct = resample_flexict(source, spacing, (-1000.0, 1000.0))
    scta = resample_flexict(prediction, spacing, (-1000.0, 3000.0))
    return extract_window_features(encoder, device, ncct, scta)


@torch.inference_mode()
def local_features(model, device, source, prediction, spacing):
    n, bounds = physical_view(source, spacing)
    s, s_bounds = physical_view(prediction, spacing)
    if bounds != s_bounds:
        raise ValueError("physical classifier crops are not paired")
    inp = prepare_pair(n, s, bounds, device)
    with amp(device):
        return model.features(*(value[None] for value in inp)).float()


def calibrate(probability, spec, model_logit=None):
    slope, intercept = float(spec["slope"]), float(spec["intercept"])
    if slope <= 0 or not np.isfinite([slope, intercept]).all():
        raise ValueError("invalid positive-slope calibration parameters")
    if spec.get("input_kind") == "raw_model_logit":
        if model_logit is None or not np.isfinite(model_logit):
            raise ValueError("raw model logit is required by the frozen calibration")
        values = float(model_logit)
    else:
        values = logit(np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1 - 1e-12))
    if slope == 1.0 and intercept == 0.0:
        return np.asarray(probability, dtype=np.float64)
    return expit(slope * values + intercept)


class FrozenSystem:
    def __init__(self, config, device):
        self.device = device
        self.config = config
        self.pipeline = GeneratorPipeline(device, model_path(config["generator"]))
        self.refiner = model_path(config["refiner"])
        self.restoration = config["restoration"]
        self.version = {"protocol": VERSION, "generator_sha256": self.pipeline.generator_sha,
                        "refiner_sha256": sha256(self.refiner) if self.refiner else None,
                        "inference_batch_size": 1, "restoration": self.restoration}
        self.local = {}
        self.branches = []
        self.encoder = None
        if not config["branches"] or not np.isclose(sum(b["weight"] for b in config["branches"]), 1):
            raise ValueError("classifier weights must sum to one")
        if self.version != config["lineage"]:
            raise ValueError("frozen generation weights or configuration differ")
        for branch in config["branches"]:
            self._load_branch(branch)

    def _local_model(self, path):
        if path not in self.local:
            self.local[path], _ = load_local(path, self.device, self.version)
        return path

    def _load_branch(self, branch):
        path = model_path(branch["checkpoint"])
        if branch["weight"] < 0:
            raise ValueError("negative classifier blend weight")
        kind = branch["kind"]
        if kind == "local":
            self.branches.append((kind, branch["weight"], self._local_model(path), None))
            return
        if self.encoder is None:
            encoder_path = model_path(self.config["global_encoder"])
            self.encoder_sha = sha256(encoder_path)
            self.encoder = build_encoder(True, encoder_path).to(self.device).eval()
        state = torch.load(path, map_location="cpu", weights_only=False)
        signature = state["signature"]
        if kind == "staged":
            from local_global import LocalGlobalFusion

            if signature["lineage"] != self.version or signature["global_encoder_sha256"] != self.encoder_sha:
                raise ValueError("fusion weights use a different generation lineage or global encoder")
            local = self._local_model(model_path(branch["local_checkpoint"]))
            if sha256(local) != signature["local_checkpoint_sha256"]:
                raise ValueError("fusion weights use a different fine-tuned local classifier")
            head = LocalGlobalFusion()
        elif kind == "mil":
            if (signature["train_feature_generator_sha256"] != self.pipeline.generator_sha
                    or signature.get("train_feature_refiner_sha256") != self.version["refiner_sha256"]
                    or signature["encoder_sha256"] != self.encoder_sha
                    or self.restoration == "residual"):
                raise ValueError("MIL head and generator/encoder lineage differ")
            if signature["input_width"] != 1792:
                raise ValueError("expected the E07 paired MIL feature width")
            local = None
            head = AttentionMIL(1792, signature["pooling"])
        else:
            raise ValueError(f"unknown classifier branch {kind}")
        head.load_state_dict(state["model"], strict=True)
        self.branches.append((kind, branch["weight"], local, head.to(self.device).eval()))

    @torch.inference_mode()
    def classify(self, source, prediction, spacing, low_n, low_s):
        local = {path: local_features(model, self.device, source, prediction, spacing)
                 for path, model in self.local.items()}
        global_ = None
        if self.encoder is not None:
            if self.restoration == "residual":
                low_n, low_s = None, None
            features = global_features(self.encoder, self.device, source, prediction, spacing, low_n, low_s)
            global_ = torch.from_numpy(features.astype(np.float32)).to(self.device)
        values = []
        model_logits = []
        for kind, weight, local_path, head in self.branches:
            if kind == "local":
                with amp(self.device):
                    logit_ = self.local[local_path].head(local[local_path]).squeeze(1)
            elif kind == "staged":
                logit_ = head(local[local_path][0], global_)
            else:
                logit_ = head(global_)
            model_logit = float(logit_.float().item())
            model_logits.append(model_logit)
            values.append((weight, float(torch.sigmoid(torch.tensor(model_logit)).item())))
        raw = sum(weight * p for weight, p in values)
        single_logit = model_logits[0] if len(model_logits) == 1 else None
        return raw, float(calibrate(raw, self.config["calibration"], single_logit)), [p for _, p in values]


def infer_one(path, root, system, config_sha):
    started = time.monotonic()
    identifier = case_id(path)
    target = root / "scta" / f"{identifier}_scta.nii.gz"
    record_path = root / "case_records" / f"{identifier}.json"
    source_stat = path.stat()
    stamp = [source_stat.st_size, source_stat.st_mtime_ns]
    existing = read_json(record_path) if record_path.is_file() else None
    if existing and existing.get("status") == "COMPLETE" and target.is_file():
        if existing["config_sha256"] != config_sha or existing["input_stamp"] != stamp:
            raise ValueError(f"existing inference result uses different input or config for {identifier}")
        if existing["output_bytes"] == target.stat().st_size:
            return existing
    original, _, source, spacing = load_volume(path)
    work = root / "work" / f"{identifier}.npy"
    values = None
    try:
        values, low_n, low_s = generate(system.pipeline, source, spacing, work,
                                       system.refiner, system.restoration)
        low_hu = float(values.min())
        high_hu = float(values.max())
        if not np.isfinite([low_hu, high_hu]).all():
            raise ValueError(f"generated sCTA has nonfinite HU for {identifier}")
        raw, probability, classifiers = system.classify(source, values, spacing, low_n, low_s)
        if not 0 <= probability <= 1:
            raise ValueError(f"invalid dissection probability for {identifier}")
        save_scta(original, values, target)
    finally:
        if isinstance(values, np.memmap):
            values._mmap.close()
        drop_cache(work)
        work.unlink(missing_ok=True)
    saved = nib.load(str(target), mmap=True)
    if (saved.shape != original.shape or not np.allclose(saved.affine, original.affine, rtol=0, atol=1e-5)
            or saved.dataobj.slope != 1.0 or saved.dataobj.inter != 0.0):
        raise ValueError(f"export changed shape, affine or HU scaling for {identifier}")
    threshold = system.config["threshold"]
    result = {"case_id": identifier, "synthetic_cta_path": str(target.resolve()),
              "dissection_probability": probability, "predicted_label": int(probability >= threshold),
              "threshold": threshold, "status": "COMPLETE", "affine_match": True,
              "raw_probability": raw, "branch_probabilities": classifiers,
              "input_shape": list(original.shape), "output_shape": list(saved.shape),
              "hu_minimum": low_hu, "hu_maximum": high_hu, "input_stamp": stamp,
              "output_bytes": target.stat().st_size, "config_sha256": config_sha,
              "inference_seconds": time.monotonic() - started}
    atomic_json(record_path, result)
    drop_cache(target)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input-dir", type=Path)
    sources.add_argument("--ncct", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "final_selection/system_config.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    args = p.parse_args()
    if not (0 <= args.shard_index < args.shard_count):
        p.error("invalid shard selection")
    paths = [args.ncct] if args.ncct else sorted(path for path in args.input_dir.iterdir()
                                                if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    identifiers = [case_id(path) for path in paths]
    if not paths or len(set(identifiers)) != len(identifiers) or any(not name for name in identifiers):
        p.error("provide unique, nonempty NIfTI case identifiers")
    selected = paths[args.shard_index::args.shard_count]
    if not selected:
        p.error("the selected shard is empty")
    device = torch.device(args.device)
    torch_runtime()
    cfg = read_json(args.config)
    config_hash = sha256(args.config)
    if not 0 <= cfg["threshold"] <= 1:
        p.error("frozen threshold is outside [0,1]")
    system = FrozenSystem(cfg, device)
    root = args.output_dir
    stop = Stop(float("inf"))
    records = []
    shard_name = f"{args.shard_index:03d}"
    status = root / f"status_shard_{shard_name}.json"
    for idx, path in enumerate(selected, 1):
        if stop:
            break
        record = infer_one(path, root, system, config_hash)
        records.append(record)
        atomic_json(status, {"status": "IN_PROGRESS", "expected": len(selected), "completed": idx})
        print({"case_id": record["case_id"], "count": idx, "total": len(selected),
               "seconds": record["inference_seconds"]}, flush=True)
    if records:
        columns = ("case_id", "dissection_probability", "predicted_label", "threshold",
                   "status", "inference_seconds", "synthetic_cta_path", "affine_match")
        write_csv(root / f"predictions_shard_{shard_name}.csv",
                  [{key: row[key] for key in columns} for row in records])
    atomic_json(status, {"status": "COMPLETE" if len(records) == len(selected) else "PARTIAL",
                         "expected": len(selected), "completed": len(records),
                         "config_sha256": config_hash, "shard_count": args.shard_count})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
