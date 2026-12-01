"""Build fold-specific classifier inputs from audited development NCCT only."""
from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from experiment import CACHE, HERE, PROTOCOL, RUNS, dev_cases, folds, read_json, sha256, write_json
from pipeline import WINDOW_NCCT, WINDOW_SCTA, classifier_views, generate_cta, load_generator, native_crop
from prepare import install, native


def cache_code_hash():
    paths = [HERE / "classifier_cache.py", HERE / "prepare.py", HERE / "pipeline.py", PROTOCOL]
    paths.extend(sorted((HERE / "vendor/cta_gan").rglob("*.py")))
    return hashlib.sha256("".join(sha256(path) for path in paths).encode()).hexdigest()


def components(case_id, spacing):
    plain = native(case_id, "plain").transpose(2, 1, 0)
    crop = native_crop(plain.shape, spacing)
    return plain, crop


def validate_case_cache(path, signature):
    metadata = path.with_suffix(".json")
    if not path.is_file() or not metadata.is_file():
        return False
    record = read_json(metadata)
    return record.get("signature") == signature and record.get("cache_sha256") == sha256(path)


def store_case(path, signature, views):
    norm, raw, pad = views
    install(path, np.stack((norm, raw)))
    write_json(path.with_suffix(".json"), {"signature": signature, "padding_dhw": pad.tolist(), "cache_sha256": sha256(path)})


def build_cache(gen_path, ids, cases, output, device, restoration="direct", batch_size=1, *, legacy=False):
    output.mkdir(parents=True, exist_ok=True)
    ncct_root = CACHE / "classifier_ncct"
    ncct_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    inference_seconds = 0.0
    code_hash = cache_code_hash()
    gen_hash = sha256(gen_path)
    manifest = {case_id: cases[case_id]["plain"]["sha256"] for case_id in ids}
    fingerprint = {"source_hashes": manifest, "generator_checkpoint_sha256": gen_hash, "preprocess_code_and_vendor_sha256": code_hash,
                   "restoration": restoration, "inference_batch_size": batch_size, "amp_enabled": device.type == "cuda" and torch.cuda.is_bf16_supported(),
                   "torch_version": str(torch.__version__)}
    model = None
    amp = fingerprint["amp_enabled"]

    def preprocess(case_id, pred, plain, crop, spacing, base, scta_sig, path):
        ncct = ncct_root / (case_id + ".npy")
        if not validate_case_cache(ncct, base):
            store_case(ncct, base, classifier_views(plain[crop], spacing, WINDOW_NCCT, already_cropped=True))
        if pred is not None:
            store_case(path, scta_sig, classifier_views(pred[crop[0], crop[1], :], spacing, WINDOW_SCTA, already_cropped=True))

    with ThreadPoolExecutor(max_workers=3) as pool:
        queue = []
        for index, case_id in enumerate(ids, 1):
            case = cases[case_id]
            spacing = case["plain"]["canonical_spacing_mm"]
            base = {"source_sha256": manifest[case_id], "preprocess_code_and_vendor_sha256": code_hash}
            scta_sig = {**base, **{key: value for key, value in fingerprint.items() if key != "source_hashes"}}
            path = output / (case_id + ".npy")
            plain, crop = components(case_id, spacing)
            pred = None
            if not validate_case_cache(path, scta_sig):
                if model is None:
                    if legacy:
                        from pipeline import Generator
                        model = Generator(1, 1).to(device)
                        model.load_state_dict(torch.load(gen_path, map_location="cpu", weights_only=False)["generator"], strict=True)
                        model.eval()
                    else:
                        model = load_generator(gen_path, device)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                tick = time.monotonic()
                # CTA-GAN is axial 2-D, so only slices subsequently retained by the historical central crop are needed.
                pred = generate_cta(model, plain[:, :, crop[2]], device, batch_size, (restoration,), amp)[restoration]
                inference_seconds += time.monotonic() - tick
            queue.append(pool.submit(preprocess, case_id, pred, plain, crop, spacing, base, scta_sig, path))
            if len(queue) >= 3:
                queue.pop(0).result()
            if index % 20 == 0 or index == len(ids):
                print(f"cache {output.parent.name} {index}/{len(ids)} {time.monotonic()-started:.1f}s", flush=True)
        for future in queue:
            future.result()
    write_json(output / "metadata.json", {**fingerprint, "status": "COMPLETE", "ids": ids,
                                         "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                         "elapsed_seconds": time.monotonic() - started, "inference_seconds": inference_seconds,
                                         "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if model is not None and device.type == "cuda" else None})
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, choices=range(1, 6))
    p.add_argument("--all-development", action="store_true", help="cache every eligible train and val case after model freeze")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--group", choices=("G2", "G4"), default="G2")
    p.add_argument("--mode", choices=("direct", "residual"), default="direct")
    p.add_argument("--generator-path", type=Path)
    p.add_argument("--output-name", default="G5_final_external")
    args = p.parse_args()
    if (args.fold is None) == (not args.all_development):
        raise ValueError("choose exactly one of --fold or --all-development")
    cases = dev_cases()
    if args.all_development:
        if args.generator_path is None:
            raise ValueError("--generator-path is required with --all-development")
        ids = sorted(cases)
        build_cache(args.generator_path, ids, cases, CACHE / args.output_name / "classifier", torch.device(args.device), args.mode, batch_size=1)
        return
    fold, train, held = folds(cases)[args.fold - 1]
    name = args.output_name if args.output_name != "G5_final_external" else ("G2_domain_flexict" if args.group == "G2" else "G4_fold_safe_cv")
    path = RUNS / name / f"fold{fold}"
    generator_path = args.generator_path or (path / "generator/final.pt")
    build_cache(generator_path, train + held, cases, CACHE / name / f"fold{fold}" / "classifier", torch.device(args.device), args.mode, batch_size=1)


if __name__ == "__main__":
    main()
