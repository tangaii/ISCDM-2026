"""Full-volume development evaluation with the unchanged E03 metric implementation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
import time

import numpy as np
from scipy.ndimage import zoom
import torch

from experiment import BASE_GEN, PROTOCOL, read_json, save_checkpoint, sha256, write_csv, write_json
from pipeline import Generator, generate_cta
from common_generation_metrics import generation_metrics
from prepare import native

METRICS = ("mae_hu", "psnr_db", "ssim_local_3d", "proxy_mae_hu", "proxy_psnr_db", "proxy_ssim_local_3d", "enhancement_error_hu", "mean_scta_minus_ncct_hu")


def proxy_box(shape, spacing):
    """Fixed central 120 mm transverse box, used as a descriptive proxy."""
    limits = []
    for size, step in zip(shape[:2], spacing[:2]):
        width = min(size, max(7, round(120 / step)))
        start = (size - width) // 2
        limits.append(slice(start, start + width))
    return (*limits, slice(None))


def generation_case(prediction, target, plain, spacing):
    scores = generation_metrics(prediction, target)
    raw_error = np.asarray(prediction, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    raw_mae = float(np.mean(np.abs(raw_error), dtype=np.float64))
    raw_mse = float(np.mean(np.square(raw_error), dtype=np.float64))
    raw_psnr = float(20.0 * np.log10(4000.0) - 10.0 * np.log10(max(raw_mse, 1e-12)))
    roi = proxy_box(plain.shape, spacing)
    proxy_scores = generation_metrics(prediction[roi], target[roi])
    depth = plain.shape[2]
    delta_sum, enhancement_sum, high, low, voxels = 0.0, 0.0, 0, 0, 0
    for start in range(0, depth, 32):
        select = (slice(None), slice(None), slice(start, start + 32))
        source = np.clip(plain[select].astype(np.float32), -1000, 3000)
        pred = np.clip(prediction[select], -1000, 3000)
        gt = np.clip(target[select].astype(np.float32), -1000, 3000)
        delta = pred - source
        gt_delta = gt - source
        delta_sum += float(delta.sum(dtype=np.float64))
        enhancement_sum += float(np.abs(delta - gt_delta).sum(dtype=np.float64))
        high += int(np.count_nonzero(prediction[select] >= 3000))
        low += int(np.count_nonzero(prediction[select] <= -1000))
        voxels += pred.size
    return {
        **{key: scores[key] for key in METRICS[:3]},
        "unclipped_mae_hu": raw_mae,
        "unclipped_psnr_db_range4000": raw_psnr,
        "target_raw_min_hu": float(np.min(target)),
        "target_raw_max_hu": float(np.max(target)),
        "target_over_3000_hu_fraction": float(np.count_nonzero(target > 3000) / target.size),
        "target_at_or_below_minus_1000_hu_fraction": float(np.count_nonzero(target <= -1000) / target.size),
        "prediction_outside_clip_fraction": float(np.count_nonzero((prediction > 3000) | (prediction < -1000)) / prediction.size),
        **{"proxy_" + key: proxy_scores[key] for key in METRICS[:3]},
        "enhancement_error_hu": enhancement_sum / voxels,
        "mean_scta_minus_ncct_hu": delta_sum / voxels,
        "over_3000_hu_fraction": high / voxels, "at_or_below_minus_1000_hu_fraction": low / voxels,
        "output_hu_min": float(prediction.min()), "output_hu_max": float(prediction.max()),
    }


def pair_delta(baseline, candidate, n_boot=2000):
    left = {r["id"]: r for r in baseline}
    if set(left) != {r["id"] for r in candidate}:
        raise ValueError("different patients in paired comparison")
    rng = np.random.default_rng(5)
    draws = rng.integers(0, len(candidate), (n_boot, len(candidate)))
    reference_delta = {}
    for key in METRICS:
        change = np.asarray([r[key] - left[r["id"]][key] for r in candidate])
        limits = np.quantile(change[draws].mean(axis=1), (0.025, 0.975))
        reference_delta[key] = {"candidate_minus_reference": float(change.mean()), "paired_ci95": limits.tolist()}
    return reference_delta


def visual_slices(out, patient, images, spacing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z_dim = next(iter(images.values())).shape[2]
    fig, axes = plt.subplots(3, len(images), figsize=(3.1 * len(images), 8.8), squeeze=False)
    for col, (name, array) in enumerate(images.items()):
        axes[0, col].set_title(name)
        for row, fraction in enumerate((0.30, 0.54, 0.76)):
            ax = axes[row, col]
            ax.imshow(array[:, :, int(z_dim * fraction)].T, origin="lower", cmap="gray", vmin=-140, vmax=480)
            ax.axis("off")
    fig.suptitle(f"{patient} · Z spacing {spacing[2]:.3f} mm")
    fig.tight_layout()
    fig.savefig(out / f"review_{patient}.png", dpi=95)
    plt.close(fig)


def evaluate(generator, cases, output, device, *, modes=("direct", "residual"), batch=1, workers=2):
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    generator.eval()
    result = []
    ordered = sorted(cases.items(), key=lambda pair: pair[1]["plain"]["canonical_spacing_mm"][2])
    visual_ids = {ordered[i][0] for i in (0, len(ordered) // 2, -1)}
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    queue = []
    inference_seconds = 0.0

    def assess(case_id, images, plain, target, spacing, seconds):
        return [{"id": case_id, "restoration": mode, "inference_seconds": seconds,
                 **generation_case(prediction, target, plain, spacing)} for mode, prediction in images.items()]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (case_id, row) in enumerate(ordered, 1):
            plain = native(case_id, "plain").transpose(2, 1, 0)
            target = native(case_id, "enhance").transpose(2, 1, 0)
            spacing = row["plain"]["canonical_spacing_mm"]
            tick = time.monotonic()
            images = generate_cta(generator, plain, device, batch, modes, amp)
            duration = time.monotonic() - tick
            inference_seconds += duration
            if case_id in visual_ids:
                visual_slices(output, case_id, {"NCCT": plain, "CTA": target, **images}, spacing)
            queue.append(pool.submit(assess, case_id, images, plain, target, spacing, duration))
            if len(queue) >= workers:
                result.extend(queue.pop(0).result())
            if i % 5 == 0:
                print(f"{output.name}: full-volume inference {i}/{len(ordered)}", flush=True)
        for future in queue:
            result.extend(future.result())
    write_csv(output / "per_case.csv", result)
    result_by_mode = {mode: [r for r in result if r["restoration"] == mode] for mode in modes}
    metrics = {
        "n": len(cases), "case_seconds_inference_sum": inference_seconds,
        "wall_seconds": time.monotonic() - started,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        "physical_ppu": os.environ.get("CUDA_VISIBLE_DEVICES"), "inference_batch": batch,
        "proxy": "central 120 mm XY box, full Z; geometric proxy ROI",
        "raw_metric": "unclipped prediction and target HU, PSNR uses fixed 4000 HU range",
        "means": {mode: {key: float(np.mean([record[key] for record in rows])) for key in METRICS}
                  for mode, rows in result_by_mode.items()},
        "means_raw_and_clip_sensitivity": {
            mode: {key: float(np.mean([record[key] for record in rows])) for key in (
                "unclipped_mae_hu", "unclipped_psnr_db_range4000", "target_raw_min_hu", "target_raw_max_hu",
                "target_over_3000_hu_fraction", "target_at_or_below_minus_1000_hu_fraction",
                "prediction_outside_clip_fraction", "over_3000_hu_fraction",
                "at_or_below_minus_1000_hu_fraction", "output_hu_min", "output_hu_max")}
            for mode, rows in result_by_mode.items()
        },
    }
    write_json(output / "metrics.json", metrics)
    return result_by_mode, metrics


def read_results(output):
    import csv

    with (output / "per_case.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {mode: [dict(r, **{key: float(r[key]) for key in METRICS}) for r in rows if r["restoration"] == mode]
            for mode in ("direct", "residual")}


def generator_gate(deltas):
    select = read_json(PROTOCOL)["selection"]
    return (
        deltas["mae_hu"]["candidate_minus_reference"] <= -select["generation_min_mae_gain_hu"]
        and deltas["mae_hu"]["paired_ci95"][1] < -select["generation_min_paired_ci_lower_hu"]
        and deltas["psnr_db"]["candidate_minus_reference"] >= -select["psnr_allowed_loss_db"]
        and deltas["ssim_local_3d"]["candidate_minus_reference"] >= -select["ssim_allowed_loss"]
        and deltas["proxy_mae_hu"]["candidate_minus_reference"] <= select["proxy_roi_allowed_mae_loss_hu"]
    )


class DevelopmentSelection:
    def __init__(self, cases, out, device, ref_path=BASE_GEN):
        self.cases = {case_id: item for case_id, item in cases.items() if item["split"] == "val"}
        self.out, self.device = out, device
        self.settings = read_json(PROTOCOL)["selection"]
        self.baseline_dir = out / "baseline40"
        self.ref_path = ref_path

    def baseline(self):
        if not (self.baseline_dir / "metrics.json").exists():
            model = Generator(1, 1).to(self.device)
            model.load_state_dict(torch.load(self.ref_path, map_location="cpu", weights_only=False)["generator"], strict=True)
            results, _ = evaluate(model, self.cases, self.baseline_dir, self.device)
            del model
        else:
            results = read_results(self.baseline_dir)
        paired = pair_delta(results["direct"], results["residual"])
        write_json(self.baseline_dir / "residual_comparison.json",
                   {"comparisons": paired, "quantitative_status": "GO" if generator_gate(paired) else "NO_GO",
                    "baseline_checkpoint_sha256": sha256(self.ref_path)})
        return results["direct"]

    def __call__(self, epoch, generator):
        if epoch not in self.settings["check_epochs"]:
            return False
        reference = self.baseline()
        stage = self.out / f"check_epoch{epoch}"
        if (stage / "metrics.json").exists():
            results = read_results(stage)
        else:
            results, _ = evaluate(generator, self.cases, stage, self.device)
        deltas = {mode: pair_delta(reference, values) for mode, values in results.items()}
        ranking = sorted(deltas, key=lambda mode: deltas[mode]["mae_hu"]["candidate_minus_reference"])
        candidate = next((mode for mode in ranking if generator_gate(deltas[mode])), None)
        summary_path = self.out / "selection.json"
        state = read_json(summary_path) if summary_path.exists() else {"checks": [], "best": None, "consecutive_worse": 0}
        state["checks"] = [record for record in state["checks"] if record["epoch"] != epoch]
        state["checks"].append({"epoch": epoch, "paired_deltas": deltas, "quantitative_candidate": candidate})
        worse = all(delta["mae_hu"]["candidate_minus_reference"] >= 0.20 for delta in deltas.values())
        state["consecutive_worse"] = state["consecutive_worse"] + 1 if worse else 0
        if candidate:
            change = deltas[candidate]["mae_hu"]["candidate_minus_reference"]
            if state["best"] is None or change < state["best"]["delta_mae"]:
                best = self.out / "best.pt"
                save_checkpoint(best, {"generator": generator.state_dict(), "epoch": epoch, "mode": candidate})
                state["best"] = {"epoch": epoch, "mode": candidate, "checkpoint_sha256": sha256(best), "delta_mae": change}
        write_json(summary_path, state)
        return state["consecutive_worse"] >= self.settings["stop_after_consecutive_below_baseline_checks"]
