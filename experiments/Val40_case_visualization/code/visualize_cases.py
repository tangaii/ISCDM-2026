#!/usr/bin/env python3
"""Render spatially aligned Val40 panels and replay local residual logits."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/Val40_case_visualization"
EXP10 = ROOT / "experiments/experiment10_v5_cross_generator_joint_optimization"
EXP17 = ROOT / "experiments/experiment17_frozen_inference_reliability"
PACKAGE = ROOT / "ISICDM2026"
for relative in ("code/classification/flexi_ct", "code/classification", "code/geometry"):
    sys.path.insert(0, str(PACKAGE / relative))

import geometry
from preprocess import prepare as prepare_e15
from rdelta_fusion import RDeltaFusion
from views import physical_view, as_slices
sys.path.insert(0, str(EXP10 / "code/v5"))
import roi_e07_reference as e07_reference

EVAL = e07_reference.reference_module("evaluate_g4_test200")
METRICS = e07_reference.reference_module("metrics_chunked")

FONT_CJK_PATH = OUT / "code/assets/NotoSansCJKsc-Regular.otf"
FONT_EN = "Liberation Serif"
font_manager.fontManager.addfont(str(FONT_CJK_PATH))
FONT_CJK = font_manager.FontProperties(fname=str(FONT_CJK_PATH)).get_name()
plt.rcParams.update({
    "font.family": FONT_CJK,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

INK = "#202523"
MUTED = "#69716d"
GREEN = "#315f50"
GREEN_DARK = "#173f34"
GREEN_LIGHT = "#8fa99c"
GRID = "#d9dfdb"
WW, WL = 800.0, 200.0
HU_LOW, HU_HIGH = WL - WW / 2, WL + WW / 2
ERROR_MAX = 419.9474560546873
PATCH = 16
GRID_DHW = (224, 160, 160)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def title_text(ax, x, y, text, size=10, color=INK, ha="center", va="center", weight=None):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=size, color=color, fontproperties=font_manager.FontProperties(
                fname=str(FONT_CJK_PATH), weight=weight))


def num_text(ax, x, y, text, size=10, color=INK, ha="center", va="center", weight=None):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=size, color=color, fontfamily=FONT_EN, fontweight=weight)


def load_prior(case_id: str, source_path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    path = EXP10 / "runs/G1_generation/prior_cache" / f"{case_id}_plain_0000.npz"
    with np.load(path, allow_pickle=False) as data:
        signature = json.loads(str(data["signature"].item()))
        plain = data["plain"].astype(np.float32, copy=True)
        mask = data["mask"].astype(bool, copy=True)
        affine = data["affine"].astype(np.float64, copy=True)
    stat = source_path.stat()
    if len(signature) < 3 or [stat.st_size, stat.st_mtime_ns] != signature[-2:]:
        raise ValueError(f"TotalSegmentator prior cache source signature mismatch: {case_id}")
    digest = hashlib.sha256(np.ascontiguousarray(mask).view(np.uint8)).hexdigest()
    return mask, affine, digest


def load_case_grid(case_id: str) -> dict:
    context_path = EXP10 / "runs/e07_roi/roi_context/val" / f"{case_id}.npz"
    with np.load(context_path, allow_pickle=False) as data:
        target = data["target"].astype(np.float32, copy=True)
        eval_roi = data["roi"].astype(bool, copy=True)
        local_affine = data["local_affine"].astype(np.float64, copy=True)
        signature = str(data["signature"].item())
    case_record = next(row for row in e07_reference.cases("val") if row[0] == case_id)
    _, ncct_path, cta_path, _ = case_record
    synthetic_path = EXP10 / "runs/G1_generation/output_dev" / f"{case_id}_enhance.nii.gz"
    current_sources = [[str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                       for path in (ncct_path, cta_path,
                                    EXP10 / "runs/e07_roi/reference_masks/val" / case_id / "aorta.nii.gz")]
    if json.loads(signature)[1] != current_sources:
        raise ValueError(f"Fixed E07 ROI cache source signature mismatch: {case_id}")
    ncct_image = nib.as_closest_canonical(nib.load(str(ncct_path), mmap=True))
    cta_image = nib.as_closest_canonical(nib.load(str(cta_path), mmap=True))
    generated_image = nib.as_closest_canonical(nib.load(str(synthetic_path), mmap=True))
    for image in (cta_image, generated_image):
        if image.shape != ncct_image.shape or not np.allclose(image.affine, ncct_image.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Native image geometry differs for {case_id}")
    ncct = EVAL.load_resampled(ncct_image, target.shape, local_affine, order=1)
    generated = EVAL.load_resampled(generated_image, target.shape, local_affine, order=1)
    real = target
    ncct = np.clip(ncct, METRICS.HU_MIN, METRICS.HU_MAX)
    real = np.clip(real, METRICS.HU_MIN, METRICS.HU_MAX)
    generated = np.clip(generated, METRICS.HU_MIN, METRICS.HU_MAX)
    absolute_error = np.abs(generated - real)
    signed_error = generated - real
    prior, prior_affine, prior_digest = load_prior(case_id, ncct_path)
    prior_on_e07 = ndimage.affine_transform(
        prior.astype(np.uint8, copy=False),
        np.linalg.solve(prior_affine, local_affine)[:3, :3],
        np.linalg.solve(prior_affine, local_affine)[:3, 3],
        output_shape=target.shape, order=0, mode="constant", cval=0, prefilter=False,
    ).astype(bool)
    if int(eval_roi.sum()) == 0 or not np.isfinite(absolute_error).all():
        raise ValueError(f"Invalid E07 visual data for {case_id}")
    return {
        "real_case_id": case_id,
        "ncct": ncct,
        "real": real,
        "generated": generated,
        "error": absolute_error,
        "signed_error": signed_error,
        "eval_roi": eval_roi,
        "prior_e07": prior_on_e07,
        "local_affine": local_affine,
        "target_shape": target.shape,
        "source_paths": [str(ncct_path), str(cta_path), str(synthetic_path)],
        "prior_mask_sha256": prior_digest,
        "ncct_native_affine": ncct_image.affine.tolist(),
        "spacing_xyz_mm": list(map(float, ncct_image.header.get_zooms()[:3])),
    }


def crop_for_slice(mask_slice: np.ndarray, spacing_xy: tuple[float, float], side_mm: float,
                   margin_mm: float = 0.0) -> tuple[slice, slice, tuple[int, int, int, int]]:
    points = np.argwhere(mask_slice)
    if points.size == 0:
        raise ValueError("Selected E07 slice has no reference aortic ROI")
    low = points.min(axis=0)
    high = points.max(axis=0) + 1
    center = (low + high - 1) / 2
    size_x = max(8, int(math.ceil(side_mm / spacing_xy[0])))
    size_y = max(8, int(math.ceil(side_mm / spacing_xy[1])))
    if margin_mm:
        size_x = max(size_x, int(math.ceil((high[0] - low[0]) * 1.5 + margin_mm / spacing_xy[0])))
        size_y = max(size_y, int(math.ceil((high[1] - low[1]) * 1.5 + margin_mm / spacing_xy[1])))
    x0 = max(0, int(round(center[0] - size_x / 2)))
    x1 = min(mask_slice.shape[0], x0 + size_x)
    y0 = max(0, int(round(center[1] - size_y / 2)))
    y1 = min(mask_slice.shape[1], y0 + size_y)
    x0, x1 = max(0, x1 - size_x), min(mask_slice.shape[0], x0 + size_x)
    y0, y1 = max(0, y1 - size_y), min(mask_slice.shape[1], y0 + size_y)
    return slice(x0, x1), slice(y0, y1), (int(low[0]), int(low[1]), int(high[0]), int(high[1]))


def panel_image(ax, volume: np.ndarray, z: int, crop: tuple[slice, slice], *, error=False,
                roi: np.ndarray | None = None, prior: np.ndarray | None = None,
                zoom_bounds: tuple[int, int, int, int] | None = None, cbar=False,
                background: np.ndarray | None = None):
    sx, sy = crop
    image = None
    if error:
        if background is not None:
            ax.imshow(background[sx, sy, z].T, origin="lower", cmap="gray", vmin=HU_LOW, vmax=HU_HIGH,
                      interpolation="bilinear", aspect="equal")
        view = volume[sx, sy, z].T.copy()
        if roi is not None:
            view[~roi[sx, sy, z].T] = np.nan
        image = ax.imshow(view, origin="lower", cmap="inferno", vmin=0.0, vmax=ERROR_MAX,
                          interpolation="nearest", aspect="equal", alpha=0.88)
    else:
        view = volume[sx, sy, z].T
        ax.imshow(view, origin="lower", cmap="gray", vmin=HU_LOW, vmax=HU_HIGH,
                  interpolation="bilinear", aspect="equal")
    if prior is not None:
        layer = prior[sx, sy, z].T.astype(float)
        if layer.any():
            ax.contour(layer, levels=[0.5], colors=[GREEN_LIGHT], linewidths=0.7,
                       origin="lower", alpha=0.95)
    if zoom_bounds is not None:
        x0, y0, x1, y1 = zoom_bounds
        left, right = max(x0, sx.start), min(x1, sx.stop)
        bottom, top = max(y0, sy.start), min(y1, sy.stop)
        if right > left and top > bottom:
            ax.add_patch(Rectangle((left - sx.start, bottom - sy.start), right - left, top - bottom,
                                   fill=False, edgecolor=GREEN_LIGHT, linewidth=1.0))
    ax.set_axis_off()
    return image if cbar else None


def local_crop_bounds(roi_slice: np.ndarray, spacing_xy: tuple[float, float]):
    points = np.argwhere(roi_slice)
    low, high = points.min(axis=0), points.max(axis=0) + 1
    center = (low + high - 1) / 2
    width = max(24, int(math.ceil((high[0] - low[0]) * 1.35 + 32 / spacing_xy[0])))
    height = max(24, int(math.ceil((high[1] - low[1]) * 1.35 + 32 / spacing_xy[1])))
    max_side = max(width, height)
    width = height = max_side
    x0 = max(0, int(round(center[0] - width / 2)))
    y0 = max(0, int(round(center[1] - height / 2)))
    x1, y1 = min(roi_slice.shape[0], x0 + width), min(roi_slice.shape[1], y0 + height)
    x0, y0 = max(0, x1 - width), max(0, y1 - height)
    return slice(x0, x1), slice(y0, y1)


def map_selected_slice(prior_mask: np.ndarray, prior_affine: np.ndarray, canonical_image,
                       source_z: int) -> tuple[np.ndarray, int, np.ndarray]:
    projected, bounds = geometry.project_prior(
        prior_mask, prior_affine, canonical_image.shape, canonical_image.affine,
        canonical_image.header.get_zooms()[:3])
    token_weights, occupancy = geometry.region_weights(projected, bounds)
    crop, crop_shape, resampled, trim, classifier_bounds = geometry.crop_geometry(
        canonical_image.shape, canonical_image.header.get_zooms()[:3])
    native_count = crop_shape[2]
    if native_count > 1:
        resampled_z = (source_z - crop[2].start) * (resampled[2] - 1) / (native_count - 1)
    else:
        resampled_z = 0.0
    padded_z = int(round(resampled_z)) - trim[0].start + classifier_bounds[0][0]
    depth_index = int(np.clip(padded_z, 0, GRID_DHW[0] - 1))
    patch_layer = min(token_weights[0].shape[0] - 1, depth_index // PATCH)
    patch_weights = token_weights[0, patch_layer].copy()
    return projected, int(occupancy[0]), patch_weights


def load_replay_and_models(selected: pd.DataFrame) -> tuple[dict[str, dict], dict[str, tuple[torch.nn.Module, torch.device]]]:
    replay = json.loads((EXP17 / "results/research_candidate_replay.json").read_text(encoding="utf-8"))
    records = {row["case_id"]: row for row in replay["val40"]["cases"]}
    if len(records) != 40:
        raise ValueError("Expected 40 historical E17 local member replay records")
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen local residual replay requires the available CUDA runtime")
    devices = [torch.device(f"cuda:{index}") for index in range(min(2, torch.cuda.device_count()))]
    config = json.loads((PACKAGE / "configs/final_system.json").read_text(encoding="utf-8"))
    expected = {item["role"]: item["sha256"] for item in config["weights"]}
    models = {}
    for index, name in enumerate(("R-503", "R-1208")):
        path = PACKAGE / "weights/classification" / f"{name}.pt"
        if sha256(path) != expected[name]:
            raise ValueError(f"Frozen classifier weight identity mismatch for {name}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("config", {}).get("features") != ["aorta"]:
            raise ValueError(f"Final local classifier config mismatch for {name}")
        model = RDeltaFusion(["aorta"], pretrained=False)
        model.load_state_dict(payload["model"], strict=True)
        device = devices[index % len(devices)]
        model.to(device).eval()
        models[name] = (model, device)
        del payload
        gc.collect()
    return records, models


def replay_local_logits(row: pd.Series, grid_data: dict, prior_mask: np.ndarray,
                        prior_affine: np.ndarray, models: dict[str, tuple[torch.nn.Module, torch.device]],
                        replay_record: dict) -> dict:
    case_id = row.source_anonymous_case_id
    ncct_image = nib.as_closest_canonical(nib.load(grid_data["source_paths"][0], mmap=True))
    generated_image = nib.as_closest_canonical(nib.load(grid_data["source_paths"][2], mmap=True))
    ncct_view, bounds = physical_view(ncct_image.dataobj, ncct_image.header.get_zooms()[:3])
    scta_view, bounds_scta = physical_view(generated_image.dataobj, generated_image.header.get_zooms()[:3])
    if bounds != bounds_scta:
        raise ValueError(f"Final local classifier physical crop differs for {case_id}")
    projected, roi_voxels, patch_weights = map_selected_slice(prior_mask, prior_affine, ncct_image,
                                                               int(row.representative_e07_slice))
    _, _, mechanism_patch_weights = map_selected_slice(
        prior_mask, prior_affine, ncct_image, int(row.mechanism_e07_slice))
    token_weights, occupancy = geometry.region_weights(projected, bounds)
    if occupancy[0] != roi_voxels:
        raise ValueError(f"Aortic prior occupancy mismatch for {case_id}")
    roi_tokens = token_weights[0]
    if not np.isfinite(roi_tokens).all() or roi_tokens.sum() <= 0:
        raise ValueError(f"Empty projected aortic patch weights for {case_id}")
    crop = as_slices(bounds)
    raw_pair = np.stack((ncct_view[crop], scta_view[crop])).astype(np.float32, copy=False)
    prepare_weights = np.stack((roi_tokens, np.zeros_like(roi_tokens)))
    def run_member(name, model, device):
        with torch.cuda.device(device):
            local_inputs, _ = prepare_e15(raw_pair, bounds, prepare_weights, device)
            roi_tensor = torch.as_tensor(roi_tokens, device=device, dtype=torch.float32)[None]
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                         enabled=device.type == "cuda"):
                evidence = model.evidence(local_inputs[0:1], local_inputs[1:2], local_inputs[2:3], roi_tensor)
                final, base, raw_residual, effective_residual = model.logits(evidence, dropout=False)
        final_value, base_value, raw_value, effective_value = [
            float(value.float().item()) for value in (final, base, raw_residual, effective_residual)]
        expected_logit = float(replay_record["member_logits"][name.removeprefix("R-")])
        expected_probability = float(replay_record["member_probabilities"][name.removeprefix("R-")])
        if abs(final_value - (base_value + effective_value)) > 1e-6:
            raise ValueError(f"Local final logit decomposition mismatch for {case_id}, {name}")
        if abs(final_value - expected_logit) > 0.06 or abs(float(expit(final_value)) - expected_probability) > 2e-4:
            raise ValueError(f"Frozen local member replay differs from historical record for {case_id}, {name}")
        output = {
            "global_logit": base_value,
            "raw_local_residual_logit": raw_value,
            "effective_local_residual_logit": effective_value,
            "final_logit": final_value,
            "probability_before_local_residual": float(expit(base_value)),
            "probability_after_local_residual": float(expit(final_value)),
            "historical_final_logit": expected_logit,
            "historical_final_probability": expected_probability,
            "final_equals_global_plus_residual": abs(final_value - (base_value + effective_value)) <= 1e-6,
        }
        del local_inputs, roi_tensor, evidence
        return output

    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = {name: executor.submit(run_member, name, model, device)
                   for name, (model, device) in models.items()}
        member_outputs = {name: future.result() for name, future in futures.items()}
    return {
        "case_id": row.case_id,
        "source_anonymous_case_id": case_id,
        "members": member_outputs,
        "mean_member_probability_before_local_residual": float(np.mean([
            item["probability_before_local_residual"] for item in member_outputs.values()])),
        "mean_member_probability_after_local_residual": float(np.mean([
            item["probability_after_local_residual"] for item in member_outputs.values()])),
        "aorta_prior_voxels": int(occupancy[0]),
        "aorta_shell_voxels": int(occupancy[1]),
        "aorta_prior_mask_sha256": grid_data["prior_mask_sha256"],
        "patch_weights_axial": patch_weights.tolist(),
        "patch_weights_mechanism_axial": mechanism_patch_weights.tolist(),
    }


def probability_panel(ax, row: pd.Series, local_logits: dict, *, small=False):
    labels = ["全局诊断", "主动脉局部", "最终融合"]
    probabilities = [float(row.p_global), float(row.p_local_aorta), float(row.p_final)]
    y = np.array([2, 1, 0])
    colors = [GREEN, GREEN_LIGHT, GREEN_DARK]
    ax.set_xlim(-0.45, 1.14)
    ax.set_ylim(-0.7, 2.7)
    ax.axvline(0.5, color="#69716d", linestyle=(0, (3, 2)), linewidth=0.9, zorder=0)
    for index, (label, probability, color) in enumerate(zip(labels, probabilities, colors)):
        yy = y[index]
        ax.barh(yy, 1.0, height=0.43, color="#eef1ef", edgecolor="none", zorder=0)
        ax.barh(yy, probability, height=0.43, color=color, edgecolor="none", zorder=1)
        ax.text(-0.025, yy, label, ha="right", va="center",
                fontsize=8.1 if small else 10.0, color=INK,
                fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        value_x = probability + 0.035 if probability < 0.92 else 1.02
        ax.text(value_x, yy, f"{probability:.3f}", ha="left", va="center",
                fontsize=8.2 if small else 10.0, color=INK, fontfamily=FONT_EN)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=8 if small else 9, fontfamily=FONT_EN)
    ax.tick_params(axis="x", length=2, color=MUTED, pad=2)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.6)
    if local_logits:
        before = local_logits["mean_member_probability_before_local_residual"]
        after = local_logits["mean_member_probability_after_local_residual"]
        direction = "提高" if after > before else "降低" if after < before else "不变"
        return f"局部分支内部残差使成员平均阳性概率由 {before:.3f} {direction}至 {after:.3f}"
    return ""


def write_case_analysis(selected: pd.DataFrame, local_records: dict[str, dict]) -> None:
    rows = []
    for _, row in selected.iterrows():
        case_id = row.case_id
        local = local_records[case_id]
        p_before = local["mean_member_probability_before_local_residual"]
        p_after = local["mean_member_probability_after_local_residual"]
        signed_bias = float(row.roi_signed_bias_hu)
        direction = "整体偏高" if signed_bias > 0 else "整体偏低" if signed_bias < 0 else "平均偏差接近零"
        if case_id == "S01":
            generation = (f"ROI MAE {row.roi_mae_hu:.2f} HU、PSNR {row.roi_psnr_db:.2f} dB、"
                          f"SSIM {row.roi_ssim:.3f}，均处于Val40较前列；有符号偏差为"
                          f"{signed_bias:+.2f} HU（{direction}）。")
            diagnosis = (f"全局分支、主动脉局部分支和最终融合阳性概率分别为"
                         f"{row.p_global:.6f}、{row.p_local_aorta:.6f}、{row.p_final:.6f}，"
                         f"两分支均正确且方向一致；局部分支内部残差使R成员均值由"
                         f"{p_before:.4f}升至{p_after:.4f}。")
            conclusion = "主动脉ROI误差较低，两个诊断分支均以高置信度识别阳性病例。"
        elif case_id == "S02":
            generation = (f"ROI MAE {row.roi_mae_hu:.2f} HU、PSNR {row.roi_psnr_db:.2f} dB、"
                          f"SSIM {row.roi_ssim:.3f}，均处于Val40较前列；有符号偏差为"
                          f"{signed_bias:+.2f} HU（{direction}）。")
            diagnosis = (f"全局分支和主动脉局部分支阳性概率分别为{row.p_global:.6f}与"
                         f"{row.p_local_aorta:.6f}，最终为{row.p_final:.6f}，均支持正确阴性判断；"
                         f"R成员内部残差使平均阳性概率由{p_before:.5f}升至{p_after:.5f}，"
                         "但未改变预测类别。")
            conclusion = "主动脉增强指标位于较前列，融合预测稳定地支持非夹层类别。"
        elif case_id == "S03":
            generation = (f"生成综合排名分为{row.generation_score:.3f}，不在前25%；"
                          f"ROI MAE {row.roi_mae_hu:.2f} HU、PSNR {row.roi_psnr_db:.2f} dB、"
                          f"SSIM {row.roi_ssim:.3f}，有符号偏差{signed_bias:+.2f} HU。")
            diagnosis = (f"全局分支阳性概率{row.p_global:.3f}处于真实阴性的错误方向，"
                         f"主动脉局部分支为{row.p_local_aorta:.3f}；等权分支融合后为"
                         f"{row.p_final:.3f}，正确但距阈值仅{row.decision_margin:.3f}。"
                         f"局部分支内部残差使R成员均值由{p_before:.3f}升至{p_after:.3f}，"
                         "降低该分支的阴性置信度；跨分支融合仍修正了全局分支方向。")
            conclusion = "局部分支提供了正确方向证据，跨分支概率融合将全局分支结果拉回阈值下方。"
        elif case_id == "F01":
            generation = (f"该阳性病例的生成综合排名分为{row.generation_score:.3f}，位于后四分位；"
                          f"ROI MAE {row.roi_mae_hu:.2f} HU、PSNR {row.roi_psnr_db:.2f} dB、"
                          f"SSIM {row.roi_ssim:.3f}，有符号偏差{signed_bias:.2f} HU，提示整体偏低。"
                          f"机制切片z={int(row.mechanism_e07_slice)}的MAE为"
                          f"{row.mechanism_slice_roi_mae_hu:.2f} HU（{int(row.mechanism_slice_roi_voxels)}体素）。")
            diagnosis = (f"全局分支和主动脉局部分支阳性概率为{row.p_global:.6f}与"
                         f"{row.p_local_aorta:.6f}，最终概率{row.p_final:.6f}，分类仍正确；"
                         f"R成员内部残差使平均阳性概率由{p_before:.4f}升至{p_after:.4f}，"
                         "分支概率融合没有明显改变已正确的类别。")
            conclusion = "局部增强误差明显，但两个诊断分支仍一致识别阳性病例。"
        elif case_id == "F02":
            generation = (f"该阴性病例的生成综合排名分为{row.generation_score:.3f}，位于后四分位；"
                          f"ROI MAE {row.roi_mae_hu:.2f} HU、PSNR {row.roi_psnr_db:.2f} dB、"
                          f"SSIM {row.roi_ssim:.3f}，有符号偏差{signed_bias:.2f} HU，提示整体偏低。"
                          f"机制切片z={int(row.mechanism_e07_slice)}的MAE为"
                          f"{row.mechanism_slice_roi_mae_hu:.2f} HU（{int(row.mechanism_slice_roi_voxels)}体素）。")
            diagnosis = (f"全局分支与主动脉局部分支阳性概率分别为{row.p_global:.4f}与"
                         f"{row.p_local_aorta:.6f}，最终概率{row.p_final:.6f}，均给出正确阴性类别；"
                         f"局部分支内部残差使R成员均值由{p_before:.3f}降至{p_after:.4f}，"
                         "进一步降低阳性概率。")
            conclusion = "该病例生成保真度较低，局部残差和分支融合仍维持正确阴性判断。"
        else:
            generation = (f"生成指标整体较好，综合排名分为{row.generation_score:.3f}；"
                          f"ROI MAE {row.roi_mae_hu:.2f} HU、PSNR {row.roi_psnr_db:.2f} dB、"
                          f"SSIM {row.roi_ssim:.3f}，有符号偏差{signed_bias:.2f} HU。"
                          "因此，该例用于展示诊断分歧，不作为生成失败示例。")
            diagnosis = (f"全局分支阳性概率{row.p_global:.3f}，主动脉局部分支{row.p_local_aorta:.3f}，"
                         f"相差{row.branch_disagreement:.3f}；最终概率{row.p_final:.3f}仍给出正确阴性判断，"
                         f"真实类别置信度为{row.correct_class_confidence:.3f}。"
                         f"局部分支内部残差使R成员均值由{p_before:.3f}升至{p_after:.3f}，"
                         "跨分支融合保留了全局分支的阴性证据。")
            conclusion = "分支意见明显不一致，等权融合后预测仍处于正确阴性一侧。"
        rows.append({
            "case_id": case_id,
            "category": row.category,
            "true_class": row.true_class,
            "predicted_class": row.predicted_class,
            "generation_analysis": generation,
            "diagnosis_analysis": diagnosis,
            "evidence_level": ("基于固定E07主动脉参考ROI病例指标、冻结分类成员概率和真实前向Logit分解；"
                               "Logit恒等式final=global+effective residual逐成员核验通过。"),
            "ppt_conclusion": conclusion,
            "representative_slice_reason": row.representative_reason,
            "mechanism_slice_reason": row.mechanism_reason,
        })
    pd.DataFrame(rows).to_csv(OUT / "results/case_analysis.csv", index=False, encoding="utf-8-sig")


def draw_main_page(case_rows: list[pd.Series], case_data: dict[str, dict], local_records: dict[str, dict],
                   page_type: str, path_png: Path, path_svg: Path) -> None:
    title = "成功病例分析" if page_type == "success" else "困难与失败案例分析"
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor="white")
    grid = fig.add_gridspec(2, 7, left=0.027, right=0.965, top=0.82, bottom=0.15,
                            hspace=0.30, wspace=0.08,
                            width_ratios=[0.88, 1.0, 1.0, 1.0, 1.0, 1.05, 1.45],
                            height_ratios=[1, 1])
    fig.text(0.028, 0.947, title, fontsize=26, color=GREEN_DARK,
             fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH), weight="bold"))
    subtitle = ("主动脉ROI增强保真与全局—局部诊断互补" if page_type == "success"
                else "生成误差与相对诊断困难病例；Val40最终分类40/40正确")
    fig.text(0.028, 0.905, subtitle, fontsize=12, color=MUTED,
             fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    headers = ["病例与指标", "平扫CT", "真实CTA", "生成CTA", "绝对误差", "主动脉局部", "夹层阳性概率"]
    _, _, col_lefts, col_rights = grid.get_grid_positions(fig)
    for col, text in enumerate(headers):
        fig.text((col_lefts[col] + col_rights[col]) / 2, 0.835, text, ha="center", va="bottom",
                 fontsize=11, color=INK,
                 fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    error_mappable = None
    error_axes = []
    for row_index, row in enumerate(case_rows):
        record = case_data[row.case_id]
        use_mechanism_slice = page_type == "difficult" and row.case_id == "F01"
        z = int(row.mechanism_e07_slice if use_mechanism_slice else row.representative_e07_slice)
        roi_slice = record["eval_roi"][:, :, z]
        spacing = tuple(float(np.linalg.norm(record["local_affine"][:3, i])) for i in range(2))
        main_x, main_y, roi_bbox = crop_for_slice(roi_slice, spacing, side_mm=210.0)
        main_crop = (main_x, main_y)
        zoom_crop = local_crop_bounds(roi_slice, spacing)
        zoom_box = (roi_bbox[0], roi_bbox[1], roi_bbox[2], roi_bbox[3])
        axes = [fig.add_subplot(grid[row_index, col]) for col in range(7)]
        for axis in axes:
            axis.set_facecolor("white")
        info = axes[0]
        info.axis("off")
        label = "主动脉夹层" if int(row.true_label) else "非主动脉夹层"
        pred = "主动脉夹层" if int(row.predicted_label) else "非主动脉夹层"
        info.text(0.02, 0.94, row.case_id, transform=info.transAxes, ha="left", va="top",
                 fontsize=19, color=GREEN_DARK, fontfamily=FONT_EN, fontweight="bold")
        info.text(0.02, 0.76, f"真实：{label}\n预测：{pred}", transform=info.transAxes,
                  ha="left", va="top", fontsize=9.5, color=INK,
                  fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)), linespacing=1.4)
        info.text(0.02, 0.48,
                  f"MAE  {row.roi_mae_hu:.1f} HU\nPSNR {row.roi_psnr_db:.2f} dB\nSSIM {row.roi_ssim:.3f}\nE07 slice z={z}",
                  transform=info.transAxes, ha="left", va="top", fontsize=9.2, color=INK,
                  fontfamily=FONT_EN, linespacing=1.45)
        source_id = row.source_anonymous_case_id
        cut_reason = ("局部高误差机制切片" if use_mechanism_slice
                      else "代表性切片，病例误差接近中位数")
        info.text(0.02, 0.08, cut_reason, transform=info.transAxes, ha="left", va="bottom",
                  fontsize=7.3, color=MUTED, fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        panel_image(axes[1], record["ncct"], z, main_crop, prior=record["prior_e07"], zoom_bounds=zoom_box)
        panel_image(axes[2], record["real"], z, main_crop, zoom_bounds=zoom_box)
        panel_image(axes[3], record["generated"], z, main_crop, zoom_bounds=zoom_box)
        mappable = panel_image(axes[4], record["error"], z, main_crop, error=True,
                               roi=record["eval_roi"], zoom_bounds=zoom_box, cbar=True,
                               background=record["real"])
        error_mappable = mappable
        error_axes.append(axes[4])
        local_axis = axes[5]
        local_axis.axis("off")
        local_axis.set_title("")
        sub = local_axis.inset_axes([0.01, 0.02, 0.31, 0.94])
        panel_image(sub, record["real"], z, zoom_crop)
        title_text(sub, 0.5, 1.01, "真实CTA", size=7.5, color=INK, va="bottom")
        sub2 = local_axis.inset_axes([0.345, 0.02, 0.31, 0.94])
        panel_image(sub2, record["generated"], z, zoom_crop)
        title_text(sub2, 0.5, 1.01, "生成CTA", size=7.5, color=INK, va="bottom")
        sub3 = local_axis.inset_axes([0.68, 0.02, 0.31, 0.94])
        panel_image(sub3, record["error"], z, zoom_crop, error=True,
                    roi=record["eval_roi"], background=record["real"])
        title_text(sub3, 0.5, 1.01, "误差", size=7.5, color=INK, va="bottom")
        for panel in (sub, sub2, sub3):
            panel.set_axis_off()
        pbox = axes[6].get_position()
        axes[6].remove()
        prob = fig.add_axes([pbox.x0 + 0.06, pbox.y0 + pbox.height * 0.10,
                             pbox.width - 0.07, pbox.height * 0.72])
        residual_summary = probability_panel(prob, row, local_records[row.case_id])
        prob.set_title("")
        prob.text(0.50, -0.40, residual_summary, transform=prob.transAxes, ha="center", va="top",
                  fontsize=7.0, color=MUTED,
                  fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        num_text(axes[1], 0.04, 0.04, f"z={z}", 7.5, color="white", ha="left", va="bottom", weight="bold")
        title_text(axes[1], 0.97, 0.04, "模型主动脉先验轮廓", 7.0, color="#f5f7f5", ha="right", va="bottom")
        for image_axis in axes[1:5]:
            image_axis.set_axis_off()
    if error_mappable is not None:
        cbar = fig.colorbar(error_mappable, ax=error_axes,
                            orientation="horizontal", fraction=0.035, pad=0.015, aspect=45)
        cbar.set_label("主动脉参考ROI绝对误差（HU），范围 0–419.95", fontsize=8,
                       fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        cbar.ax.tick_params(labelsize=7, length=2)
    if page_type == "success":
        foot = "局部ROI MAE/PSNR/SSIM来自固定E07评价协议。低误差病例显示增强强度与边界较接近参考CTA；全局—局部概率在病例间提供互补证据。"
    else:
        foot = "Val40最终分类全部正确。所示为生成质量较低或分支意见不一致的病例，不能解释为漏诊或误诊。"
    fig.text(0.028, 0.06, foot, fontsize=9.3, color=INK,
             fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    fig.text(0.028, 0.025, "统一窗宽/窗位", fontsize=7.5, color=MUTED,
             fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    fig.text(0.12, 0.025, "800/200 HU  ·  error clip [-1000, 3000] HU  ·  threshold 0.5",
             fontsize=7.5, color=MUTED, fontfamily=FONT_EN)
    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=240, bbox_inches=None)
    fig.savefig(path_svg, format="svg", bbox_inches=None)
    plt.close(fig)


def draw_individual(row: pd.Series, data: dict, local_record: dict, path: Path) -> None:
    z = int(row.representative_e07_slice)
    roi_slice = data["eval_roi"][:, :, z]
    spacing = tuple(float(np.linalg.norm(data["local_affine"][:3, i])) for i in range(2))
    main_x, main_y, roi_bbox = crop_for_slice(roi_slice, spacing, side_mm=230.0)
    main_crop = (main_x, main_y)
    zoom_crop = local_crop_bounds(roi_slice, spacing)
    fig = plt.figure(figsize=(15, 10), dpi=200, facecolor="white")
    grid = fig.add_gridspec(3, 4, left=0.035, right=0.97, top=0.88, bottom=0.08,
                            height_ratios=[1.05, 0.87, 0.62], hspace=0.26, wspace=0.12)
    label = "主动脉夹层" if int(row.true_label) else "非主动脉夹层"
    pred = "主动脉夹层" if int(row.predicted_label) else "非主动脉夹层"
    fig.text(0.035, 0.945, f"{row.case_id}  |  {label}", fontsize=22, color=GREEN_DARK,
             fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH), weight="bold"))
    fig.text(0.035, 0.91, f"最终预测：{pred}　　E07代表切片：{z}　　窗宽/窗位：800/200 HU",
             fontsize=10.5, color=MUTED, fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    panels = [("NCCT 平扫", data["ncct"], False), ("真实 CTA", data["real"], False),
              ("生成 CTA", data["generated"], False), ("绝对误差", data["error"], True)]
    for axis, (label_text, volume, is_error) in zip(axes, panels):
        if is_error:
            mappable = panel_image(axis, volume, z, main_crop, error=True, roi=data["eval_roi"],
                                   cbar=True, background=data["real"])
        else:
            panel_image(axis, volume, z, main_crop,
                        prior=data["prior_e07"] if label_text.startswith("NCCT") else None,
                        zoom_bounds=roi_bbox)
        axis.set_title(label_text, fontsize=10, color=INK,
                       fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        axis.set_axis_off()
    cbar = fig.colorbar(mappable, ax=axes[3], fraction=0.045, pad=0.025)
    cbar.set_label("HU", fontsize=8, fontfamily=FONT_EN)
    cbar.ax.tick_params(labelsize=7)
    mechanism_z = int(row.mechanism_e07_slice)
    mechanism_roi_slice = data["eval_roi"][:, :, mechanism_z]
    mechanism_zoom = local_crop_bounds(mechanism_roi_slice, spacing)
    zoom_axes = [fig.add_subplot(grid[1, i]) for i in range(4)]
    for axis, (label_text, volume, is_error) in zip(zoom_axes, [
        ("主动脉局部：平扫CT", data["ncct"], False), ("主动脉局部：真实CTA", data["real"], False),
        ("主动脉局部：生成CTA", data["generated"], False), ("主动脉局部：误差", data["error"], True)]):
        if is_error:
            panel_image(axis, volume, mechanism_z, mechanism_zoom, error=True,
                        roi=data["eval_roi"], background=data["real"])
        else:
            panel_image(axis, volume, mechanism_z, mechanism_zoom,
                        prior=data["prior_e07"] if label_text.startswith("主动脉局部：平扫") else None)
        axis.set_title(label_text, fontsize=9, color=INK,
                       fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        axis.set_axis_off()
    bottom_axes = [fig.add_subplot(grid[2, i]) for i in range(4)]
    prob_ax = bottom_axes[0]
    local_summary = probability_panel(prob_ax, row, local_record, small=True)
    prob_ax.set_title("夹层阳性概率", fontsize=9, color=INK,
                      fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    prior_ax = bottom_axes[1]
    prior_ax.imshow(np.asarray(local_record["patch_weights_mechanism_axial"]).T, origin="lower", vmin=0, vmax=1,
                    cmap="Greens", interpolation="nearest", aspect="equal")
    prior_ax.set_title("模型主动脉Patch占据权重", fontsize=9, color=INK,
                       fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    prior_ax.set_xticks(range(10)); prior_ax.set_yticks(range(10))
    prior_ax.grid(color="white", linewidth=0.4)
    prior_ax.tick_params(labelsize=6, length=0)
    prior_ax.set_xlabel(f"局部机制切片 z={mechanism_z}", fontsize=7,
                        fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    metrics_ax = bottom_axes[2]
    metrics_ax.axis("off")
    metrics_ax.text(0.02, 0.94,
                    f"ROI MAE  {row.roi_mae_hu:.2f} HU\nROI PSNR {row.roi_psnr_db:.2f} dB\nROI SSIM {row.roi_ssim:.4f}\nError P99 cap {ERROR_MAX:.2f} HU",
                    transform=metrics_ax.transAxes, ha="left", va="top", fontsize=9.4,
                    color=INK, fontfamily=FONT_EN, linespacing=1.5)
    mechanism_ax = bottom_axes[3]
    mechanism_ax.axis("off")
    mechanism_ax.text(0.02, 0.96, "局部分支内部残差Logit分解", transform=mechanism_ax.transAxes,
                      ha="left", va="top", fontsize=8.5, color=INK,
                      fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    lines = []
    for name in ("R-503", "R-1208"):
        item = local_record["members"][name]
        lines.append(f"{name}: {item['global_logit']:+.3f} + {item['effective_local_residual_logit']:+.3f} = {item['final_logit']:+.3f}")
    lines.append(f"Mean p+: {local_record['mean_member_probability_before_local_residual']:.3f} -> {local_record['mean_member_probability_after_local_residual']:.3f}")
    mechanism_ax.text(0.02, 0.72, "\n".join(lines), transform=mechanism_ax.transAxes, ha="left", va="top",
                     fontsize=8.3, color=INK, fontfamily=FONT_EN, linespacing=1.5)
    fig.text(0.035, 0.035,
             "概率均为夹层阳性概率；Patch权重由TotalSegmentator主动脉硬掩膜经正式分类物理投影和Patch占据计算得到。",
             fontsize=8, color=MUTED, fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    svg_path = OUT / "figures/supplementary" / f"{row.case_id}_local_mechanism.svg"
    fig.savefig(svg_path, format="svg")
    plt.close(fig)


def draw_coronal(row: pd.Series, data: dict, path: Path) -> None:
    roi = data["eval_roi"]
    ys = np.flatnonzero(roi.sum(axis=(0, 2)) > 0)
    if not len(ys):
        raise ValueError(f"E07 ROI has no coronal extent for {row.case_id}")
    y = int(ys[len(ys) // 2])
    points = np.argwhere(roi[:, y, :])
    low, high = points.min(axis=0), points.max(axis=0) + 1
    center = (low + high - 1) / 2
    size_x = max(40, int((high[0] - low[0]) * 2.0 + 50))
    size_z = max(50, int((high[1] - low[1]) * 2.0 + 50))
    x0, x1 = max(0, int(center[0] - size_x / 2)), min(roi.shape[0], int(center[0] + size_x / 2))
    z0, z1 = max(0, int(center[1] - size_z / 2)), min(roi.shape[2], int(center[1] + size_z / 2))
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), dpi=180, facecolor="white")
    for axis, volume, name, is_error in zip(axes,
            (data["ncct"], data["real"], data["generated"], data["error"]),
            ("NCCT平扫", "真实CTA", "生成CTA", "绝对误差"), (False, False, False, True)):
        if is_error:
            axis.imshow(data["real"][x0:x1, y, z0:z1].T, origin="lower", cmap="gray",
                        vmin=HU_LOW, vmax=HU_HIGH, interpolation="bilinear")
            view = volume[x0:x1, y, z0:z1].T.copy()
            view[~roi[x0:x1, y, z0:z1].T] = np.nan
            axis.imshow(view, origin="lower", cmap="inferno", vmin=0, vmax=ERROR_MAX, interpolation="nearest")
        else:
            axis.imshow(volume[x0:x1, y, z0:z1].T, origin="lower", cmap="gray", vmin=HU_LOW, vmax=HU_HIGH,
                        interpolation="bilinear")
        axis.set_title(name, fontsize=10, fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
        axis.axis("off")
    fig.suptitle(f"{row.case_id} 冠状位补充视图　y={y}（E07参考空间）", x=0.04, ha="left", y=0.98,
                 fontsize=12, color=GREEN_DARK, fontproperties=font_manager.FontProperties(fname=str(FONT_CJK_PATH)))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    started = time.monotonic()
    selected = pd.read_csv(OUT / "results/selected_cases.csv")
    metrics = pd.read_csv(OUT / "results/val40_case_metrics.csv")
    slices = pd.read_csv(OUT / "results/case_slice_metrics.csv")
    id_map = (pd.read_csv(OUT / "results/case_id_map_internal.csv")
              .drop_duplicates("anonymous_case_id").set_index("anonymous_case_id"))
    if len(selected) != 6 or selected.case_id.nunique() != 6 or len(metrics) != 40:
        raise ValueError("Expected six selected cases and a complete Val40 metrics table")
    local_path = OUT / "results/local_residual_logits.json"
    stored_local = json.loads(local_path.read_text(encoding="utf-8")) if local_path.is_file() else {}
    cached_by_source = {record["source_anonymous_case_id"]: record for record in stored_local.values()}
    if cached_by_source:
        audit_identity = json.loads((OUT / "results/audit.json").read_text(encoding="utf-8"))["model_identity"]
        config = json.loads((PACKAGE / "configs/final_system.json").read_text(encoding="utf-8"))
        if (audit_identity["config_sha256"] != audit_identity["manifest_config_sha256"]
                or audit_identity["system"] != "V5+E16 G2"
                or config["weights"][6]["sha256"] != audit_identity["weight_sha256"]["R-503"]
                or config["weights"][7]["sha256"] != audit_identity["weight_sha256"]["R-1208"]):
            raise ValueError("Stored local residual logits do not match the frozen final model identity")
        for record in cached_by_source.values():
            if any(not item["final_equals_global_plus_residual"] for item in record["members"].values()):
                raise ValueError("Stored local residual logit decomposition failed")
    missing_rows = selected[~selected.source_anonymous_case_id.isin(cached_by_source)]
    if len(missing_rows):
        replay, models = load_replay_and_models(selected)
    else:
        replay, models = {}, {}
    local_records = {}
    case_data = {}
    slice_audit = []
    for _, row in selected.iterrows():
        case_id = row.source_anonymous_case_id
        real_id = id_map.loc[case_id, "real_case_id"]
        grid_data = load_case_grid(real_id)
        prior_mask, prior_affine, prior_digest = load_prior(real_id, Path(grid_data["source_paths"][0]))
        if case_id in cached_by_source:
            local_record = dict(cached_by_source[case_id])
            if local_record["aorta_prior_mask_sha256"] != prior_digest:
                raise ValueError(f"Stored Patch weights use a different TotalSegmentator prior for {row.case_id}")
            for member, probability_column in (("R-503", "p_r503"), ("R-1208", "p_r1208")):
                if abs(local_record["members"][member]["historical_final_probability"]
                       - float(getattr(row, probability_column))) > 1e-6:
                    raise ValueError(f"Stored local residual probability does not match {row.case_id}, {member}")
            local_record["case_id"] = row.case_id
        else:
            replay_record = replay[real_id]
            local_record = replay_local_logits(row, grid_data, prior_mask, prior_affine, models, replay_record)
        local_records[row.case_id] = local_record
        case_data[row.case_id] = grid_data
        axial_rows = slices[slices.real_case_id == real_id]
        for key in ("representative_e07_slice", "mechanism_e07_slice"):
            z = int(getattr(row, key))
            matched = axial_rows[axial_rows.e07_roi_slice_index == z]
            if matched.empty:
                raise ValueError(f"Selected E07 cut missing from slice audit for {row.case_id}")
            slice_row = matched.iloc[0]
            physical_position = grid_data["local_affine"] @ np.array([0.0, 0.0, float(z), 1.0])
            slice_audit.append({
                "case_id": row.case_id,
                "cut_type": "代表性切片" if key.startswith("representative") else "局部机制切片",
                "e07_slice_index": z,
                "slice_world_z_mm": float(physical_position[2]),
                "slice_roi_area_mm2": float(slice_row.roi_area_mm2),
                "slice_roi_voxels": int(slice_row.roi_voxel_count),
                "slice_roi_mae_hu": float(slice_row.slice_roi_mae_hu),
                "slice_signed_bias_hu": float(slice_row.slice_signed_bias_hu),
                "slice_reason": row.representative_reason if key.startswith("representative") else row.mechanism_reason,
                "evaluation_space": "E07 reference ROI physical grid, 2 mm axial plane",
            })
        json_path = OUT / "results/local_residual_logits.json"
        json_path.write_text(json.dumps(local_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        del prior_mask, prior_affine
        gc.collect()
    pd.DataFrame(slice_audit).to_csv(OUT / "results/selected_slice_audit.csv", index=False,
                                    encoding="utf-8-sig", float_format="%.8g")
    write_case_analysis(selected, local_records)
    selected_index = selected.set_index("case_id", drop=False)
    selected_success = [selected_index.loc[key] for key in ("S01", "S02")]
    selected_difficult = [selected_index.loc[key] for key in ("F01", "F03")]
    fig_dir = OUT / "figures"
    draw_main_page(selected_success, case_data, local_records, "success",
                   fig_dir / "success_cases.png", fig_dir / "success_cases.svg")
    draw_main_page(selected_difficult, case_data, local_records, "difficult",
                   fig_dir / "difficult_cases.png", fig_dir / "difficult_cases.svg")
    for _, row in selected.iterrows():
        draw_individual(row, case_data[row.case_id], local_records[row.case_id],
                        fig_dir / "individual" / f"{row.case_id}.png")
        draw_coronal(row, case_data[row.case_id], fig_dir / "supplementary" / f"{row.case_id}_coronal.png")
    ppt_dir = OUT / "PPT"
    ppt_dir.mkdir(exist_ok=True)
    (fig_dir / "success_cases.png").replace(ppt_dir / "成功案例分析.png")
    (fig_dir / "difficult_cases.png").replace(ppt_dir / "困难与失败案例分析.png")
    # Keep the canonical figures directory complete for direct reuse.
    import shutil
    shutil.copy2(ppt_dir / "成功案例分析.png", fig_dir / "success_cases.png")
    shutil.copy2(ppt_dir / "困难与失败案例分析.png", fig_dir / "difficult_cases.png")
    runtime = time.monotonic() - started
    audit_path = OUT / "results/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    previous_member_forwards = int(audit.get("total_local_member_forwards", audit.get("selected_local_residual_replays", 0)))
    new_member_forwards = int(len(missing_rows) * 2)
    audit.update({
        "font_cjk_requested": "宋体",
        "font_cjk_used": FONT_CJK,
        "font_cjk_fallback_reason": "服务器没有可用宋体，使用Noto Sans CJK SC；附OFL许可证",
        "font_english_requested": "Times New Roman",
        "font_english_used": FONT_EN,
        "font_english_fallback_reason": "服务器没有Times New Roman，使用Liberation Serif",
        "window_width_hu": WW,
        "window_level_hu": WL,
        "evaluation_hu_clip": [METRICS.HU_MIN, METRICS.HU_MAX],
        "error_map_global_vmin_hu": 0.0,
        "error_map_global_p99_vmax_hu": ERROR_MAX,
        "error_map_p99_source": "all 40 E07 reference aortic ROI voxels after official HU clipping",
        "visual_space": "E07 reference ROI grid; NCCT and V5 sCTA resampled with official evaluator, CTA reused from fixed E07 cache",
        "model_input_prior_visualized": "TotalSegmentator hard aorta mask, independently projected to E07 grid for contour; not used as evaluation ROI",
        "selected_local_residual_replays": 12,
        "selected_cases_local_member_forwards_this_run": new_member_forwards,
        "selected_cases_local_member_forwards_reused": int((len(selected) - len(missing_rows)) * 2),
        "total_local_member_forwards": previous_member_forwards + new_member_forwards,
        "local_logit_identity_verified": all(member["final_equals_global_plus_residual"]
                                              for item in local_records.values()
                                              for member in item["members"].values()),
        "local_residual_replay_max_probability_abs_difference": max(
            abs(item["members"][name]["probability_after_local_residual"]
                - item["members"][name]["historical_final_probability"])
            for item in local_records.values() for name in item["members"]),
        "case_slice_audit_rows": len(slice_audit),
        "figure_pixels": {"slide": [3840, 2160], "individual": [3000, 2000]},
        "visualization_runtime_seconds": runtime,
    })
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "selected_cases": len(selected),
                      "selected_local_member_forward_outputs": len(selected) * 2,
                      "new_member_forwards_this_run": new_member_forwards,
                      "font_cjk": FONT_CJK, "font_english": FONT_EN,
                      "slide_pixels": [3840, 2160], "individual_count": 6,
                      "error_p99_hu": ERROR_MAX, "runtime_seconds": runtime}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
