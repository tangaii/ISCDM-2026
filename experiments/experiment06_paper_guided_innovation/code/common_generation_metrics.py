"""Identical generation and binary classification metrics for all experiment arms."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scipy.ndimage import uniform_filter
from skimage.metrics import structural_similarity


HU_MIN = -1000.0
HU_MAX = 3000.0
HU_RANGE = HU_MAX - HU_MIN
SSIM_WINDOW = 7


def local_ssim_3d_chunked(target: np.ndarray, prediction: np.ndarray) -> float:
    """Compute the shared 7x7x7 SSIM with bounded memory along axis 2."""
    pad = SSIM_WINDOW // 2
    depth = target.shape[2]
    if depth <= 2 * pad:
        return float(
            structural_similarity(
                target,
                prediction,
                data_range=HU_RANGE,
                win_size=SSIM_WINDOW,
                gaussian_weights=False,
                use_sample_covariance=True,
                channel_axis=None,
            )
        )

    sample_count = SSIM_WINDOW**3
    covariance_scale = sample_count / (sample_count - 1)
    c1 = (0.01 * HU_RANGE) ** 2
    c2 = (0.03 * HU_RANGE) ** 2
    chunk_depth = 24
    total_ssim = 0.0
    total_voxels = 0

    for z_start in range(pad, depth - pad, chunk_depth):
        z_end = min(depth - pad, z_start + chunk_depth)
        source_start = z_start - pad
        source_end = z_end + pad
        target_chunk = target[:, :, source_start:source_end]
        prediction_chunk = prediction[:, :, source_start:source_end]

        target_mean = uniform_filter(target_chunk, size=SSIM_WINDOW)
        prediction_mean = uniform_filter(prediction_chunk, size=SSIM_WINDOW)
        target_square_mean = uniform_filter(target_chunk * target_chunk, size=SSIM_WINDOW)
        prediction_square_mean = uniform_filter(prediction_chunk * prediction_chunk, size=SSIM_WINDOW)
        cross_mean = uniform_filter(target_chunk * prediction_chunk, size=SSIM_WINDOW)

        target_variance = covariance_scale * (target_square_mean - target_mean * target_mean)
        prediction_variance = covariance_scale * (prediction_square_mean - prediction_mean * prediction_mean)
        covariance = covariance_scale * (cross_mean - target_mean * prediction_mean)
        numerator = (2.0 * target_mean * prediction_mean + c1) * (2.0 * covariance + c2)
        denominator = (target_mean * target_mean + prediction_mean * prediction_mean + c1) * (
            target_variance + prediction_variance + c2
        )
        local_ssim = numerator / denominator
        core = local_ssim[pad:-pad, pad:-pad, pad : pad + (z_end - z_start)]
        total_ssim += float(core.sum(dtype=np.float64))
        total_voxels += core.size

    return total_ssim / total_voxels


def generation_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    prediction = np.asarray(prediction, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("generation metrics require equal-shape 3-D volumes")
    prediction = np.clip(prediction, HU_MIN, HU_MAX)
    target = np.clip(target, HU_MIN, HU_MAX)
    error = prediction - target
    mae = float(np.mean(np.abs(error), dtype=np.float64))
    mse = float(np.mean(np.square(error, dtype=np.float32), dtype=np.float64))
    psnr = float(20.0 * np.log10(HU_RANGE) - 10.0 * np.log10(max(mse, 1e-12)))
    if min(prediction.shape) < SSIM_WINDOW:
        raise ValueError(f"volume too small for {SSIM_WINDOW}^3 SSIM window")
    ssim = local_ssim_3d_chunked(target, prediction)
    return {
        "mae_hu": mae,
        "psnr_db": psnr,
        "ssim_local_3d": ssim,
        "intensity_clip_hu": [HU_MIN, HU_MAX],
        "ssim_window_voxels": [SSIM_WINDOW] * 3,
    }


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.shape != labels.shape or len(labels) == 0:
        raise ValueError("labels and probabilities must be non-empty one-dimensional arrays")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        probabilities = expit(probabilities)
    predicted = probabilities >= threshold
    positive = labels == 1
    negative = labels == 0
    tp = int(np.sum(predicted & positive))
    tn = int(np.sum((~predicted) & negative))
    fp = int(np.sum(predicted & negative))
    fn = int(np.sum((~predicted) & positive))
    positives = int(positive.sum())
    negatives = int(negative.sum())
    if positives and negatives:
        ranks = rankdata(probabilities, method="average")
        auroc = float((ranks[positive].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    else:
        auroc = float("nan")
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / len(labels)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {
        "auroc": auroc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "accuracy": accuracy,
        "f1": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "threshold": float(threshold),
    }


def youden_threshold(labels, probabilities) -> float:
    """Choose Youden-J threshold from train-only (preferably out-of-fold) predictions."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != probabilities.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("calibration data must contain both classes and aligned arrays")
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probabilities)))
    best_threshold = 0.5
    best_score = -np.inf
    best_distance = np.inf
    for threshold in candidates:
        predicted = probabilities >= threshold
        sensitivity = np.mean(predicted[labels == 1])
        specificity = np.mean(~predicted[labels == 0])
        score = sensitivity + specificity - 1.0
        distance = abs(float(threshold) - 0.5)
        if score > best_score or (np.isclose(score, best_score) and distance < best_distance):
            best_score = score
            best_distance = distance
            best_threshold = float(threshold)
    return best_threshold
