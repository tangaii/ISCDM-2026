import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def binary_metrics(y, logits_or_prob, threshold=0.5):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(logits_or_prob, dtype=np.float64)
    if p.min() < 0 or p.max() > 1:
        p = expit(p)
    pred = (p >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sen = tp / max(tp + fn, 1)
    spe = tn / max(tn + fp, 1)
    acc = (tp + tn) / max(len(y), 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives and negatives:
        ranks = rankdata(p, method="average")
        auc = float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    else:
        auc = float("nan")
    return {"auroc": auc, "acc": acc, "sen": sen, "spe": spe, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "threshold": threshold}


def generation_metrics(pred, target):
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    psnr = float(20 * np.log10(4000.0) - 10 * np.log10(max(mse, 1e-12)))
    # Global SSIM on normalized values, stable for volume-level comparison.
    x = np.clip(pred, -1000, 3000) / 4000.0
    y = np.clip(target, -1000, 3000) / 4000.0
    c1, c2 = 0.01**2, 0.03**2
    mux, muy = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    vxy = ((x - mux) * (y - muy)).mean()
    ssim = float((2*mux*muy+c1)*(2*vxy+c2) / ((mux*mux+muy*muy+c1)*(vx+vy+c2)))
    return {"mae_hu": mae, "psnr_db": psnr, "ssim_global": ssim}

