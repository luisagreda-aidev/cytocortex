"""Rigorous statistical audit helpers (paired bootstrap CI95/LCB95, ECE, AUROC, param counts)."""
from typing import Dict, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10_000,
    seed: int = 202607,
) -> Dict[str, float]:
    """Paired bootstrap delta = mean(a - b) with two-sided CI95 and one-sided LCB95."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    assert len(xa) == len(xb) and len(xa) > 0
    diffs = xa - xb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    return {
        "mean_a": round(float(xa.mean()), 6),
        "std_a": round(float(xa.std(ddof=1) if len(xa) > 1 else 0.0), 6),
        "mean_b": round(float(xb.mean()), 6),
        "std_b": round(float(xb.std(ddof=1) if len(xb) > 1 else 0.0), 6),
        "delta": round(float(diffs.mean()), 6),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 6),
        "lcb95": round(float(np.percentile(boots, 5.0)), 6),
        "wins": int((diffs > 0).sum()),
        "n_seeds": int(len(diffs)),
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error on predicted probability matrix (N, C) and integer labels (N,)."""
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_auroc(scores: np.ndarray, is_ood: np.ndarray) -> float:
    """Exact rank-based AUROC (higher score = more likely OOD/absent)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_ood, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
