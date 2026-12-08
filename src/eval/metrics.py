"""Evaluation metrics and bootstrap confidence intervals for Project 60.

How to run:
    python -m src.eval.metrics
"""

from __future__ import annotations

import argparse
from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _ensure_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")
    return arr


def per_label_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Compute AUROC per label column; returns np.nan when a column has a single class."""
    yt = _ensure_2d(y_true)
    yp = _ensure_2d(y_prob)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}.")

    scores = np.full(yt.shape[1], np.nan, dtype=np.float64)
    for col in range(yt.shape[1]):
        if len(np.unique(yt[:, col])) < 2:
            continue
        scores[col] = float(roc_auc_score(yt[:, col], yp[:, col]))
    return scores


def mean_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute macro mean AUROC across labels with both positive and negative samples."""
    scores = per_label_auroc(y_true, y_prob)
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return float("nan")
    return float(np.mean(valid))


def per_label_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Compute AUPRC per label column; returns np.nan when a column has a single class."""
    yt = _ensure_2d(y_true)
    yp = _ensure_2d(y_prob)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}.")

    scores = np.full(yt.shape[1], np.nan, dtype=np.float64)
    for col in range(yt.shape[1]):
        if len(np.unique(yt[:, col])) < 2:
            continue
        scores[col] = float(average_precision_score(yt[:, col], yp[:, col]))
    return scores


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute binary Expected Calibration Error (ECE) for one label."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}.")
    if len(yt) == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    yp_clipped = np.clip(yp, 0.0, 1.0)
    bin_ids = np.minimum((yp_clipped * n_bins).astype(np.int64), n_bins - 1)
    n_total = float(len(yt))
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp_clipped[mask]))
        ece += (count / n_total) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n: int = 1000,
    seed: int = 42,
    groups: np.ndarray | list | None = None,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute (ci_low, ci_high) via bootstrap resampling over images (or groups)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob)
    n_rows = len(yt)
    if n_rows != len(yp):
        raise ValueError(f"Length mismatch: y_true={n_rows}, y_prob={len(yp)}.")
    if n_rows == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    replicates: list[float] = []

    if groups is None:
        for _ in range(n):
            idx = rng.integers(0, n_rows, size=n_rows)
            val = float(metric_fn(yt[idx], yp[idx]))
            if not np.isnan(val):
                replicates.append(val)
    else:
        grp_arr = np.asarray(groups)
        if len(grp_arr) != n_rows:
            raise ValueError(f"groups length {len(grp_arr)} != {n_rows}.")
        unique_groups, inverse = np.unique(grp_arr, return_inverse=True)
        group_indices = [np.flatnonzero(inverse == g) for g in range(len(unique_groups))]
        n_groups = len(unique_groups)
        for _ in range(n):
            drawn = rng.integers(0, n_groups, size=n_groups)
            idx = np.concatenate([group_indices[g] for g in drawn])
            val = float(metric_fn(yt[idx], yp[idx]))
            if not np.isnan(val):
                replicates.append(val)

    if not replicates:
        return float("nan"), float("nan")

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(replicates, [low_q, high_q])
    return float(ci_low), float(ci_high)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity check evaluation metrics on fake data.")
    parser.parse_args()
    y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.float32)
    y_prob = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.8], [0.2, 0.2]], dtype=np.float32)
    print(f"per_label_auroc={per_label_auroc(y_true, y_prob)}, mean={mean_auroc(y_true, y_prob):.4f}")
    print(f"ece_col0={expected_calibration_error(y_true[:, 0], y_prob[:, 0]):.4f}")


if __name__ == "__main__":
    main()
