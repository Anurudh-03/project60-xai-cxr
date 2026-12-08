"""Temperature-scale each model on NIH validation and fit Youden-J ensemble thresholds.

How to run:
    python -m src.eval.calibrate
    P60_PROFILE=kaggle python -m src.eval.calibrate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import NIH_LABELS, SHARED_TARGETS  # noqa: E402
from src.data.dataset import resolve_nih_data_paths  # noqa: E402
from src.eval.metrics import expected_calibration_error  # noqa: E402
from src.eval.predict import (  # noqa: E402
    nih_labels_to_shared,
    nih_probs_to_shared,
    predict_logits,
)

DEFAULT_RUNS = ("densenet121", "swin_tiny", "efficientnet_b3")


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid over NumPy arrays."""
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by minimizing pooled BCE over all 14 labels via LBFGS."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.float32)
    log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(torch.clamp(log_t, -4.0, 4.0))
        loss = F.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(torch.exp(torch.clamp(log_t.detach(), -4.0, 4.0)).item())
    return temp_val


def optimal_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose threshold maximizing Youden's J = sensitivity + specificity - 1."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_prob).ravel()
    if len(np.unique(yt)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(yt, yp)
    j = tpr - fpr
    finite_mask = np.isfinite(thresholds)
    if not np.any(finite_mask):
        return 0.5
    valid_indices = np.flatnonzero(finite_mask)
    best_rel = int(np.argmax(j[valid_indices]))
    return float(np.clip(thresholds[valid_indices[best_rel]], 0.0, 1.0))


def _mean_ece_14(y_true_14: np.ndarray, y_prob_14: np.ndarray) -> tuple[float, dict[str, float]]:
    per_label: dict[str, float] = {}
    for col_idx, name in enumerate(NIH_LABELS):
        per_label[name] = expected_calibration_error(y_true_14[:, col_idx], y_prob_14[:, col_idx])
    mean_ece = float(np.mean(list(per_label.values())))
    return mean_ece, per_label


def calibrate_models(
    val_logits_by_run: dict[str, np.ndarray],
    val_labels_14: np.ndarray,
    runs: tuple[str, ...] | list[str] = DEFAULT_RUNS,
) -> dict[str, Any]:
    """Fit temperatures, calibrate probs, compute ensemble thresholds and validation ECEs."""
    temperatures: dict[str, float] = {}
    val_ece: dict[str, Any] = {}
    calibrated_shared_probs: list[np.ndarray] = []

    for run in runs:
        logits = val_logits_by_run[run]
        probs_before = sigmoid_np(logits)
        ece_before, ece_before_per_label = _mean_ece_14(val_labels_14, probs_before)

        temp = fit_temperature(logits, val_labels_14)
        temperatures[run] = temp

        probs_after = sigmoid_np(logits / temp)
        ece_after, ece_after_per_label = _mean_ece_14(val_labels_14, probs_after)

        val_ece[run] = {
            "before": ece_before,
            "after": ece_after,
            "per_label_before": ece_before_per_label,
            "per_label_after": ece_after_per_label,
        }
        calibrated_shared_probs.append(nih_probs_to_shared(probs_after))

    ens_shared_probs = np.mean(np.stack(calibrated_shared_probs, axis=0), axis=0)
    shared_labels = nih_labels_to_shared(val_labels_14)

    thresholds: dict[str, float] = {}
    ens_ece_per_target: dict[str, float] = {}
    for col_idx, target in enumerate(SHARED_TARGETS.keys()):
        thresholds[target] = optimal_youden_threshold(
            shared_labels[:, col_idx], ens_shared_probs[:, col_idx]
        )
        ens_ece_per_target[target] = expected_calibration_error(
            shared_labels[:, col_idx], ens_shared_probs[:, col_idx]
        )

    val_ece["ensemble_shared"] = {
        "mean_ece": float(np.mean(list(ens_ece_per_target.values()))),
        "per_target": ens_ece_per_target,
    }

    return {
        "runs": list(runs),
        "temperatures": temperatures,
        "thresholds": thresholds,
        "val_ece": val_ece,
    }


def _load_or_predict_val_logits(
    run: str,
    npy_path: Path,
    index_path: Path,
    results_dir: Path,
    expected_len: int,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    preds_dir = results_dir / "preds"
    cache_path = preds_dir / f"{run}_nih_val_logits.npy"
    if cache_path.is_file():
        arr = np.load(cache_path)
        if len(arr) == expected_len:
            return arr

    logits = predict_logits(
        model_run=run,
        npy_path=npy_path,
        index_csv=index_path,
        split="val",
        batch_size=batch_size,
        results_dir=results_dir,
        num_workers=num_workers,
    )
    preds_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, logits)
    return logits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling on NIH validation and Youden-J thresholds."
    )
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    npy_path, index_path = resolve_nih_data_paths(paths)
    index_df = pd.read_csv(index_path)
    val_df = index_df[index_df["split"] == "val"].reset_index(drop=True)
    val_labels_14 = val_df[list(NIH_LABELS)].to_numpy(dtype=np.float32)

    val_logits_by_run: dict[str, np.ndarray] = {}
    for run in args.runs:
        val_logits_by_run[run] = _load_or_predict_val_logits(
            run=run,
            npy_path=npy_path,
            index_path=index_path,
            results_dir=results_dir,
            expected_len=len(val_df),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    calib = calibrate_models(val_logits_by_run, val_labels_14, runs=args.runs)
    out_path = results_dir / "calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    print(f"Saved {out_path}\n")
    print(f"{'Model':<18} {'Temp T':>10} {'ECE Before':>12} {'ECE After':>12}")
    print("-" * 56)
    for run in args.runs:
        ece_info = calib["val_ece"][run]
        print(
            f"{run:<18} {calib['temperatures'][run]:>10.4f} "
            f"{ece_info['before']:>12.5f} {ece_info['after']:>12.5f}"
        )

    print(f"\n{'Shared Target':<22} {'Threshold (Youden J)':>22}")
    print("-" * 46)
    for target, thr in calib["thresholds"].items():
        print(f"{target:<22} {thr:>22.4f}")


if __name__ == "__main__":
    main()
