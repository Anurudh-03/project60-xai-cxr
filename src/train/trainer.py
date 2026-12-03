"""Training, validation, checkpointing, and test-inference engine for Project 60.

How to run:
    python -m src.train.train --config configs/densenet121.yaml [--smoke]
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_ctx(enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def smoothed_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Compute BCEWithLogitsLoss with target = t*(1 - eps) + eps/2."""
    smoothed = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    return nn.functional.binary_cross_entropy_with_logits(logits, smoothed)


def compute_mean_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute macro mean AUROC over label columns, skipping single-class columns."""
    aucs: list[float] = []
    for col_idx in range(y_true.shape[1]):
        col_y = y_true[:, col_idx]
        if len(np.unique(col_y)) < 2:
            continue
        aucs.append(float(roc_auc_score(col_y, y_score[:, col_idx])))
    if not aucs:
        return float("nan")
    return float(np.mean(aucs))


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup for warmup_steps, then cosine decay down to min_lr."""
    min_factor = min(1.0, float(min_lr) / float(base_lr)) if base_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        s = step + 1
        if warmup_steps > 0 and s <= warmup_steps:
            return float(s) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(s - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _save_checkpoint_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _append_metrics_row(metrics_csv: Path, row: dict[str, Any]) -> None:
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch", "train_loss", "val_loss", "val_mean_auroc", "epoch_seconds"]
    write_header = not metrics_csv.exists() or metrics_csv.stat().st_size == 0
    with metrics_csv.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    device: torch.device,
    label_smoothing: float,
    amp_enabled: bool,
    grad_clip: float = 1.0,
) -> float:
    """Run one training epoch and return mean sample-weighted training loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with _autocast_ctx(amp_enabled):
            logits = model(x)
            loss = smoothed_bce_with_logits(logits, y, label_smoothing=label_smoothing)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_smoothing: float,
    amp_enabled: bool,
) -> tuple[float, float]:
    """Evaluate model on val loader and return (val_loss, val_mean_auroc)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for x, y in tqdm(loader, desc="Val", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with _autocast_ctx(amp_enabled):
            logits = model(x)
            loss = smoothed_bce_with_logits(logits, y, label_smoothing=label_smoothing)

        probs = torch.sigmoid(logits.float())
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_targets.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_probs, axis=0)
    mean_auroc = compute_mean_auroc(y_true, y_score)
    return total_loss / max(1, total_samples), mean_auroc


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> np.ndarray:
    """Run inference over a loader and return float32 logits array (N, num_classes)."""
    model.eval()
    chunks: list[np.ndarray] = []
    for x, _ in tqdm(loader, desc="Predict", leave=False):
        x = x.to(device, non_blocking=True)
        with _autocast_ctx(amp_enabled):
            logits = model(x)
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def fit_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    test_image_ids: list[str],
    cfg: dict[str, Any],
    device: torch.device,
    effective_run_name: str,
    full_train_size: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train with auto-resume + early stopping, then predict NIH test logits from best.pt."""
    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt_dir = results_dir / "checkpoints" / effective_run_name
    log_dir = results_dir / "logs" / effective_run_name
    preds_dir = results_dir / "preds"

    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    metrics_csv = log_dir / "metrics.csv"

    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    epochs = 1 if smoke else int(cfg["epochs"])
    warmup_steps = int(cfg.get("warmup_steps", 300))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    patience = int(cfg.get("patience", 2))

    amp_enabled = device.type == "cuda"
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        base_lr=lr,
        min_lr=1e-6,
    )
    scaler = _make_grad_scaler(enabled=amp_enabled)

    start_epoch = 1
    best_metric = float("-inf")
    epochs_without_improvement = 0

    if last_ckpt_path.is_file() and not smoke:
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", float("-inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        print(
            f"Resumed from {last_ckpt_path} at epoch {start_epoch} "
            f"(best_val_mean_auroc={best_metric:.4f})."
        )

    for epoch in range(start_epoch, epochs + 1):
        if epochs_without_improvement >= patience:
            print(f"Early stopping already reached (patience={patience}).")
            break

        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            label_smoothing=label_smoothing,
            amp_enabled=amp_enabled,
            grad_clip=1.0,
        )
        val_loss, val_mean_auroc = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            label_smoothing=label_smoothing,
            amp_enabled=amp_enabled,
        )
        epoch_seconds = time.perf_counter() - t0

        improved = (not math.isnan(val_mean_auroc)) and (val_mean_auroc > best_metric)
        if improved:
            best_metric = val_mean_auroc
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_metric": best_metric,
            "epochs_without_improvement": epochs_without_improvement,
            "config": cfg,
        }
        if improved or not best_ckpt_path.is_file():
            _save_checkpoint_atomic(ckpt_payload, best_ckpt_path)
        _save_checkpoint_atomic(ckpt_payload, last_ckpt_path)

        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_mean_auroc": f"{val_mean_auroc:.6f}" if not math.isnan(val_mean_auroc) else "nan",
            "epoch_seconds": f"{epoch_seconds:.2f}",
        }
        _append_metrics_row(metrics_csv, row)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | val_mean_auroc={val_mean_auroc:.6f} | "
            f"epoch_seconds={epoch_seconds:.2f}"
        )

        if smoke and full_train_size is not None and len(train_loader.dataset) > 0:
            est_full_sec = epoch_seconds * (float(full_train_size) / float(len(train_loader.dataset)))
            print(
                f"SMOKE TIMING: {epoch_seconds:.2f}s for {len(train_loader.dataset)} train images; "
                f"estimated full epoch ({full_train_size} train images) = {est_full_sec:.2f}s "
                f"({est_full_sec / 60.0:.2f} min)"
            )

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    logits = predict_logits(model, test_loader, device=device, amp_enabled=amp_enabled)
    preds_dir.mkdir(parents=True, exist_ok=True)
    logits_path = preds_dir / f"{effective_run_name}_nih_test_logits.npy"
    ids_path = preds_dir / "nih_test_ids.csv"
    np.save(logits_path, logits)
    pd.DataFrame({"image_id": test_image_ids}).to_csv(ids_path, index=False)

    print(f"Saved test logits {logits.shape} to {logits_path}")
    print(f"Saved test image IDs ({len(test_image_ids)}) to {ids_path}")

    return {
        "best_metric": best_metric,
        "best_ckpt_path": str(best_ckpt_path),
        "last_ckpt_path": str(last_ckpt_path),
        "metrics_csv": str(metrics_csv),
        "logits_path": str(logits_path),
        "ids_path": str(ids_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trainer module; run training via src.train.train.")
    parser.parse_args()
    print("Run training via: python -m src.train.train --config configs/densenet121.yaml [--smoke]")


if __name__ == "__main__":
    main()
