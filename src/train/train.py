"""CLI entrypoint to train a Project 60 NIH ChestX-ray14 classifier.

Loads hyperparameters and paths from YAML configs, builds train/val/test
DataLoaders (num_workers=2, pin_memory=True), creates a timm backbone, runs
mixed-precision training with checkpoint resume and early stopping, and saves
NIH test logits and image IDs under results/preds/.

How to run:
    python -m src.train.train --config configs/densenet121.yaml
    P60_PROFILE=kaggle python -m src.train.train --config configs/densenet121.yaml --smoke
    P60_PROFILE=kaggle python -m src.train.train --config configs/swin_tiny.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config  # noqa: E402
from src.constants import NIH_LABELS  # noqa: E402
from src.data.dataset import NIHMemmapDataset, resolve_nih_data_paths  # noqa: E402
from src.models.factory import create_model  # noqa: E402
from src.seed import set_seed  # noqa: E402
from src.train.trainer import fit_and_evaluate  # noqa: E402

SMOKE_TRAIN_LIMIT = 2000
SMOKE_VAL_LIMIT = 500


def run_training(
    cfg: dict[str, Any],
    smoke: bool = False,
    pretrained: bool = True,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Build datasets, loaders, model, and execute fit_and_evaluate."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg["batch_size"])
    train_fraction = float(cfg.get("train_fraction", 1.0))
    run_name = str(cfg["run_name"])
    # Keep --smoke outputs separate so smoke benchmarking never blocks real checkpoint resume.
    effective_run_name = f"{run_name}_smoke" if smoke else run_name

    npy_path, index_path = resolve_nih_data_paths(cfg["paths"])
    index_df = pd.read_csv(index_path)

    full_train_count = int((index_df["split"] == "train").sum())
    if train_fraction < 1.0:
        full_train_count = max(1, int(round(full_train_count * train_fraction)))

    train_ds = NIHMemmapDataset(
        npy_path=npy_path,
        index_df=index_df,
        split="train",
        img_size=img_size,
        train_fraction=train_fraction,
        seed=seed,
        max_samples=SMOKE_TRAIN_LIMIT if smoke else None,
    )
    val_ds = NIHMemmapDataset(
        npy_path=npy_path,
        index_df=index_df,
        split="val",
        img_size=img_size,
        seed=seed,
        max_samples=SMOKE_VAL_LIMIT if smoke else None,
    )
    test_ds = NIHMemmapDataset(
        npy_path=npy_path,
        index_df=index_df,
        split="test",
        img_size=img_size,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        timm_name=str(cfg["timm_name"]),
        num_classes=len(NIH_LABELS),
        pretrained=pretrained,
    )

    print(
        f"Training '{effective_run_name}' ({cfg['timm_name']}) on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, smoke={smoke}"
    )

    return fit_and_evaluate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        test_image_ids=test_ds.image_ids,
        cfg=cfg,
        device=device,
        effective_run_name=effective_run_name,
        full_train_size=full_train_count,
        smoke=smoke,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Project 60 NIH classifier.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to model YAML config (e.g., configs/densenet121.yaml).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional paths.yaml profile override (defaults to P60_PROFILE or 'local').",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 1 epoch on 2000 train / 500 val images and print estimated full epoch time.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights (useful for offline CPU tests).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    run_training(cfg=cfg, smoke=args.smoke, pretrained=not args.no_pretrained)


if __name__ == "__main__":
    main()
