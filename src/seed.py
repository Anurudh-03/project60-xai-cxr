"""Deterministic seeding utilities for Python, NumPy, and PyTorch.

How to run:
    python -m src.seed --seed 42
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python ``random``, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify deterministic seeding.")
    parser.add_argument("--seed", type=int, default=42, help="Integer seed value.")
    args = parser.parse_args()
    set_seed(args.seed)
    print(f"Seed set to {args.seed} (torch={torch.initial_seed()})")


if __name__ == "__main__":
    main()
