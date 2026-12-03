"""PyTorch Dataset and transforms for NIH ChestX-ray14 224x224 .npy memmaps.

How to run:
    python -m src.data.dataset --split val --limit 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import NIH_LABELS  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_nih_data_paths(paths: dict[str, str]) -> tuple[Path, Path]:
    """Resolve nih_224.npy and nih_index.csv paths from configs/paths.yaml profile."""
    nih_224_cfg = Path(paths["nih_224"])
    work_dir = Path(paths["work_dir"])

    if nih_224_cfg.suffix == ".npy":
        npy_path = nih_224_cfg
    elif (nih_224_cfg / "nih_224.npy").is_file():
        npy_path = nih_224_cfg / "nih_224.npy"
    else:
        npy_path = work_dir / "nih_224.npy"

    if paths.get("nih_index"):
        index_path = Path(paths["nih_index"])
    elif (npy_path.parent / "nih_index.csv").is_file():
        index_path = npy_path.parent / "nih_index.csv"
    else:
        index_path = work_dir / "nih_index.csv"

    return npy_path, index_path


def _repeat_to_3_and_normalize(tensor_1hw: torch.Tensor) -> torch.Tensor:
    """Repeat a (1, H, W) [0, 1] tensor to 3 channels and apply ImageNet normalization."""
    tensor_3hw = tensor_1hw.repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor_3hw.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor_3hw.dtype).view(3, 1, 1)
    return (tensor_3hw - mean) / std


def build_nih_transform(split: str, img_size: int = 224) -> Callable[[np.ndarray], torch.Tensor]:
    """Build deterministic or training transform for a (H, W) uint8 grayscale array."""
    if split == "train":
        pil_aug = T.Compose(
            [
                T.RandomResizedCrop(
                    img_size,
                    scale=(0.8, 1.0),
                    ratio=(0.95, 1.05),
                ),
                T.RandomRotation(10),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.ToTensor(),
            ]
        )

        def _train_transform(img_hw: np.ndarray) -> torch.Tensor:
            pil_img = Image.fromarray(img_hw, mode="L")
            t1 = pil_aug(pil_img)
            return _repeat_to_3_and_normalize(t1)

        return _train_transform

    def _eval_transform(img_hw: np.ndarray) -> torch.Tensor:
        arr = np.array(img_hw, dtype=np.float32, copy=True) / 255.0
        t1 = torch.from_numpy(arr).unsqueeze(0)
        return _repeat_to_3_and_normalize(t1)

    return _eval_transform


class NIHMemmapDataset(Dataset):
    """Dataset reading 224x224 grayscale images from a .npy memmap via nih_index.csv."""

    def __init__(
        self,
        npy_path: str | Path,
        index_df: pd.DataFrame,
        split: str,
        img_size: int = 224,
        train_fraction: float = 1.0,
        seed: int = 42,
        max_samples: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")

        sub = index_df[index_df["split"] == split].copy().reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No rows found for split='{split}' in nih_index.csv.")

        if split == "train" and train_fraction < 1.0:
            if not (0.0 < train_fraction <= 1.0):
                raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}.")
            n_keep = max(1, int(round(len(sub) * train_fraction)))
            rng = np.random.default_rng(seed)
            chosen = np.sort(rng.choice(len(sub), size=n_keep, replace=False))
            sub = sub.iloc[chosen].reset_index(drop=True)

        if max_samples is not None and max_samples < len(sub):
            rng = np.random.default_rng(seed)
            chosen = np.sort(rng.choice(len(sub), size=max_samples, replace=False))
            sub = sub.iloc[chosen].reset_index(drop=True)

        self.npy_path = str(npy_path)
        self.split = split
        self.img_size = int(img_size)
        self.image_ids = sub["image_id"].astype(str).tolist()
        self.npy_rows = sub["npy_row"].astype(np.int64).to_numpy()
        self.labels = sub[list(NIH_LABELS)].to_numpy(dtype=np.float32)
        self.transform = build_nih_transform(split=split, img_size=self.img_size)
        self._mmap: np.ndarray | None = None

    def _get_mmap(self) -> np.ndarray:
        if self._mmap is None:
            self._mmap = np.load(self.npy_path, mmap_mode="r")
        return self._mmap

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state

    def __len__(self) -> int:
        return len(self.npy_rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = self._get_mmap()
        img_hw = arr[int(self.npy_rows[idx])]
        x = self.transform(img_hw)
        y = torch.from_numpy(self.labels[idx].copy())
        return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect samples from NIHMemmapDataset.")
    parser.add_argument("--profile", type=str, default=None, help="paths.yaml profile override.")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Split to inspect.",
    )
    parser.add_argument("--limit", type=int, default=4, help="Max samples to inspect.")
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    npy_path, index_path = resolve_nih_data_paths(paths)
    index_df = pd.read_csv(index_path)
    ds = NIHMemmapDataset(npy_path=npy_path, index_df=index_df, split=args.split, max_samples=args.limit)
    x, y = ds[0]
    print(f"Dataset split={args.split} len={len(ds)}, sample x={tuple(x.shape)} {x.dtype}, y={tuple(y.shape)} {y.dtype}")


if __name__ == "__main__":
    main()
