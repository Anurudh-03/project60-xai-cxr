"""Load trained checkpoints and predict 14-class NIH logits on any .npy + index CSV.

How to run:
    python -m src.eval.predict --run densenet121 --dataset nih --split val
    P60_PROFILE=kaggle python -m src.eval.predict --run densenet121 --dataset vin
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths, load_yaml  # noqa: E402
from src.constants import NIH_LABELS, SHARED_TARGETS  # noqa: E402
from src.data.dataset import build_nih_transform, resolve_nih_data_paths  # noqa: E402
from src.models.factory import create_model  # noqa: E402
from src.train.trainer import _autocast_ctx  # noqa: E402

DEFAULT_RUN_CONFIGS = {
    "densenet121": Path("configs") / "densenet121.yaml",
    "swin_tiny": Path("configs") / "swin_tiny.yaml",
    "efficientnet_b3": Path("configs") / "efficientnet_b3.yaml",
}


def resolve_vin_data_paths(paths: dict[str, str]) -> tuple[Path, Path]:
    """Resolve vin_224.npy and vin_index.csv paths from configs/paths.yaml profile."""
    vin_224_cfg = Path(paths["vin_224"])
    work_dir = Path(paths["work_dir"])

    if vin_224_cfg.suffix == ".npy":
        npy_path = vin_224_cfg
    elif (vin_224_cfg / "vin_224.npy").is_file():
        npy_path = vin_224_cfg / "vin_224.npy"
    else:
        npy_path = work_dir / "vin_224.npy"

    if paths.get("vin_index"):
        index_path = Path(paths["vin_index"])
    elif (npy_path.parent / "vin_index.csv").is_file():
        index_path = npy_path.parent / "vin_index.csv"
    else:
        index_path = work_dir / "vin_index.csv"

    return npy_path, index_path


def nih_probs_to_shared(probs_14: np.ndarray) -> np.ndarray:
    """Convert (N, 14) NIH probabilities into (N, 9) SHARED_TARGETS probabilities.

    For Nodule/Mass, takes max(prob_Nodule, prob_Mass) per SPEC.md.
    """
    if probs_14.ndim != 2 or probs_14.shape[1] != len(NIH_LABELS):
        raise ValueError(f"Expected shape (N, 14), got {probs_14.shape}.")
    nih_idx = {name: i for i, name in enumerate(NIH_LABELS)}
    cols: list[np.ndarray] = []
    for _, spec in SHARED_TARGETS.items():
        idxs = [nih_idx[lbl] for lbl in spec["nih_labels"]]
        if len(idxs) == 1:
            cols.append(probs_14[:, idxs[0]])
        else:
            cols.append(np.max(probs_14[:, idxs], axis=1))
    return np.stack(cols, axis=1)


def nih_labels_to_shared(labels_14: np.ndarray) -> np.ndarray:
    """Convert (N, 14) binary NIH labels into (N, 9) binary SHARED_TARGETS labels."""
    return (nih_probs_to_shared(labels_14) >= 0.5).astype(np.int64)


class MemmapImageEvalDataset(Dataset):
    """Inference-only dataset reading (N, H, W) uint8 memmap rows via index DataFrame."""

    def __init__(self, npy_path: str | Path, index_df: pd.DataFrame, img_size: int = 224) -> None:
        self.npy_path = str(npy_path)
        self.npy_rows = index_df["npy_row"].astype(np.int64).to_numpy()
        self.image_ids = index_df["image_id"].astype(str).tolist()
        self.transform = build_nih_transform(split="val", img_size=img_size)
        self._mmap: np.ndarray | None = None

    def _get_mmap(self) -> np.ndarray:
        if self._mmap is None:
            self._mmap = np.load(self.npy_path, mmap_mode="r")
        return self._mmap

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state

    def __len__(self) -> int:
        return len(self.npy_rows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = self._get_mmap()
        return self.transform(arr[int(self.npy_rows[idx])])


def load_model_from_checkpoint(
    model_run: str,
    results_dir: str | Path | None = None,
    ckpt_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a trained Project 60 model from results/checkpoints/<run_name>/best.pt."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path is not None:
        resolved_ckpt = Path(ckpt_path)
    else:
        base_results = Path(results_dir) if results_dir is not None else Path(load_paths()["results_dir"])
        resolved_ckpt = base_results / "checkpoints" / model_run / "best.pt"

    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resolved_ckpt}")

    ckpt = torch.load(resolved_ckpt, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    timm_name = cfg.get("timm_name")
    if not timm_name and model_run in DEFAULT_RUN_CONFIGS:
        timm_name = load_yaml(DEFAULT_RUN_CONFIGS[model_run])["timm_name"]
    if not timm_name:
        timm_name = model_run

    model = create_model(timm_name=str(timm_name), num_classes=len(NIH_LABELS), pretrained=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_logits(
    model_run: str,
    npy_path: str | Path,
    index_csv: str | Path,
    split: str | None = None,
    batch_size: int = 128,
    results_dir: str | Path | None = None,
    ckpt_path: str | Path | None = None,
    num_workers: int = 2,
) -> np.ndarray:
    """Load best.pt from results/checkpoints/<run_name>/ and return logits (N, 14)."""
    index_df = pd.read_csv(index_csv)
    if split is not None:
        if "split" not in index_df.columns:
            raise ValueError(f"split='{split}' requested, but 'split' column missing in {index_csv}.")
        index_df = index_df[index_df["split"] == split].copy().reset_index(drop=True)
    if index_df.empty:
        raise ValueError(f"No rows selected from {index_csv} (split={split}).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    model, _ = load_model_from_checkpoint(
        model_run=model_run,
        results_dir=results_dir,
        ckpt_path=ckpt_path,
        device=device,
    )

    ds = MemmapImageEvalDataset(npy_path=npy_path, index_df=index_df)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=amp_enabled,
    )

    chunks: list[np.ndarray] = []
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with _autocast_ctx(amp_enabled):
            logits = model(xb)
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run checkpoint inference on NIH or VinBigData.")
    parser.add_argument("--run", type=str, required=True, help="Run name (e.g., densenet121).")
    parser.add_argument("--dataset", type=str, choices=["nih", "vin"], default="nih")
    parser.add_argument("--split", type=str, default=None, help="Optional split filter (train/val/test).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--out", type=str, default=None, help="Optional output .npy path.")
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    if args.dataset == "nih":
        npy_path, index_path = resolve_nih_data_paths(paths)
    else:
        npy_path, index_path = resolve_vin_data_paths(paths)

    logits = predict_logits(
        model_run=args.run,
        npy_path=npy_path,
        index_csv=index_path,
        split=args.split,
        batch_size=args.batch_size,
        results_dir=paths["results_dir"],
    )
    print(f"Predicted logits shape={logits.shape} for run='{args.run}', dataset='{args.dataset}', split={args.split}")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, logits)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
