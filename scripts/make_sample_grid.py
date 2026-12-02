"""Generate a 2x4 sample image grid from nih_224.npy and vin_224.npy and print pixel stats.

Reads 4 random NIH images and 4 random VinBigData images from their 224x224
uint8 memmap ``.npy`` arrays (using seed 42), titles each with its ``image_id``
and positive labels, saves ``results/figures/sample_grid.png``, and prints the
pixel mean and standard deviation for both arrays in memory-safe chunks.

How to run:
    python scripts/make_sample_grid.py
    P60_PROFILE=kaggle python scripts/make_sample_grid.py
    python scripts/make_sample_grid.py --work-dir work --output results/figures/sample_grid.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import NIH_LABELS, SHARED_TARGETS  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_CHUNK_ROWS = 1000


def compute_npy_stats(npy_path: str | Path, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> tuple[float, float]:
    """Compute exact global pixel mean and std over a .npy memmap in low memory."""
    arr = np.load(npy_path, mmap_mode="r")
    n_rows = arr.shape[0]
    if n_rows == 0:
        raise ValueError(f"Array is empty: {npy_path}")

    total_pixels = int(arr.size)
    total_sum = 0.0
    for start in range(0, n_rows, chunk_rows):
        block = arr[start : start + chunk_rows]
        total_sum += float(block.sum(dtype=np.float64))
    mean = total_sum / total_pixels

    sq_diff_sum = 0.0
    mean_f32 = np.float32(mean)
    for start in range(0, n_rows, chunk_rows):
        block = arr[start : start + chunk_rows].astype(np.float32) - mean_f32
        sq_diff_sum += float(np.square(block).sum(dtype=np.float64))
    std = float(np.sqrt(sq_diff_sum / total_pixels))

    del arr
    return mean, std


def _positive_labels_for_row(row: pd.Series, label_cols: list[str], empty_label: str) -> str:
    pos = [col for col in label_cols if int(row[col]) == 1]
    return ", ".join(pos) if pos else empty_label


def _resolve_npy_and_index(
    work_dir: Path,
    configured_224: Path,
    npy_name: str,
    index_name: str,
) -> tuple[Path, Path]:
    """Locate .npy and index .csv in work_dir first, falling back to configured_224."""
    work_npy = work_dir / npy_name
    work_idx = work_dir / index_name
    if work_npy.is_file() and work_idx.is_file():
        return work_npy, work_idx

    cfg_npy = configured_224 if configured_224.suffix == ".npy" else configured_224 / npy_name
    cfg_idx = configured_224.parent / index_name if configured_224.suffix == ".npy" else configured_224 / index_name
    npy_path = work_npy if work_npy.is_file() else cfg_npy
    idx_path = work_idx if work_idx.is_file() else cfg_idx
    return npy_path, idx_path


def make_sample_grid(
    nih_npy_path: str | Path,
    nih_index_path: str | Path,
    vin_npy_path: str | Path,
    vin_index_path: str | Path,
    output_path: str | Path,
    seed: int = DEFAULT_SEED,
    n_per_dataset: int = 4,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> tuple[Path, dict[str, tuple[float, float]]]:
    """Save 2x4 grid of random NIH/VinBigData samples and return output path + stats."""
    nih_df = pd.read_csv(nih_index_path)
    vin_df = pd.read_csv(vin_index_path)
    nih_arr = np.load(nih_npy_path, mmap_mode="r")
    vin_arr = np.load(vin_npy_path, mmap_mode="r")

    rng = np.random.default_rng(seed)
    k_nih = min(n_per_dataset, len(nih_df))
    k_vin = min(n_per_dataset, len(vin_df))
    nih_indices = rng.choice(len(nih_df), size=k_nih, replace=False)
    vin_indices = rng.choice(len(vin_df), size=k_vin, replace=False)

    nih_label_cols = [c for c in NIH_LABELS if c in nih_df.columns]
    vin_label_cols = [c for c in SHARED_TARGETS.keys() if c in vin_df.columns]

    fig, axes = plt.subplots(2, n_per_dataset, figsize=(4 * n_per_dataset, 8))
    if n_per_dataset == 1:
        axes = axes[:, np.newaxis]

    for col_idx in range(n_per_dataset):
        ax_nih = axes[0, col_idx]
        if col_idx < k_nih:
            row = nih_df.iloc[int(nih_indices[col_idx])]
            img = nih_arr[int(row["npy_row"])]
            lbl_str = _positive_labels_for_row(row, nih_label_cols, "No Finding")
            title = textwrap.fill(f"NIH: {row['image_id']}\n[{lbl_str}]", width=28)
            ax_nih.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax_nih.set_title(title, fontsize=9)
        ax_nih.axis("off")

        ax_vin = axes[1, col_idx]
        if col_idx < k_vin:
            row = vin_df.iloc[int(vin_indices[col_idx])]
            img = vin_arr[int(row["npy_row"])]
            lbl_str = _positive_labels_for_row(row, vin_label_cols, "No finding")
            title = textwrap.fill(f"Vin: {row['image_id']}\n[{lbl_str}]", width=28)
            ax_vin.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax_vin.set_title(title, fontsize=9)
        ax_vin.axis("off")

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)

    del nih_arr
    del vin_arr

    nih_mean, nih_std = compute_npy_stats(nih_npy_path, chunk_rows=chunk_rows)
    vin_mean, vin_std = compute_npy_stats(vin_npy_path, chunk_rows=chunk_rows)

    stats = {
        "nih_224": (nih_mean, nih_std),
        "vin_224": (vin_mean, vin_std),
    }

    print(f"Saved sample grid to {out_file}")
    print(
        f"NIH nih_224.npy pixel stats: mean={nih_mean:.4f}, std={nih_std:.4f} "
        f"(scaled [0,1]: mean={nih_mean / 255.0:.4f}, std={nih_std / 255.0:.4f})"
    )
    print(
        f"VinBigData vin_224.npy pixel stats: mean={vin_mean:.4f}, std={vin_std:.4f} "
        f"(scaled [0,1]: mean={vin_mean / 255.0:.4f}, std={vin_std / 255.0:.4f})"
    )
    return out_file, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Save sample_grid.png (4 NIH + 4 VinBigData images) and print array stats."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional paths.yaml profile override (defaults to P60_PROFILE or 'local').",
    )
    parser.add_argument("--work-dir", type=str, default=None, help="Override paths.work_dir.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output PNG path (default: <paths.results_dir>/figures/sample_grid.png).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=DEFAULT_CHUNK_ROWS,
        help="Rows per chunk when computing pixel mean/std (default: 1000).",
    )
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    work_dir = Path(args.work_dir or paths["work_dir"])
    nih_npy, nih_idx = _resolve_npy_and_index(
        work_dir, Path(paths["nih_224"]), "nih_224.npy", "nih_index.csv"
    )
    vin_npy, vin_idx = _resolve_npy_and_index(
        work_dir, Path(paths["vin_224"]), "vin_224.npy", "vin_index.csv"
    )
    out_path = Path(args.output) if args.output else Path(paths["results_dir"]) / "figures" / "sample_grid.png"

    make_sample_grid(
        nih_npy_path=nih_npy,
        nih_index_path=nih_idx,
        vin_npy_path=vin_npy,
        vin_index_path=vin_idx,
        output_path=out_path,
        seed=args.seed,
        chunk_rows=args.chunk_rows,
    )


if __name__ == "__main__":
    main()
