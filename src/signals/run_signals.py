"""CLI to compute explanation-reliability signals on subset A in resumable chunks.

Reads results/subsets/A.csv and vin_224.npy, computes stability, agreement,
localisation, and discriminativeness across all 9 SHARED_TARGETS in chunks of
250 images (resuming existing complete chunks), and merges results into
results/signals/signals_A.csv.gz (or signals_A_swin.csv.gz).

How to run:
    python -m src.signals.run_signals --limit 100
    python -m src.signals.run_signals --sanity
    P60_PROFILE=kaggle python -m src.signals.run_signals
    P60_PROFILE=kaggle python -m src.signals.run_signals --model swin --limit 1000
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, resolve_vin_data_paths  # noqa: E402
from src.signals.signals import (  # noqa: E402
    compute_signals_for_batch,
    load_thoracic_segmenter,
    normalize_uint8_batch,
    predict_thoracic_masks,
)
from src.xai.cam import sanity_check_randomisation  # noqa: E402

MODEL_FLAG_TO_RUN = {
    "densenet": "densenet121",
    "swin": "swin_tiny",
}

MODEL_DEFAULT_BATCH_SIZE = {
    "densenet": 32,
    "swin": 16,
}


def run_signals_pipeline(
    model_key: str = "densenet",
    limit: int | None = None,
    sanity: bool = False,
    chunk_size: int = 250,
    batch_size: int | None = None,
    profile: str | None = None,
) -> Path | None:
    """Execute signal computation (or sanity check) on subset A."""
    effective_batch_size = (
        MODEL_DEFAULT_BATCH_SIZE[model_key] if batch_size is None else int(batch_size)
    )
    if effective_batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    subset_a_path = results_dir / "subsets" / "A.csv"
    if not subset_a_path.is_file():
        raise FileNotFoundError(
            f"Missing {subset_a_path}. Run `python -m src.analysis.make_subsets` first."
        )

    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    subset_df = pd.read_csv(subset_a_path)
    vin_df = pd.read_csv(vin_idx_path)

    merged = subset_df[["image_id"]].merge(
        vin_df[["image_id", "npy_row"]], on="image_id", how="left", validate="one_to_one"
    )
    if merged["npy_row"].isna().any():
        missing = merged.loc[merged["npy_row"].isna(), "image_id"].head(5).tolist()
        raise ValueError(f"Subset A image_ids missing from vin_index.csv: {missing}")

    if limit is not None and limit < len(merged):
        merged = merged.iloc[:limit].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = MODEL_FLAG_TO_RUN[model_key]
    model, _ = load_model_from_checkpoint(run_name, results_dir=results_dir, device=device)

    vin_arr = np.load(vin_npy_path, mmap_mode="r")

    if sanity:
        n_san = min(50, len(merged))
        rows = merged["npy_row"].iloc[:n_san].astype(int).to_numpy()
        imgs_u8 = np.array(vin_arr[rows], copy=True)
        x_norm_cpu = normalize_uint8_batch(imgs_u8, device=torch.device("cpu"))
        prob_parts: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, n_san, effective_batch_size):
                xb = x_norm_cpu[s : s + effective_batch_size].to(device)
                prob_parts.append(torch.sigmoid(model(xb)).cpu().numpy())
                del xb
        probs = np.concatenate(prob_parts, axis=0)
        top_classes = np.argmax(probs, axis=1).tolist()
        mean_rho = sanity_check_randomisation(
            model,
            x_norm_cpu,
            top_classes,
            method="gradcampp",
            batch_size=effective_batch_size,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"Randomisation sanity check ({run_name}, N={n_san}): "
            f"mean Spearman correlation = {mean_rho:.4f}"
        )
        return None

    seg_model = load_thoracic_segmenter(device=device)

    signals_dir = results_dir / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    chunk_prefix = "chunk_" if model_key == "densenet" else f"chunk_{model_key}_"
    n_targets = len(SHARED_TARGETS)

    chunk_paths: list[Path] = []
    n_total = len(merged)
    for chunk_idx, start in enumerate(range(0, n_total, chunk_size)):
        sub = merged.iloc[start : start + chunk_size].reset_index(drop=True)
        chunk_file = signals_dir / f"{chunk_prefix}{chunk_idx:03d}.csv.gz"
        expected_rows = len(sub) * n_targets

        if chunk_file.is_file():
            existing = pd.read_csv(chunk_file)
            if len(existing) == expected_rows and list(existing["image_id"].iloc[::n_targets]) == sub["image_id"].tolist():
                print(f"Skipping existing complete chunk {chunk_file.name} ({len(sub)} images)")
                chunk_paths.append(chunk_file)
                continue

        rows_np = sub["npy_row"].astype(int).to_numpy()
        imgs_u8 = np.array(vin_arr[rows_np], copy=True)
        masks = predict_thoracic_masks(
            imgs_u8, seg_model=seg_model, batch_size=effective_batch_size
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        chunk_df = compute_signals_for_batch(
            model=model,
            images_uint8=imgs_u8,
            image_ids=sub["image_id"].astype(str).tolist(),
            npy_rows=rows_np.tolist(),
            thoracic_masks=masks,
            batch_size=effective_batch_size,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tmp_file = chunk_file.with_suffix(".csv.gz.tmp")
        chunk_df.to_csv(tmp_file, index=False, compression="gzip")
        tmp_file.replace(chunk_file)
        chunk_paths.append(chunk_file)
        print(f"Saved {chunk_file.name} ({len(chunk_df)} rows)")

    all_chunks = [pd.read_csv(p) for p in chunk_paths]
    merged_df = pd.concat(all_chunks, ignore_index=True)
    out_name = "signals_A.csv.gz" if model_key == "densenet" else f"signals_A_{model_key}.csv.gz"
    out_path = signals_dir / out_name
    merged_df.to_csv(out_path, index=False, compression="gzip")
    print(f"Merged {len(merged_df)} rows into {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute explanation reliability signals on subset A.")
    parser.add_argument("--model", type=str, choices=["densenet", "swin"], default="densenet")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N images.")
    parser.add_argument(
        "--sanity",
        action="store_true",
        help="Run weight-randomisation sanity check on 50 images and print mean Spearman.",
    )
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="CAM/segmentation batch size (default: 32 for densenet, 16 for swin).",
    )
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_signals_pipeline(
        model_key=args.model,
        limit=args.limit,
        sanity=args.sanity,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()

