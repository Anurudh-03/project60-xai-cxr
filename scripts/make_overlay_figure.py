"""Save results/figures/overlays.png with 6 Grad-CAM++ overlays for top predicted targets.

How to run:
    python scripts/make_overlay_figure.py
    P60_PROFILE=kaggle python scripts/make_overlay_figure.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.calibrate import sigmoid_np  # noqa: E402
from src.eval.predict import (  # noqa: E402
    load_model_from_checkpoint,
    nih_probs_to_shared,
    resolve_vin_data_paths,
)
from src.signals.signals import normalize_uint8_batch, resolve_shared_target_cam_indices  # noqa: E402
from src.xai.cam import CamExplainer  # noqa: E402


def render_overlay_grid(
    images_uint8: np.ndarray,
    cam_maps: np.ndarray,
    titles: list[str],
    out_path: Path,
) -> Path:
    """Plot up to 6 grayscale images with jet CAM overlays and save to out_path."""
    n = len(images_uint8)
    cols = 3
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < n:
            ax.imshow(images_uint8[idx], cmap="gray", vmin=0, vmax=255)
            ax.imshow(cam_maps[idx], cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
            ax.set_title(titles[idx], fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create results/figures/overlays.png for 6 images.")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--n-images", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    vin_df = pd.read_csv(vin_idx_path)

    subset_a_path = results_dir / "subsets" / "A.csv"
    if subset_a_path.is_file():
        sub_ids = pd.read_csv(subset_a_path)["image_id"].astype(str).tolist()
        pool_df = vin_df[vin_df["image_id"].isin(sub_ids)].reset_index(drop=True)
    else:
        pool_df = vin_df

    ext_preds_path = results_dir / "preds" / "external_predictions.csv.gz"
    ens_top_map: dict[str, tuple[str, float]] = {}
    if ext_preds_path.is_file():
        preds_df = pd.read_csv(ext_preds_path)
        idx_max = preds_df.groupby("image_id")["ens_prob"].idxmax()
        top_df = preds_df.loc[idx_max]
        for row in top_df.itertuples(index=False):
            ens_top_map[str(row.image_id)] = (str(row.target), float(row.ens_prob))

    rng = np.random.default_rng(args.seed)
    n_pick = min(args.n_images, len(pool_df))
    pos_cols = [c for c in SHARED_TARGETS if c in pool_df.columns]
    if pos_cols:
        has_pos = pool_df[pos_cols].sum(axis=1) > 0
        pos_pool = pool_df[has_pos]
        if len(pos_pool) >= n_pick:
            pool_df = pos_pool.reset_index(drop=True)

    chosen = np.sort(rng.choice(len(pool_df), size=n_pick, replace=False))
    picked_df = pool_df.iloc[chosen].reset_index(drop=True)

    vin_arr = np.load(vin_npy_path, mmap_mode="r")
    imgs_u8 = np.array(vin_arr[picked_df["npy_row"].astype(int).to_numpy()], copy=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint("densenet121", results_dir=results_dir, device=device)
    x_norm = normalize_uint8_batch(imgs_u8, device=device)
    with torch.no_grad():
        logits = model(x_norm).cpu().numpy()

    calib_path = results_dir / "calibration.json"
    temp = 1.0
    if calib_path.is_file():
        temp = float(json.loads(calib_path.read_text(encoding="utf-8"))["temperatures"].get("densenet121", 1.0))

    probs_14 = sigmoid_np(logits / temp)
    probs_9 = nih_probs_to_shared(probs_14)
    target_names = list(SHARED_TARGETS.keys())
    cam_idx_map = resolve_shared_target_cam_indices(probs_14)

    class_indices: list[int] = []
    titles: list[str] = []
    for i, img_id in enumerate(picked_df["image_id"].astype(str).tolist()):
        if img_id in ens_top_map:
            top_target, prob = ens_top_map[img_id]
        else:
            best_t_idx = int(np.argmax(probs_9[i]))
            top_target = target_names[best_t_idx]
            prob = float(probs_9[i, best_t_idx])
        class_indices.append(cam_idx_map[top_target][i])
        titles.append(f"{img_id[:10]}...\n{top_target} (p={prob:.2f})")

    explainer = CamExplainer(model, method="gradcampp")
    cam_maps = explainer(x_norm, class_indices)

    out_path = Path(args.output) if args.output else results_dir / "figures" / "overlays.png"
    render_overlay_grid(imgs_u8, cam_maps, titles, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
