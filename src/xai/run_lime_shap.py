"""CLI to compute LIME and SHAP maps and Grad-CAM++ comparisons on subset B.

For each image in ``results/subsets/B.csv`` and only its PRIMARY target (the
SHARED_TARGET with highest ensemble probability), computes DenseNet-121 LIME
(``num_samples=1000``, quickshift, GPU batch inference size 100) and SHAP
(``GradientExplainer``, 20 random NIH training background images,
``nsamples=50``), compares both against Grad-CAM++ (Spearman correlation and
top-20% pixel IoU), saves results in resumable chunks to
``results/signals/lime_shap_B.csv.gz``, and saves maps for the first 20 images
to ``results/signals/lime_shap_B_maps20.npz``.

How to run:
    python -m src.xai.run_lime_shap
    python -m src.xai.run_lime_shap --limit 20
    P60_PROFILE=kaggle python -m src.xai.run_lime_shap
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.data.dataset import resolve_nih_data_paths  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, resolve_vin_data_paths  # noqa: E402
from src.signals.signals import normalize_uint8_batch, resolve_shared_target_cam_indices  # noqa: E402
from src.xai.lime_shap import (  # noqa: E402
    LIME_SHAP_COLUMNS,
    build_shap_background_from_nih,
    compute_lime_shap_for_batch,
)


def resolve_primary_targets_from_preds(
    image_ids: list[str],
    results_dir: Path,
) -> dict[str, str]:
    """Read PRIMARY target (highest ``ens_prob``) per image from external_predictions.csv.gz."""
    ext_preds_path = results_dir / "preds" / "external_predictions.csv.gz"
    if not ext_preds_path.is_file():
        raise FileNotFoundError(
            f"Missing {ext_preds_path}. Run `python -m src.eval.evaluate_all` first "
            "to compute ensemble probabilities."
        )
    preds_df = pd.read_csv(ext_preds_path, usecols=["image_id", "target", "ens_prob"])
    preds_df["image_id"] = preds_df["image_id"].astype(str)
    sub = preds_df[preds_df["image_id"].isin(set(image_ids))]
    if sub.empty:
        raise ValueError(f"None of the {len(image_ids)} subset B image_ids exist in {ext_preds_path}.")

    idx_max = sub.groupby("image_id", sort=False)["ens_prob"].idxmax()
    top_df = sub.loc[idx_max]
    mapping = {str(r.image_id): str(r.target) for r in top_df.itertuples(index=False)}
    missing = [img_id for img_id in image_ids if img_id not in mapping]
    if missing:
        raise ValueError(f"Subset B image_ids missing from {ext_preds_path}: {missing[:5]}")
    return mapping


def _valid_saved_maps_npz(npz_path: Path, expected_ids: list[str]) -> bool:
    """Return True if ``npz_path`` exists and contains matching first-N image_ids."""
    if not npz_path.is_file():
        return False
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "image_ids" not in data or "lime" not in data or "shap" not in data or "gradcampp" not in data:
                return False
            saved_ids = [str(x) for x in data["image_ids"].tolist()]
            return saved_ids == expected_ids
    except Exception:
        return False


def _save_npz_atomic(npz_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = npz_path.with_name(f"{npz_path.stem}.tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(npz_path)


def run_lime_shap_pipeline(
    limit: int | None = None,
    chunk_size: int = 20,
    batch_size: int = 32,
    num_samples: int = 1000,
    lime_batch_size: int = 100,
    shap_nsamples: int = 50,
    n_bg: int = 20,
    n_save_maps: int = 20,
    seed: int = 42,
    profile: str | None = None,
) -> Path:
    """Execute LIME + SHAP computation on subset B with chunked resume support."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    subset_b_path = results_dir / "subsets" / "B.csv"
    if not subset_b_path.is_file():
        raise FileNotFoundError(
            f"Missing {subset_b_path}. Run `python -m src.analysis.make_subsets` first."
        )

    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    nih_npy_path, nih_idx_path = resolve_nih_data_paths(paths)

    sub_b_df = pd.read_csv(subset_b_path)
    vin_df = pd.read_csv(vin_idx_path)
    merged = sub_b_df[["image_id"]].merge(
        vin_df[["image_id", "npy_row"]], on="image_id", how="left", validate="one_to_one"
    )
    if merged["npy_row"].isna().any():
        missing = merged.loc[merged["npy_row"].isna(), "image_id"].head(5).tolist()
        raise ValueError(f"Subset B image_ids missing from {vin_idx_path}: {missing}")

    if limit is not None and limit < len(merged):
        merged = merged.iloc[:limit].reset_index(drop=True)

    image_ids_all = merged["image_id"].astype(str).tolist()
    primary_map = resolve_primary_targets_from_preds(image_ids_all, results_dir=results_dir)
    merged["primary_target"] = [primary_map[img_id] for img_id in image_ids_all]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint("densenet121", results_dir=results_dir, device=device)

    vin_arr = np.load(vin_npy_path, mmap_mode="r")
    background_norm = build_shap_background_from_nih(
        nih_npy_path=nih_npy_path,
        nih_index_csv=nih_idx_path,
        n_bg=n_bg,
        seed=seed,
        device=device,
    )

    signals_dir = results_dir / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    maps_npz_path = signals_dir / "lime_shap_B_maps20.npz"

    n_total = len(merged)
    n_maps_target = min(int(n_save_maps), n_total)
    first_n_ids = image_ids_all[:n_maps_target]
    maps_already_saved = n_maps_target == 0 or _valid_saved_maps_npz(maps_npz_path, first_n_ids)

    saved_maps_buffers: dict[str, list[np.ndarray]] = {
        "images_u8": [],
        "gradcampp": [],
        "lime": [],
        "shap": [],
    }
    saved_meta_ids: list[str] = []
    saved_meta_targets: list[str] = []
    saved_meta_classes: list[int] = []

    explainer_cache: dict[int, shap.GradientExplainer] = {}
    chunk_paths: list[Path] = []

    for chunk_idx, start in enumerate(range(0, n_total, chunk_size)):
        sub = merged.iloc[start : start + chunk_size].reset_index(drop=True)
        end = start + len(sub)
        chunk_file = signals_dir / f"chunk_lime_shap_{chunk_idx:03d}.csv.gz"
        chunk_ids = sub["image_id"].astype(str).tolist()
        needs_maps_from_chunk = (not maps_already_saved) and (start < n_maps_target)

        if chunk_file.is_file() and not needs_maps_from_chunk:
            existing = pd.read_csv(chunk_file)
            if (
                list(existing.columns) == list(LIME_SHAP_COLUMNS)
                and len(existing) == len(sub)
                and existing["image_id"].astype(str).tolist() == chunk_ids
            ):
                print(f"Skipping existing complete chunk {chunk_file.name} ({len(sub)} images)")
                chunk_paths.append(chunk_file)
                continue

        rows_np = sub["npy_row"].astype(int).to_numpy()
        imgs_u8 = np.array(vin_arr[rows_np], copy=True)

        # Resolve DenseNet NIH logit index per image (handles Nodule vs Mass tie-break).
        probs_chunks: list[np.ndarray] = []
        x_norm = normalize_uint8_batch(imgs_u8, device=device)
        with torch.no_grad():
            for s in range(0, len(imgs_u8), batch_size):
                probs_chunks.append(torch.sigmoid(model(x_norm[s : s + batch_size])).cpu().numpy())
        probs_14 = np.concatenate(probs_chunks, axis=0)
        cam_idx_map = resolve_shared_target_cam_indices(probs_14)

        chunk_targets = sub["primary_target"].astype(str).tolist()
        for t in chunk_targets:
            if t not in SHARED_TARGETS:
                raise ValueError(f"Unknown primary target '{t}' (expected one of {list(SHARED_TARGETS)}).")
        chunk_cls = [cam_idx_map[t][i] for i, t in enumerate(chunk_targets)]

        chunk_df, chunk_maps = compute_lime_shap_for_batch(
            model=model,
            images_uint8=imgs_u8,
            image_ids=chunk_ids,
            npy_rows=rows_np.tolist(),
            primary_targets=chunk_targets,
            class_indices=chunk_cls,
            background_norm=background_norm,
            num_samples=num_samples,
            lime_batch_size=lime_batch_size,
            shap_nsamples=shap_nsamples,
            seed=seed,
            explainer_cache=explainer_cache,
        )

        tmp_csv = chunk_file.with_suffix(".csv.gz.tmp")
        chunk_df.to_csv(tmp_csv, index=False, compression="gzip")
        tmp_csv.replace(chunk_file)
        chunk_paths.append(chunk_file)
        print(f"Saved {chunk_file.name} ({len(chunk_df)} rows)")

        if needs_maps_from_chunk:
            keep = min(len(sub), n_maps_target - len(saved_meta_ids))
            if keep > 0:
                saved_meta_ids.extend(chunk_ids[:keep])
                saved_meta_targets.extend(chunk_targets[:keep])
                saved_meta_classes.extend(chunk_cls[:keep])
                saved_maps_buffers["images_u8"].append(imgs_u8[:keep])
                saved_maps_buffers["gradcampp"].append(chunk_maps["gradcampp"][:keep])
                saved_maps_buffers["lime"].append(chunk_maps["lime"][:keep])
                saved_maps_buffers["shap"].append(chunk_maps["shap"][:keep])
            if len(saved_meta_ids) == n_maps_target and end >= n_maps_target:
                _save_npz_atomic(
                    maps_npz_path,
                    {
                        "image_ids": np.asarray(saved_meta_ids),
                        "targets": np.asarray(saved_meta_targets),
                        "class_indices": np.asarray(saved_meta_classes, dtype=np.int64),
                        "images_u8": np.concatenate(saved_maps_buffers["images_u8"], axis=0),
                        "gradcampp": np.concatenate(saved_maps_buffers["gradcampp"], axis=0),
                        "lime": np.concatenate(saved_maps_buffers["lime"], axis=0),
                        "shap": np.concatenate(saved_maps_buffers["shap"], axis=0),
                    },
                )
                maps_already_saved = True
                print(f"Saved first {n_maps_target} explanation maps to {maps_npz_path}")

    merged_df = pd.concat([pd.read_csv(p) for p in chunk_paths], ignore_index=True)
    out_path = signals_dir / "lime_shap_B.csv.gz"
    tmp_out = out_path.with_suffix(".csv.gz.tmp")
    merged_df.to_csv(tmp_out, index=False, compression="gzip")
    tmp_out.replace(out_path)
    print(f"Merged {len(merged_df)} rows into {out_path}")

    for col in (
        "spearman_lime_gc",
        "spearman_shap_gc",
        "spearman_lime_shap",
        "iou_lime_gc",
        "iou_shap_gc",
        "iou_lime_shap",
        "seconds_lime",
        "seconds_shap",
    ):
        print(f"  {col}: mean={merged_df[col].mean():.4f}, median={merged_df[col].median():.4f}")

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute LIME and SHAP maps for DenseNet-121 on subset B."
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only first N images of subset B.")
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=1000, help="LIME num_samples per image.")
    parser.add_argument("--lime-batch-size", type=int, default=100, help="LIME inference batch size.")
    parser.add_argument("--nsamples", type=int, default=50, help="SHAP GradientExplainer nsamples.")
    parser.add_argument("--n-bg", type=int, default=20, help="Number of NIH training background images.")
    parser.add_argument("--n-save-maps", type=int, default=20, help="Save .npz maps for first N images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_lime_shap_pipeline(
        limit=args.limit,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        lime_batch_size=args.lime_batch_size,
        shap_nsamples=args.nsamples,
        n_bg=args.n_bg,
        n_save_maps=args.n_save_maps,
        seed=args.seed,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
