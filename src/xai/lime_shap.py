"""LIME, SHAP (GradientExplainer), and map-comparison metrics for Project 60.

Computes for a target class index on DenseNet-121:
- LIME map (``lime.lime_image.LimeImageExplainer``, ``num_samples=1000``,
  default quickshift segmentation, batched GPU inference ``batch_size=100``,
  positive weights only, min-max scaled to [0, 1]).
- SHAP map (``shap.GradientExplainer`` with 20-image background and
  ``nsamples=50``, absolute SHAP values summed across color channels,
  min-max scaled to [0, 1]).
- Pairwise Spearman correlations and top-20% pixel IoU between LIME, SHAP,
  and Grad-CAM++.

How to run:
    python -m src.xai.lime_shap --num-samples 50 --nsamples 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

from lime.lime_image import LimeImageExplainer
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import NIH_LABELS  # noqa: E402
from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.signals.signals import normalize_uint8_batch, spearman_torch  # noqa: E402
from src.train.trainer import _autocast_ctx  # noqa: E402
from src.xai.cam import CamExplainer  # noqa: E402

LIME_SHAP_COLUMNS: tuple[str, ...] = (
    "image_id",
    "target",
    "spearman_lime_gc",
    "spearman_shap_gc",
    "spearman_lime_shap",
    "iou_lime_gc",
    "iou_shap_gc",
    "iou_lime_shap",
    "seconds_lime",
    "seconds_shap",
)


def minmax_scale_2d(heat_map: np.ndarray) -> np.ndarray:
    """Min-max scale a 2D map to [0, 1] float32 (all zeros if constant)."""
    m = np.asarray(heat_map, dtype=np.float32)
    m_min = float(np.min(m))
    m_max = float(np.max(m))
    denom = m_max - m_min
    if denom <= 1e-12:
        return np.zeros_like(m, dtype=np.float32)
    return ((m - m_min) / denom).astype(np.float32, copy=False)


def top_fraction_mask(heat_map: np.ndarray, top_fraction: float = 0.20) -> np.ndarray:
    """Return boolean mask selecting up to the top ``top_fraction`` pixels.

    Pixels at the map's minimum value are excluded when the map is sparse so
    that zero-weight background regions (e.g. from positive-only LIME maps) do
    not get arbitrarily selected up to 20%. Constant maps return an all-False mask.
    """
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}.")
    m = np.asarray(heat_map, dtype=np.float32)
    flat = m.reshape(-1)
    m_min = float(np.min(flat))
    m_max = float(np.max(flat))
    if m_max - m_min <= 1e-12:
        return np.zeros(m.shape, dtype=bool)

    n_pixels = flat.size
    k = max(1, int(round(top_fraction * n_pixels)))
    k = min(k, n_pixels)

    active = flat > (m_min + 1e-12)
    n_active = int(np.count_nonzero(active))
    mask_flat = np.zeros(n_pixels, dtype=bool)
    if n_active <= k:
        mask_flat[active] = True
    else:
        # Argsort descending with stable tie-breaking, restricted to > min pixels.
        order = np.argsort(-flat, kind="stable")[:k]
        mask_flat[order] = True
    return mask_flat.reshape(m.shape)


def top_fraction_iou(
    map_a: np.ndarray,
    map_b: np.ndarray,
    top_fraction: float = 0.20,
) -> float:
    """Compute IoU between the top-k pixel sets of two 2D attribution maps."""
    mask_a = top_fraction_mask(map_a, top_fraction=top_fraction)
    mask_b = top_fraction_mask(map_b, top_fraction=top_fraction)
    union = int(np.count_nonzero(np.logical_or(mask_a, mask_b)))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(np.logical_and(mask_a, mask_b)))
    return float(inter / union)


def spearman_map_pair(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 2D maps via ``spearman_torch``."""
    a = torch.as_tensor(np.asarray(map_a, dtype=np.float32).reshape(1, -1))
    b = torch.as_tensor(np.asarray(map_b, dtype=np.float32).reshape(1, -1))
    return float(spearman_torch(a, b)[0].item())


def lime_explanation_to_map(explanation: Any, class_idx: int) -> np.ndarray:
    """Convert a LIME ImageExplanation for ``class_idx`` into a positive-only [0, 1] map."""
    segments = np.asarray(explanation.segments)
    raw = np.zeros(segments.shape, dtype=np.float32)
    weights = explanation.local_exp.get(int(class_idx), [])
    for seg_id, weight in weights:
        if float(weight) > 0.0:
            raw[segments == int(seg_id)] = float(weight)
    return minmax_scale_2d(raw)


@torch.no_grad()
def predict_densenet_probs_from_rgb(
    images_rgb: np.ndarray,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 100,
) -> np.ndarray:
    """Run ImageNet-normalised DenseNet sigmoid inference on RGB batches from LIME."""
    arr = np.asarray(images_rgb, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB batch shape (N, H, W, 3), got {arr.shape}.")
    if arr.max() > 1.5:
        arr = arr / 255.0

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    amp_enabled = device.type == "cuda"

    probs_chunks: list[np.ndarray] = []
    for start in range(0, len(arr), batch_size):
        chunk = torch.from_numpy(arr[start : start + batch_size]).permute(0, 3, 1, 2).to(device)
        chunk = (chunk - mean) / std
        with _autocast_ctx(amp_enabled):
            logits = model(chunk)
        probs_chunks.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs_chunks, axis=0)


def explain_lime_image(
    explainer: LimeImageExplainer,
    img_u8: np.ndarray,
    model: nn.Module,
    class_idx: int,
    device: torch.device,
    num_samples: int = 1000,
    batch_size: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Generate a positive-only [0, 1] LIME attribution map and elapsed seconds."""
    if img_u8.ndim == 2:
        img_rgb = np.repeat(img_u8[:, :, None], 3, axis=2)
    elif img_u8.ndim == 3 and img_u8.shape[-1] == 3:
        img_rgb = img_u8
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3) image, got {img_u8.shape}.")

    def _classifier_fn(batch_rgb: np.ndarray) -> np.ndarray:
        return predict_densenet_probs_from_rgb(
            batch_rgb, model=model, device=device, batch_size=batch_size
        )

    t0 = time.perf_counter()
    explanation = explainer.explain_instance(
        img_rgb,
        classifier_fn=_classifier_fn,
        labels=(int(class_idx),),
        top_labels=None,
        num_samples=int(num_samples),
        batch_size=int(batch_size),
        segmentation_fn=None,
        random_seed=int(seed),
    )
    heat_map = lime_explanation_to_map(explanation, class_idx=int(class_idx))
    elapsed = time.perf_counter() - t0
    return heat_map, float(elapsed)


class _TargetLogitWrapper(nn.Module):
    """Wrap a multi-label classifier to expose a single selected logit index for SHAP."""

    def __init__(self, base_model: nn.Module, target_idx: int) -> None:
        super().__init__()
        self.base_model = base_model
        self.target_idx = int(target_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base_model(x)
        return logits[:, self.target_idx : self.target_idx + 1]


def build_shap_background_from_nih(
    nih_npy_path: str | Path,
    nih_index_csv: str | Path,
    n_bg: int = 20,
    seed: int = 42,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample ``n_bg`` random NIH training images and normalise them for GradientExplainer."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nih_df = pd.read_csv(nih_index_csv)
    train_df = nih_df[nih_df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError(f"No rows with split='train' found in {nih_index_csv}.")

    n_pick = min(int(n_bg), len(train_df))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(train_df), size=n_pick, replace=False))
    rows = train_df.iloc[chosen]["npy_row"].astype(int).to_numpy()

    nih_arr = np.load(nih_npy_path, mmap_mode="r")
    bg_u8 = np.array(nih_arr[rows], copy=True)
    return normalize_uint8_batch(bg_u8, device=device)


def explain_shap_image(
    model: nn.Module,
    img_u8: np.ndarray,
    background_norm: torch.Tensor,
    class_idx: int,
    nsamples: int = 50,
    seed: int = 42,
    explainer_cache: dict[int, shap.GradientExplainer] | None = None,
) -> tuple[np.ndarray, float]:
    """Compute a [0, 1] GradientExplainer map (abs SHAP summed over channels) and seconds."""
    device = background_norm.device
    cls_key = int(class_idx)

    if explainer_cache is not None and cls_key in explainer_cache:
        ge = explainer_cache[cls_key]
    else:
        wrapped = _TargetLogitWrapper(model, target_idx=cls_key).to(device)
        wrapped.eval()
        ge = shap.GradientExplainer(wrapped, background_norm)
        if explainer_cache is not None:
            explainer_cache[cls_key] = ge

    x_one = normalize_uint8_batch(img_u8[None, :, :], device=device)
    t0 = time.perf_counter()
    sv = ge.shap_values(x_one, nsamples=int(nsamples), rseed=int(seed))
    elapsed = time.perf_counter() - t0

    if isinstance(sv, tuple):
        sv = sv[0]
    if isinstance(sv, list):
        sv = sv[0]
    sv_np = np.asarray(sv, dtype=np.float32)

    # Expected shapes: (1, C, H, W, 1) or (1, C, H, W).
    if sv_np.ndim == 5:
        sv_np = sv_np[0, :, :, :, 0]
    elif sv_np.ndim == 4:
        sv_np = sv_np[0]
    else:
        raise ValueError(f"Unexpected SHAP output shape {sv_np.shape}.")

    abs_sum = np.abs(sv_np).sum(axis=0)
    heat_map = minmax_scale_2d(abs_sum)
    return heat_map, float(elapsed)


def compute_lime_shap_for_batch(
    model: nn.Module,
    images_uint8: np.ndarray,
    image_ids: list[str],
    npy_rows: list[int],
    primary_targets: list[str],
    class_indices: list[int],
    background_norm: torch.Tensor,
    num_samples: int = 1000,
    lime_batch_size: int = 100,
    shap_nsamples: int = 50,
    seed: int = 42,
    explainer_cache: dict[int, shap.GradientExplainer] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute LIME, SHAP, Grad-CAM++, Spearman, and top-20% IoU for a batch."""
    device = next(model.parameters()).device
    model.eval()
    n_imgs = len(images_uint8)
    if not (
        len(image_ids) == len(npy_rows) == len(primary_targets) == len(class_indices) == n_imgs
    ):
        raise ValueError("All batch sequences must match images_uint8 length.")

    x_norm = normalize_uint8_batch(images_uint8, device=device)
    cam_explainer = CamExplainer(model, method="gradcampp")
    gc_maps = cam_explainer(x_norm, class_indices)

    lime_explainer = LimeImageExplainer(random_state=seed)
    cache = explainer_cache if explainer_cache is not None else {}

    h, w = images_uint8.shape[1], images_uint8.shape[2]
    lime_maps = np.zeros((n_imgs, h, w), dtype=np.float32)
    shap_maps = np.zeros((n_imgs, h, w), dtype=np.float32)
    rows: list[dict[str, Any]] = []

    for i in range(n_imgs):
        cls_idx = int(class_indices[i])
        img_seed = int(seed) + int(npy_rows[i])
        gc_map = gc_maps[i]

        lime_map, sec_lime = explain_lime_image(
            explainer=lime_explainer,
            img_u8=images_uint8[i],
            model=model,
            class_idx=cls_idx,
            device=device,
            num_samples=num_samples,
            batch_size=lime_batch_size,
            seed=img_seed,
        )
        shap_map, sec_shap = explain_shap_image(
            model=model,
            img_u8=images_uint8[i],
            background_norm=background_norm,
            class_idx=cls_idx,
            nsamples=shap_nsamples,
            seed=img_seed,
            explainer_cache=cache,
        )

        lime_maps[i] = lime_map
        shap_maps[i] = shap_map

        rows.append(
            {
                "image_id": str(image_ids[i]),
                "target": str(primary_targets[i]),
                "spearman_lime_gc": spearman_map_pair(lime_map, gc_map),
                "spearman_shap_gc": spearman_map_pair(shap_map, gc_map),
                "spearman_lime_shap": spearman_map_pair(lime_map, shap_map),
                "iou_lime_gc": top_fraction_iou(lime_map, gc_map, top_fraction=0.20),
                "iou_shap_gc": top_fraction_iou(shap_map, gc_map, top_fraction=0.20),
                "iou_lime_shap": top_fraction_iou(lime_map, shap_map, top_fraction=0.20),
                "seconds_lime": sec_lime,
                "seconds_shap": sec_shap,
            }
        )

    df = pd.DataFrame(rows, columns=list(LIME_SHAP_COLUMNS))
    maps = {
        "gradcampp": gc_maps.astype(np.float32, copy=False),
        "lime": lime_maps,
        "shap": shap_maps,
    }
    return df, maps


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a quick CPU/GPU smoke test of LIME and SHAP explanations."
    )
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--lime-batch-size", type=int, default=20)
    parser.add_argument("--nsamples", type=int, default=5)
    args = parser.parse_args()

    from src.models.factory import create_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model("densenet121", num_classes=len(NIH_LABELS), pretrained=False).to(device)
    model.eval()

    rng = np.random.default_rng(42)
    imgs_u8 = rng.integers(0, 256, size=(1, 224, 224), dtype=np.uint8)
    bg_u8 = rng.integers(0, 256, size=(4, 224, 224), dtype=np.uint8)
    bg_norm = normalize_uint8_batch(bg_u8, device=device)

    df, maps = compute_lime_shap_for_batch(
        model=model,
        images_uint8=imgs_u8,
        image_ids=["smoke_0"],
        npy_rows=[0],
        primary_targets=["Cardiomegaly"],
        class_indices=[NIH_LABELS.index("Cardiomegaly")],
        background_norm=bg_norm,
        num_samples=args.num_samples,
        lime_batch_size=args.lime_batch_size,
        shap_nsamples=args.nsamples,
    )
    print(df.to_string(index=False))
    print({k: v.shape for k, v in maps.items()})


if __name__ == "__main__":
    main()
