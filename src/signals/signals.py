"""Explanation-reliability signal computation for Project 60.

Computes for each (image, target) across the 9 SHARED_TARGETS:
1. stability: mean Spearman over 3 input perturbations (N(0,0.02), N(0,0.05), *1.05).
2. agreement: mean pairwise Spearman among GradCAM++, HiResCAM, and LayerCAM.
3. localisation: sum(m_gc * R) / sum(m_gc) using thoracic mask R (Left Lung OR
   Right Lung OR Heart) from torchxrayvision.baseline_models.chestx_det.PSPNet.
4. discriminativeness: 1 - max_{g != T} Spearman(m_gc(T), m_gc(g)).

Thoracic segmentation details (verified from torchxrayvision 1.5.7 source):
- Model: ``xrv.baseline_models.chestx_det.PSPNet()``
- Expected input: ``(B, 1, H, W)`` scaled to ``[-1024, 1024]``; internally
  ``PSPNet.forward`` repeats to 3 channels, resizes to 512x512, maps
  ``(x + 1024) / 2048``, applies ImageNet normalization, and outputs logits of
  shape ``(B, 14, 512, 512)``.
- Channels used: ``'Left Lung'`` (4), ``'Right Lung'`` (5), ``'Heart'`` (8),
  thresholded at sigmoid > 0.5 and resized to 224x224.

How to run:
    python -m src.signals.signals
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchxrayvision as xrv

from src.constants import NIH_LABELS, SHARED_TARGETS
from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.xai.cam import CamExplainer

THORACIC_TARGETS = ("Left Lung", "Right Lung", "Heart")


def _rankdata_average_torch(x: torch.Tensor) -> torch.Tensor:
    """Compute exact average-tie ranks along the last dimension on CPU or GPU."""
    n = x.shape[-1]
    order_asc = torch.argsort(x, dim=-1, stable=True)
    ranks_asc = torch.empty_like(x, dtype=torch.float32)
    grid = torch.arange(n, device=x.device, dtype=torch.float32).expand_as(x)
    ranks_asc.scatter_(-1, order_asc, grid)

    x_rev = torch.flip(x, dims=[-1])
    order_rev = torch.argsort(x_rev, dim=-1, stable=True)
    ranks_rev_flipped = torch.empty_like(x, dtype=torch.float32)
    ranks_rev_flipped.scatter_(-1, order_rev, grid)
    ranks_desc_tie = torch.flip(ranks_rev_flipped, dims=[-1])

    return 0.5 * (ranks_asc + ranks_desc_tie)


def spearman_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Vectorized Spearman correlation along the last dim for shape (..., P)."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}.")
    a_f = a.float()
    b_f = b.float()
    ra = _rankdata_average_torch(a_f)
    rb = _rankdata_average_torch(b_f)

    ra_c = ra - ra.mean(dim=-1, keepdim=True)
    rb_c = rb - rb.mean(dim=-1, keepdim=True)

    num = (ra_c * rb_c).sum(dim=-1)
    denom = torch.sqrt((ra_c * ra_c).sum(dim=-1) * (rb_c * rb_c).sum(dim=-1))
    out = torch.where(
        denom > 1e-12,
        num / denom.clamp(min=1e-12),
        torch.full_like(denom, float("nan")),
    )
    return torch.clamp(out, -1.0, 1.0)


def localisation_score(cam_map: np.ndarray | torch.Tensor, mask: np.ndarray | torch.Tensor) -> float:
    """Compute sum(cam * R) / sum(cam) for a 2D map and binary thoracic mask R."""
    m = torch.as_tensor(cam_map, dtype=torch.float32)
    r = torch.as_tensor(mask, dtype=torch.float32)
    total = float(m.sum().item())
    if total <= 1e-12:
        return 0.0
    inside = float((m * r).sum().item())
    return float(max(0.0, min(1.0, inside / total)))


def discriminativeness_score(
    target_map: np.ndarray | torch.Tensor,
    other_maps: list[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
) -> float:
    """Compute 1 - max_{g != T} Spearman(m_gc(T), m_gc(g))."""
    t_flat = torch.as_tensor(target_map, dtype=torch.float32).reshape(1, -1)
    if isinstance(other_maps, (list, tuple)):
        others = torch.stack(
            [torch.as_tensor(o, dtype=torch.float32).reshape(-1) for o in other_maps], dim=0
        )
    else:
        others = torch.as_tensor(other_maps, dtype=torch.float32).reshape(len(other_maps), -1)

    t_rep = t_flat.expand_as(others)
    rhos = spearman_torch(t_rep, others)
    valid = rhos[~torch.isnan(rhos)]
    if valid.numel() == 0:
        return float("nan")
    return float(1.0 - valid.max().item())


def load_thoracic_segmenter(device: torch.device | None = None):
    """Load pretrained torchxrayvision ChestX-Det PSPNet segmentation model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        seg_model = xrv.baseline_models.chestx_det.PSPNet()
    except Exception as exc:
        raise RuntimeError(
            "STOP: Failed to load torchxrayvision ChestX-Det PSPNet segmentation model. "
            f"Original error: {exc}"
        ) from exc
    seg_model = seg_model.to(device)
    seg_model.eval()
    return seg_model


@torch.no_grad()
def predict_thoracic_masks(
    images_uint8: np.ndarray,
    seg_model: Any,
    batch_size: int = 32,
    out_size: int = 224,
) -> np.ndarray:
    """Return binary (N, 224, 224) thoracic masks (Left Lung OR Right Lung OR Heart)."""
    device = next(seg_model.parameters()).device
    target_indices = [seg_model.targets.index(name) for name in THORACIC_TARGETS]
    n_imgs = len(images_uint8)
    masks = np.zeros((n_imgs, out_size, out_size), dtype=np.float32)

    for start in range(0, n_imgs, batch_size):
        batch_u8 = images_uint8[start : start + batch_size].astype(np.float32)
        x_xrv = ((batch_u8 / 255.0) * 2.0 - 1.0) * 1024.0
        xb = torch.from_numpy(x_xrv).unsqueeze(1).to(device)
        logits = seg_model(xb)
        probs = torch.sigmoid(logits[:, target_indices, :, :])
        combined = (probs > 0.5).any(dim=1, keepdim=True).float()
        resized = F.interpolate(combined, size=(out_size, out_size), mode="nearest")
        masks[start : start + batch_size] = resized.squeeze(1).cpu().numpy()
    return masks


def normalize_uint8_batch(images_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert (B, H, W) uint8 grayscale images into ImageNet-normalised (B, 3, H, W) tensors."""
    arr = images_uint8.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (t - mean) / std


def resolve_shared_target_cam_indices(probs_14: np.ndarray) -> dict[str, list[int]]:
    """Map each of the 9 shared targets to its NIH logit index for each image in a batch."""
    nih_idx = {name: i for i, name in enumerate(NIH_LABELS)}
    nodule_idx = nih_idx["Nodule"]
    mass_idx = nih_idx["Mass"]

    indices_by_target: dict[str, list[int]] = {}
    for target, spec in SHARED_TARGETS.items():
        nih_labels = spec["nih_labels"]
        if len(nih_labels) == 1:
            idx = nih_idx[nih_labels[0]]
            indices_by_target[target] = [idx] * len(probs_14)
        else:
            chosen = [
                mass_idx if float(probs_14[i, mass_idx]) >= float(probs_14[i, nodule_idx]) else nodule_idx
                for i in range(len(probs_14))
            ]
            indices_by_target[target] = chosen
    return indices_by_target


def _spearman_batched_on_device(
    a_cpu: torch.Tensor,
    b_cpu: torch.Tensor,
    device: torch.device,
    row_batch_size: int = 64,
) -> torch.Tensor:
    """Compute vectorized Spearman row-wise on ``device`` while keeping tensors on CPU."""
    n = a_cpu.shape[0]
    parts: list[torch.Tensor] = []
    for s in range(0, n, row_batch_size):
        a_dev = a_cpu[s : s + row_batch_size].to(device)
        b_dev = b_cpu[s : s + row_batch_size].to(device)
        parts.append(spearman_torch(a_dev, b_dev).cpu())
        del a_dev, b_dev
    return torch.cat(parts, dim=0)


def compute_signals_for_batch(
    model: torch.nn.Module,
    images_uint8: np.ndarray,
    image_ids: list[str],
    npy_rows: list[int],
    thoracic_masks: np.ndarray,
    probs_14: np.ndarray | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Compute stability, agreement, localisation, and discriminativeness for all 9 targets."""
    device = next(model.parameters()).device
    model.eval()
    n_imgs = len(images_uint8)
    target_names = list(SHARED_TARGETS.keys())
    cpu_device = torch.device("cpu")

    # Keep full normalized and perturbed tensors on CPU; stream only batch_size slices to GPU.
    x_norm_cpu = normalize_uint8_batch(images_uint8, device=cpu_device)

    if probs_14 is None:
        probs_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, n_imgs, batch_size):
                xb = x_norm_cpu[s : s + batch_size].to(device)
                probs_chunks.append(torch.sigmoid(model(xb)).cpu().numpy())
                del xb
        probs_14 = np.concatenate(probs_chunks, axis=0)

    cam_idx_map = resolve_shared_target_cam_indices(probs_14)

    noise_02 = torch.empty_like(x_norm_cpu)
    noise_05 = torch.empty_like(x_norm_cpu)
    for i, row_id in enumerate(npy_rows):
        gen = torch.Generator(device="cpu").manual_seed(42 + int(row_id))
        n1 = torch.randn(x_norm_cpu.shape[1:], generator=gen, dtype=torch.float32) * 0.02
        n2 = torch.randn(x_norm_cpu.shape[1:], generator=gen, dtype=torch.float32) * 0.05
        noise_02[i] = n1
        noise_05[i] = n2

    x_p1_cpu = x_norm_cpu + noise_02
    x_p2_cpu = x_norm_cpu + noise_05
    x_p3_cpu = x_norm_cpu * 1.05
    del noise_02, noise_05

    exp_gc = CamExplainer(model, method="gradcampp")
    exp_hr = CamExplainer(model, method="hirescam")
    exp_lc = CamExplainer(model, method="layercam")

    def _run_cam_batched(explainer: CamExplainer, x_cpu: torch.Tensor, cls_list: list[int]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for s in range(0, n_imgs, batch_size):
            xb = x_cpu[s : s + batch_size].to(device)
            maps_np = explainer(xb, cls_list[s : s + batch_size])
            parts.append(torch.from_numpy(maps_np).reshape(len(maps_np), -1))
            del xb, maps_np
        return torch.cat(parts, dim=0)

    # Finished maps stay on CPU; only GradCAM++ maps are kept across targets for discriminativeness.
    maps_gc_cpu: dict[str, torch.Tensor] = {}
    masks_flat_cpu = torch.from_numpy(thoracic_masks.astype(np.float32)).reshape(n_imgs, -1)
    spearman_batch = max(1, min(64, batch_size * 2))

    stability_by_target: dict[str, torch.Tensor] = {}
    agreement_by_target: dict[str, torch.Tensor] = {}
    localisation_by_target: dict[str, torch.Tensor] = {}

    for target in target_names:
        cls_list = cam_idx_map[target]
        mgc = _run_cam_batched(exp_gc, x_norm_cpu, cls_list)
        mhr = _run_cam_batched(exp_hr, x_norm_cpu, cls_list)
        mlc = _run_cam_batched(exp_lc, x_norm_cpu, cls_list)
        mp1 = _run_cam_batched(exp_gc, x_p1_cpu, cls_list)
        mp2 = _run_cam_batched(exp_gc, x_p2_cpu, cls_list)
        mp3 = _run_cam_batched(exp_gc, x_p3_cpu, cls_list)

        s1 = _spearman_batched_on_device(mgc, mp1, device=device, row_batch_size=spearman_batch)
        s2 = _spearman_batched_on_device(mgc, mp2, device=device, row_batch_size=spearman_batch)
        s3 = _spearman_batched_on_device(mgc, mp3, device=device, row_batch_size=spearman_batch)
        stability_by_target[target] = torch.nanmean(torch.stack([s1, s2, s3], dim=1), dim=1)
        del mp1, mp2, mp3

        a12 = _spearman_batched_on_device(mgc, mhr, device=device, row_batch_size=spearman_batch)
        a13 = _spearman_batched_on_device(mgc, mlc, device=device, row_batch_size=spearman_batch)
        a23 = _spearman_batched_on_device(mhr, mlc, device=device, row_batch_size=spearman_batch)
        agreement_by_target[target] = torch.nanmean(torch.stack([a12, a13, a23], dim=1), dim=1)
        del mhr, mlc

        mgc_sum = mgc.sum(dim=1)
        loc = torch.where(
            mgc_sum > 1e-12,
            (mgc * masks_flat_cpu).sum(dim=1) / mgc_sum.clamp(min=1e-12),
            torch.zeros_like(mgc_sum),
        )
        localisation_by_target[target] = torch.clamp(loc, 0.0, 1.0)
        maps_gc_cpu[target] = mgc

    exp_gc.release()
    exp_hr.release()
    exp_lc.release()
    del x_norm_cpu, x_p1_cpu, x_p2_cpu, x_p3_cpu

    rows: list[dict[str, Any]] = []
    for target in target_names:
        mgc = maps_gc_cpu[target]
        other_corrs = [
            _spearman_batched_on_device(
                mgc, maps_gc_cpu[other], device=device, row_batch_size=spearman_batch
            )
            for other in target_names
            if other != target
        ]
        other_stack = torch.stack(other_corrs, dim=1)
        all_nan = torch.isnan(other_stack).all(dim=1)
        safe_stack = torch.where(
            torch.isnan(other_stack),
            torch.full_like(other_stack, float("-inf")),
            other_stack,
        )
        max_other = safe_stack.max(dim=1).values
        disc = torch.where(all_nan, torch.full_like(max_other, float("nan")), 1.0 - max_other)

        stab_np = stability_by_target[target].numpy()
        agr_np = agreement_by_target[target].numpy()
        loc_np = localisation_by_target[target].numpy()
        disc_np = disc.numpy()

        for i in range(n_imgs):
            rows.append(
                {
                    "image_id": image_ids[i],
                    "target": target,
                    "stability": float(stab_np[i]),
                    "agreement": float(agr_np[i]),
                    "localisation": float(loc_np[i]),
                    "discriminativeness": float(disc_np[i]),
                }
            )

    return pd.DataFrame(
        rows,
        columns=["image_id", "target", "stability", "agreement", "localisation", "discriminativeness"],
    )


def compute_signals_for_single_target(
    model: torch.nn.Module,
    image_uint8: np.ndarray,
    target: str,
    thoracic_mask: np.ndarray,
    probs_14: np.ndarray | None = None,
    row_seed_offset: int = 0,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute the 4 reliability signals and Grad-CAM++ map for one image and one target.

    Uses the exact same definitions, fixed-seed perturbations, ``spearman_torch``,
    ``localisation_score``, and ``discriminativeness_score`` as
    ``compute_signals_for_batch``, while computing HiResCAM, LayerCAM, and the 3
    perturbations only for ``target`` for faster CPU demo execution.
    """
    if target not in SHARED_TARGETS:
        raise ValueError(f"Unknown target '{target}'. Expected one of {list(SHARED_TARGETS)}.")

    device = next(model.parameters()).device
    model.eval()
    target_names = list(SHARED_TARGETS.keys())
    x_norm = normalize_uint8_batch(image_uint8[None, :, :], device=device)

    if probs_14 is None:
        with torch.no_grad():
            probs_14 = torch.sigmoid(model(x_norm)).cpu().numpy()

    cam_idx_map = resolve_shared_target_cam_indices(probs_14)
    target_cls = cam_idx_map[target][0]

    gen = torch.Generator(device="cpu").manual_seed(42 + int(row_seed_offset))
    n1 = (torch.randn(x_norm.shape[1:], generator=gen, dtype=torch.float32) * 0.02).unsqueeze(0).to(device)
    n2 = (torch.randn(x_norm.shape[1:], generator=gen, dtype=torch.float32) * 0.05).unsqueeze(0).to(device)
    x_p1 = x_norm + n1
    x_p2 = x_norm + n2
    x_p3 = x_norm * 1.05

    exp_gc = CamExplainer(model, method="gradcampp")
    exp_hr = CamExplainer(model, method="hirescam")
    exp_lc = CamExplainer(model, method="layercam")

    maps_gc_by_target = {t: exp_gc(x_norm, cam_idx_map[t][0])[0] for t in target_names}
    mgc_np = maps_gc_by_target[target]
    mhr_np = exp_hr(x_norm, target_cls)[0]
    mlc_np = exp_lc(x_norm, target_cls)[0]
    mp1_np = exp_gc(x_p1, target_cls)[0]
    mp2_np = exp_gc(x_p2, target_cls)[0]
    mp3_np = exp_gc(x_p3, target_cls)[0]

    exp_gc.release()
    exp_hr.release()
    exp_lc.release()

    mgc_f = torch.from_numpy(mgc_np.reshape(1, -1))
    mhr_f = torch.from_numpy(mhr_np.reshape(1, -1))
    mlc_f = torch.from_numpy(mlc_np.reshape(1, -1))
    mp1_f = torch.from_numpy(mp1_np.reshape(1, -1))
    mp2_f = torch.from_numpy(mp2_np.reshape(1, -1))
    mp3_f = torch.from_numpy(mp3_np.reshape(1, -1))

    stab = float(
        torch.nanmean(
            torch.cat(
                [spearman_torch(mgc_f, mp1_f), spearman_torch(mgc_f, mp2_f), spearman_torch(mgc_f, mp3_f)]
            )
        ).item()
    )
    agr = float(
        torch.nanmean(
            torch.cat(
                [spearman_torch(mgc_f, mhr_f), spearman_torch(mgc_f, mlc_f), spearman_torch(mhr_f, mlc_f)]
            )
        ).item()
    )
    loc = localisation_score(mgc_np, thoracic_mask)
    disc = discriminativeness_score(
        mgc_np, [maps_gc_by_target[other] for other in target_names if other != target]
    )

    return {
        "stability": stab,
        "agreement": agr,
        "localisation": loc,
        "discriminativeness": disc,
    }, mgc_np


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Spearman and signal formulas on tiny fake arrays.")
    parser.parse_args()
    a = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    b = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    print(f"spearman(a, a) = {spearman_torch(a, b).item():.4f}")
    print(f"localisation(inside) = {localisation_score(np.array([[1, 0], [0, 0]]), np.array([[1, 0], [0, 0]])):.4f}")


if __name__ == "__main__":
    main()
