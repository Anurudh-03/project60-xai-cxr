"""Diagnose CAM activations, gradients, and all-zero map rates for Swin-T and DenseNet-121.

Loads 8 real VinBigData images + trained checkpoints when available via
``configs/paths.yaml``; falls back to sparse-BCE trained synthetic inputs on CPU
machines without local data/checkpoints (clearly labeled in stdout).

How to run:
    python scripts/diagnose_cam.py
    P60_PROFILE=kaggle python scripts/diagnose_cam.py
    python scripts/diagnose_cam.py --swin-layer auto
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import NIH_LABELS, SHARED_TARGETS  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, resolve_vin_data_paths  # noqa: E402
from src.models.factory import create_model  # noqa: E402
from src.signals.signals import normalize_uint8_batch, resolve_shared_target_cam_indices  # noqa: E402
from src.xai.cam import CamExplainer, resolve_cam_target_and_reshape  # noqa: E402


def _make_simulated_nih_model_and_batch(
    timm_name: str,
    n_images: int = 8,
    seed: int = 42,
) -> tuple[nn.Module, torch.Tensor, list[int]]:
    """Build deterministic sparse-BCE trained weights + inputs when real data is absent."""
    torch.manual_seed(seed)
    model = create_model(timm_name, num_classes=len(NIH_LABELS), pretrained=False)
    x_norm = torch.randn(n_images, 3, 224, 224)
    y = torch.zeros(n_images, len(NIH_LABELS))
    for i in range(n_images):
        y[i, i % len(NIH_LABELS)] = 1.0

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(15):
        opt.zero_grad()
        loss_fn(model(x_norm), y).backward()
        opt.step()
    model.eval()
    model.zero_grad(set_to_none=True)

    # Pick non-positive classes as targets (matching typical NIH prevalence) plus positives.
    class_indices = [(i + 3) % len(NIH_LABELS) for i in range(n_images)]
    return model, x_norm, class_indices


def _load_real_model_and_batch(
    run_name: str,
    n_images: int,
    paths: dict[str, str],
    device: torch.device,
) -> tuple[nn.Module, torch.Tensor, list[int]]:
    results_dir = Path(paths["results_dir"])
    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    vin_df = pd.read_csv(vin_idx_path)

    subset_a_path = results_dir / "subsets" / "A.csv"
    if subset_a_path.is_file():
        sub_ids = pd.read_csv(subset_a_path)["image_id"].astype(str).head(n_images).tolist()
        sub_df = (
            pd.DataFrame({"image_id": sub_ids})
            .merge(vin_df[["image_id", "npy_row"]], on="image_id", how="left")
        )
    else:
        sub_df = vin_df.head(n_images)

    rows = sub_df["npy_row"].astype(int).to_numpy()
    vin_arr = np.load(vin_npy_path, mmap_mode="r")
    imgs_u8 = np.array(vin_arr[rows], copy=True)

    model, _ = load_model_from_checkpoint(run_name, results_dir=results_dir, device=device)
    x_norm = normalize_uint8_batch(imgs_u8, device=device)
    with torch.no_grad():
        probs_14 = torch.sigmoid(model(x_norm)).cpu().numpy()

    cam_idx_map = resolve_shared_target_cam_indices(probs_14)
    target_names = list(SHARED_TARGETS.keys())
    # Explain each image's highest-probability shared target or rotating target across the 8 images.
    class_indices = [
        cam_idx_map[target_names[i % len(target_names)]][i] for i in range(len(rows))
    ]
    return model, x_norm, class_indices


def _inspect_model(
    label: str,
    model: nn.Module,
    x_norm: torch.Tensor,
    class_indices: list[int],
    batch_size: int = 8,
) -> None:
    model.eval()
    target_layers, reshape_fn = resolve_cam_target_and_reshape(model)
    layer = target_layers[0]

    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    def _fwd_hook(mod, inp, out):
        acts.append(out.detach())

        def _bwd_hook(grad):
            grads.append(grad.detach())

        out.register_hook(_bwd_hook)

    handle = layer.register_forward_hook(_fwd_hook)
    try:
        logits = model(x_norm)
        selected = torch.stack([logits[i, c] for i, c in enumerate(class_indices)]).sum()
        model.zero_grad(set_to_none=True)
        selected.backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    a0 = acts[0]
    g0 = grads[0]
    g_spatial = g0.reshape(g0.shape[0], -1, g0.shape[-1]) if a0.ndim in (3, 4) and "swin" in label.lower() else g0.reshape(g0.shape[0], g0.shape[1], -1).transpose(1, 2)
    spatial_std = float(g_spatial.std(dim=1).mean().item())

    with torch.no_grad():
        probs = torch.sigmoid(logits).cpu().numpy()

    layer_name = next((n for n, m in model.named_modules() if m is layer), layer.__class__.__name__)
    print(f"\n=== {label} ===")
    print(f"  target_layer   : {layer_name} ({layer.__class__.__name__})")
    print(f"  act_shape      : {tuple(a0.shape)}, range=[{float(a0.min()):.3f}, {float(a0.max()):.3f}]")
    print(
        f"  grad_shape     : {tuple(g0.shape)}, mean_abs={float(g0.abs().mean()):.3e}, "
        f"max_abs={float(g0.abs().max()):.3e}, spatial_std={spatial_std:.3e}"
    )
    print(f"  mean_prob(14)  : {float(probs.mean()):.4f}")

    for method in ("gradcampp", "hirescam", "layercam"):
        explainer = CamExplainer(model, method=method)
        parts: list[np.ndarray] = []
        for s in range(0, len(x_norm), batch_size):
            parts.append(explainer(x_norm[s : s + batch_size], class_indices[s : s + batch_size]))
        maps = np.concatenate(parts, axis=0)
        flat = maps.reshape(len(maps), -1)
        zero_frac = float((flat.max(axis=1) <= 1e-12).mean())
        mean_std = float(flat.std(axis=1).mean())
        print(f"  {method:10s}     : zero_frac={zero_frac:.3f} ({int(zero_frac * len(maps))}/{len(maps)}), map_std={mean_std:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose Swin-T and DenseNet-121 CAM outputs.")
    parser.add_argument("--n-images", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    has_real_data = (
        vin_npy_path.is_file()
        and vin_idx_path.is_file()
        and (results_dir / "checkpoints" / "swin_tiny" / "best.pt").is_file()
        and (results_dir / "checkpoints" / "densenet121" / "best.pt").is_file()
    )

    if has_real_data:
        print(f"Using REAL VinBigData images from {vin_npy_path} and best.pt checkpoints on {device}.")
        for label, run_name in (("Swin-T", "swin_tiny"), ("DenseNet-121", "densenet121")):
            model, x_norm, cls_idx = _load_real_model_and_batch(
                run_name=run_name, n_images=args.n_images, paths=paths, device=device
            )
            _inspect_model(label, model, x_norm, cls_idx, batch_size=args.batch_size)
    else:
        print(
            "[LOCAL SYNTHETIC FALLBACK] vin_224.npy or checkpoints not found locally; "
            "simulating 8 images with sparse-BCE trained weights on CPU."
        )
        for label, timm_name in (
            ("Swin-T", "swin_tiny_patch4_window7_224"),
            ("DenseNet-121", "densenet121"),
        ):
            model, x_norm, cls_idx = _make_simulated_nih_model_and_batch(
                timm_name=timm_name, n_images=args.n_images, seed=args.seed
            )
            _inspect_model(label, model, x_norm, cls_idx, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
