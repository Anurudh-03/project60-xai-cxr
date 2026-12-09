"""CAM explainers (GradCAM++, HiResCAM, LayerCAM) and randomisation sanity check.

Target layers chosen for Project 60 timm models:
- DenseNet-121 (``densenet121``): ``model.features.norm5`` (the final
  BatchNormAct2d feature map before global pooling, output shape 7x7 for 224px).
- Swin-T (``swin_tiny_patch4_window7_224``): ``model.layers[-1].blocks[-1].norm1``
  (the LayerNorm before WindowAttention in the last Swin block, output shape
  (B, 7, 7, 768) NHWC), paired with ``swin_reshape_transform`` to convert
  NHWC/BLC tokens to NCHW. (Do NOT use ``model.norm``: it sits directly before
  global average pooling so gradients are spatially constant and zero-centered
  LayerNorm activations collapse to all-zero maps after CAM ReLU on negative
  predictions.)

How to run:
    python -m src.xai.cam --timm-name densenet121 --method gradcampp
"""

from __future__ import annotations

import argparse
import copy
import math
from typing import Sequence

import numpy as np
from pytorch_grad_cam import GradCAMPlusPlus, HiResCAM, LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr
import torch
import torch.nn as nn

CAM_METHODS = {
    "gradcampp": GradCAMPlusPlus,
    "hirescam": HiResCAM,
    "layercam": LayerCAM,
}


def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """Convert timm Swin output tokens (B, H, W, C) or (B, L, C) to (B, C, H, W)."""
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.ndim == 3:
        b, n_tokens, c = tensor.shape
        side = int(math.isqrt(n_tokens))
        if side * side != n_tokens:
            raise ValueError(f"Cannot reshape {n_tokens} tokens into a square feature map.")
        return tensor.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Expected 3D or 4D Swin tensor, got shape {tuple(tensor.shape)}.")


def resolve_cam_target_and_reshape(model: nn.Module):
    """Select the target layer and optional reshape_transform for a model."""
    # timm DenseNet-121: features.norm5 is the final 7x7 conv feature map before global_pool.
    features = getattr(model, "features", None)
    if features is not None and hasattr(features, "norm5"):
        return [features.norm5], None

    # timm Swin-T: first LayerNorm inside the last Swin block (before WindowAttention),
    # yielding (B, 7, 7, 768) NHWC activations and spatially varying attention gradients.
    layers = getattr(model, "layers", None)
    if layers is not None and len(layers) > 0:
        last_stage = layers[-1]
        blocks = getattr(last_stage, "blocks", None)
        if blocks is not None and len(blocks) > 0 and hasattr(blocks[-1], "norm1"):
            return [blocks[-1].norm1], swin_reshape_transform
        if hasattr(model, "norm"):
            return [model.norm], swin_reshape_transform

    # Generic fallback (for timm EfficientNet or small test ConvNets): last Conv2d.
    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return [last_conv], None

    raise ValueError("Could not automatically determine target layer for CAM.")


def _minmax_scale_batch(maps: np.ndarray) -> np.ndarray:
    """Scale each (H, W) map in a (B, H, W) array independently to [0, 1] float32."""
    out = np.zeros_like(maps, dtype=np.float32)
    for i in range(maps.shape[0]):
        m = maps[i].astype(np.float32, copy=False)
        m_min = float(np.min(m))
        m_max = float(np.max(m))
        denom = m_max - m_min
        if denom > 1e-12:
            out[i] = (m - m_min) / denom
        else:
            out[i] = 0.0
    return out


class CamExplainer:
    """Unified wrapper around pytorch-grad-cam for GradCAM++, HiResCAM, and LayerCAM."""

    def __init__(
        self,
        model: nn.Module,
        method: str = "gradcampp",
        target_layers: list[nn.Module] | None = None,
        reshape_transform=None,
    ) -> None:
        key = method.lower()
        if key not in CAM_METHODS:
            raise ValueError(f"Unknown CAM method '{method}'. Expected one of {sorted(CAM_METHODS)}.")

        self.model = model
        self.model.eval()
        self.method = key
        if target_layers is None:
            resolved_layers, resolved_reshape = resolve_cam_target_and_reshape(model)
            self.target_layers = resolved_layers
            self.reshape_transform = (
                reshape_transform if reshape_transform is not None else resolved_reshape
            )
        else:
            self.target_layers = target_layers
            self.reshape_transform = reshape_transform

        self._cam_cls = CAM_METHODS[key]

    def __enter__(self) -> "CamExplainer":
        return self

    def __exit__(self, exc_type, exc_value, exc_tb) -> None:
        self.release()

    def release(self) -> None:
        """Clear gradients on the explained model (hooks are already released per batch)."""
        self.model.zero_grad(set_to_none=True)

    def __call__(
        self,
        images_batch: torch.Tensor,
        class_indices: int | Sequence[int] | np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Compute min-max scaled (B, H, W) float32 CAMs and release hooks/graphs immediately."""
        device = next(self.model.parameters()).device
        xb = images_batch.to(device)
        batch_size = xb.shape[0]

        if isinstance(class_indices, (int, np.integer)):
            targets = [ClassifierOutputTarget(int(class_indices)) for _ in range(batch_size)]
        else:
            idx_list = [int(c) for c in class_indices]
            if len(idx_list) != batch_size:
                raise ValueError(
                    f"Length of class_indices ({len(idx_list)}) must match batch size ({batch_size}). "
                    "Use explain_classes() for multiple classes per image."
                )
            targets = [ClassifierOutputTarget(c) for c in idx_list]

        # Instantiate and release pytorch-grad-cam hooks per call so multiple explainers
        # never leave competing hooks or retained autograd graphs (`cam.outputs`) on the model.
        cam = self._cam_cls(
            model=self.model,
            target_layers=self.target_layers,
            reshape_transform=self.reshape_transform,
        )
        try:
            raw_maps = cam(input_tensor=xb, targets=targets)
            scaled = _minmax_scale_batch(raw_maps)
        finally:
            if hasattr(cam, "outputs"):
                cam.outputs = None
            aag = getattr(cam, "activations_and_grads", None)
            if aag is not None:
                aag.release()
            self.model.zero_grad(set_to_none=True)
            del cam, xb
        return scaled

    def explain_classes(
        self,
        images_batch: torch.Tensor,
        class_indices: Sequence[int],
    ) -> dict[int, np.ndarray]:
        """Compute (B, H, W) CAMs for several class indices on the same image batch."""
        return {int(c): self(images_batch, int(c)) for c in class_indices}


def _reinit_final_classifier(model: nn.Module, seed: int = 123) -> None:
    """Re-initialise the final linear classifier layer in-place."""
    torch.manual_seed(seed)
    target_linear: nn.Linear | None = None
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()
        if isinstance(clf, nn.Linear):
            target_linear = clf
        elif isinstance(clf, nn.Module):
            for m in reversed(list(clf.modules())):
                if isinstance(m, nn.Linear):
                    target_linear = m
                    break
    if target_linear is None:
        for m in reversed(list(model.modules())):
            if isinstance(m, nn.Linear):
                target_linear = m
                break
    if target_linear is None:
        raise ValueError("Could not locate final nn.Linear classifier layer to randomise.")
    target_linear.reset_parameters()


def _explain_in_batches(
    explainer: CamExplainer,
    images: torch.Tensor,
    class_idx: int | Sequence[int],
    batch_size: int | None,
) -> np.ndarray:
    n = len(images)
    if batch_size is None or batch_size >= n:
        return explainer(images, class_idx)
    parts: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        cls_slice = (
            class_idx
            if isinstance(class_idx, (int, np.integer))
            else list(class_idx)[s : s + batch_size]
        )
        parts.append(explainer(images[s : s + batch_size], cls_slice))
    return np.concatenate(parts, axis=0)


def sanity_check_randomisation(
    model: nn.Module,
    images: torch.Tensor,
    class_idx: int | Sequence[int],
    method: str = "gradcampp",
    seed: int = 123,
    batch_size: int | None = None,
) -> float:
    """Re-initialise final classifier layer and return mean Spearman vs original maps."""
    orig_explainer = CamExplainer(model, method=method)
    orig_maps = _explain_in_batches(orig_explainer, images, class_idx, batch_size=batch_size)
    orig_explainer.release()

    rand_model = copy.deepcopy(model)
    rand_model.eval()
    _reinit_final_classifier(rand_model, seed=seed)
    rand_explainer = CamExplainer(rand_model, method=method)
    rand_maps = _explain_in_batches(rand_explainer, images, class_idx, batch_size=batch_size)
    rand_explainer.release()
    del rand_model

    corrs: list[float] = []
    for i in range(orig_maps.shape[0]):
        a = orig_maps[i].ravel()
        b = rand_maps[i].ravel()
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        rho = float(spearmanr(a, b).statistic)
        if not np.isnan(rho):
            corrs.append(rho)
    return float(np.mean(corrs)) if corrs else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CAM explainer on a random CPU batch.")
    parser.add_argument("--timm-name", type=str, default="densenet121")
    parser.add_argument("--method", type=str, default="gradcampp", choices=sorted(CAM_METHODS))
    args = parser.parse_args()

    from src.models.factory import create_model

    model = create_model(args.timm_name, num_classes=14, pretrained=False)
    explainer = CamExplainer(model, method=args.method)
    xb = torch.randn(2, 3, 224, 224)
    maps = explainer(xb, [0, 1])
    print(
        f"Method={args.method}, target_layer={explainer.target_layers[0].__class__.__name__}, "
        f"maps shape={maps.shape}, min={maps.min():.4f}, max={maps.max():.4f}"
    )


if __name__ == "__main__":
    main()
