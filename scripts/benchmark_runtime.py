"""Runtime benchmark for all 6 XAI methods on 50 fixed Subset B images (batch size 1).

Measures seconds per image (with 5 warm-up runs ignored and CUDA synchronization)
for:
- Grad-CAM++
- HiResCAM
- LayerCAM
- Integrated Gradients (captum, n_steps=50)
- LIME (num_samples=1000, GPU batch_size=100)
- SHAP (GradientExplainer, nsamples=50, 20 NIH training background images)

Reports median and IQR (plus Q25/Q75) per method and records the GPU device name.
Saves ``results/tables/runtime.csv`` and ``results/figures/runtime.png`` (log scale).

How to run:
    python scripts/benchmark_runtime.py
    P60_PROFILE=kaggle python scripts/benchmark_runtime.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Callable

from captum.attr import IntegratedGradients
from lime.lime_image import LimeImageExplainer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.data.dataset import resolve_nih_data_paths  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, resolve_vin_data_paths  # noqa: E402
from src.signals.signals import normalize_uint8_batch  # noqa: E402
from src.xai.cam import CamExplainer  # noqa: E402
from src.xai.lime_shap import (  # noqa: E402
    _TargetLogitWrapper,
    build_shap_background_from_nih,
    explain_lime_image,
    minmax_scale_2d,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_single_image_method(
    run_one_fn: Callable[[int], None],
    n_images: int,
    n_warmup: int,
    device: torch.device,
) -> list[float]:
    """Run ``n_warmup`` ignored warmup passes on index 0.. and ``n_images`` timed runs."""
    for w in range(n_warmup):
        run_one_fn(w % n_images)
        _sync_cuda(device)

    timings: list[float] = []
    for idx in range(n_images):
        _sync_cuda(device)
        t0 = time.perf_counter()
        run_one_fn(idx)
        _sync_cuda(device)
        timings.append(float(time.perf_counter() - t0))
    return timings


def summarize_timings(
    timings_by_method: dict[str, list[float]],
    n_images: int,
    n_warmup: int,
    gpu_name: str,
) -> pd.DataFrame:
    """Compute median, Q25, Q75, IQR, and mean seconds per method."""
    rows: list[dict[str, Any]] = []
    for method, vals in timings_by_method.items():
        arr = np.asarray(vals, dtype=np.float64)
        q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        rows.append(
            {
                "method": method,
                "median_seconds": float(med),
                "iqr_seconds": float(q75 - q25),
                "q25_seconds": float(q25),
                "q75_seconds": float(q75),
                "mean_seconds": float(np.mean(arr)),
                "n_images": int(n_images),
                "n_warmup": int(n_warmup),
                "gpu_name": gpu_name,
            }
        )
    return pd.DataFrame(rows)


def plot_runtime_log(runtime_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot horizontal bar chart of runtime per image on a log10 seconds scale."""
    df = runtime_df.sort_values("median_seconds", ascending=True).reset_index(drop=True)
    y = np.arange(len(df), dtype=np.float64)
    medians = df["median_seconds"].to_numpy(dtype=np.float64)
    err_lo = np.maximum(0.0, medians - df["q25_seconds"].to_numpy(dtype=np.float64))
    err_hi = np.maximum(0.0, df["q75_seconds"].to_numpy(dtype=np.float64) - medians)
    gpu_name = str(df["gpu_name"].iloc[0]) if not df.empty else "Unknown"

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.barh(y, medians, xerr=[err_lo, err_hi], capsize=4, color="#2b6cb0", alpha=0.88)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(df["method"].tolist(), fontsize=10)
    ax.set_xlabel("Runtime per Image (seconds, log scale)")
    ax.set_title(
        f"DenseNet-121 Explanation Runtime (n={int(df['n_images'].iloc[0])}, "
        f"batch=1, median & IQR, {gpu_name})"
    )
    ax.grid(True, axis="x", which="both", linestyle="--", alpha=0.4)

    for yi, med in zip(y, medians):
        ax.text(med * 1.15, yi, f"{med:.4f}s", va="center", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def benchmark_all_methods(
    model: torch.nn.Module,
    imgs_u8: np.ndarray,
    class_indices: list[int],
    background_norm: torch.Tensor,
    n_warmup: int = 5,
    ig_steps: int = 50,
    ig_internal_batch: int = 25,
    lime_samples: int = 1000,
    lime_batch_size: int = 100,
    shap_nsamples: int = 50,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Run timed batch-size-1 explanation benchmarks across all 6 methods."""
    device = next(model.parameters()).device
    model.eval()
    n_images = len(imgs_u8)

    x_norm_all = normalize_uint8_batch(imgs_u8, device=device)

    exp_gc = CamExplainer(model, method="gradcampp")
    exp_hr = CamExplainer(model, method="hirescam")
    exp_lc = CamExplainer(model, method="layercam")
    ig = IntegratedGradients(model)
    lime_exp = LimeImageExplainer(random_state=seed)
    shap_cache: dict[int, shap.GradientExplainer] = {}

    def _run_cam(explainer: CamExplainer, idx: int) -> None:
        _ = explainer(x_norm_all[idx : idx + 1], [class_indices[idx]])

    def _run_ig(idx: int) -> None:
        xb = x_norm_all[idx : idx + 1]
        baseline = torch.zeros_like(xb)
        attr = ig.attribute(
            xb,
            baselines=baseline,
            target=int(class_indices[idx]),
            n_steps=int(ig_steps),
            internal_batch_size=int(ig_internal_batch),
        )
        _ = minmax_scale_2d(attr.abs().sum(dim=1).squeeze(0).detach().cpu().numpy())
        model.zero_grad(set_to_none=True)

    def _run_lime(idx: int) -> None:
        _ = explain_lime_image(
            explainer=lime_exp,
            img_u8=imgs_u8[idx],
            model=model,
            class_idx=int(class_indices[idx]),
            device=device,
            num_samples=lime_samples,
            batch_size=lime_batch_size,
            seed=seed + idx,
        )

    def _run_shap(idx: int) -> None:
        cls_key = int(class_indices[idx])
        if cls_key not in shap_cache:
            wrapped = _TargetLogitWrapper(model, target_idx=cls_key).to(device).eval()
            shap_cache[cls_key] = shap.GradientExplainer(wrapped, background_norm)
        sv = shap_cache[cls_key].shap_values(
            x_norm_all[idx : idx + 1],
            nsamples=int(shap_nsamples),
            rseed=seed + idx,
        )
        if isinstance(sv, tuple):
            sv = sv[0]
        if isinstance(sv, list):
            sv = sv[0]
        arr = np.asarray(sv, dtype=np.float32)
        arr_3hw = arr[0, :, :, :, 0] if arr.ndim == 5 else arr[0]
        _ = minmax_scale_2d(np.abs(arr_3hw).sum(axis=0))
        model.zero_grad(set_to_none=True)

    methods: list[tuple[str, Callable[[int], None]]] = [
        ("Grad-CAM++", lambda idx: _run_cam(exp_gc, idx)),
        ("HiResCAM", lambda idx: _run_cam(exp_hr, idx)),
        ("LayerCAM", lambda idx: _run_cam(exp_lc, idx)),
        ("Integrated Gradients", _run_ig),
        ("LIME", _run_lime),
        ("SHAP", _run_shap),
    ]

    results: dict[str, list[float]] = {}
    for name, fn in methods:
        print(f"Benchmarking {name} (warmup={n_warmup}, images={n_images})...")
        results[name] = time_single_image_method(
            fn, n_images=n_images, n_warmup=n_warmup, device=device
        )
    return results


def run_benchmark_pipeline(
    n_images: int = 50,
    n_warmup: int = 5,
    ig_steps: int = 50,
    lime_samples: int = 1000,
    lime_batch_size: int = 100,
    shap_nsamples: int = 50,
    n_bg: int = 20,
    seed: int = 42,
    profile: str | None = None,
) -> tuple[Path, Path]:
    """Load DenseNet-121 + first 50 images of subset B and benchmark runtime on GPU."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    subset_b_path = results_dir / "subsets" / "B.csv"
    if not subset_b_path.is_file():
        raise FileNotFoundError(
            f"Missing {subset_b_path}. Run `python -m src.analysis.make_subsets` first."
        )

    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    nih_npy_path, nih_idx_path = resolve_nih_data_paths(paths)

    sub_b = pd.read_csv(subset_b_path).head(n_images)
    vin_df = pd.read_csv(vin_idx_path)
    merged = sub_b[["image_id"]].merge(vin_df[["image_id", "npy_row"]], on="image_id", how="left")
    if merged["npy_row"].isna().any():
        missing = merged.loc[merged["npy_row"].isna(), "image_id"].head(5).tolist()
        raise ValueError(f"Subset B image_ids missing from {vin_idx_path}: {missing}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type != "cuda":
        print("WARNING: CUDA GPU not available; running benchmark on CPU.")

    model, _ = load_model_from_checkpoint("densenet121", results_dir=results_dir, device=device)
    vin_arr = np.load(vin_npy_path, mmap_mode="r")
    imgs_u8 = np.array(vin_arr[merged["npy_row"].astype(int).to_numpy()], copy=True)

    x_norm = normalize_uint8_batch(imgs_u8, device=device)
    with torch.no_grad():
        probs_14 = torch.sigmoid(model(x_norm)).cpu().numpy()
    del x_norm
    class_indices = np.argmax(probs_14, axis=1).astype(int).tolist()

    background_norm = build_shap_background_from_nih(
        nih_npy_path=nih_npy_path,
        nih_index_csv=nih_idx_path,
        n_bg=n_bg,
        seed=seed,
        device=device,
    )

    timings_by_method = benchmark_all_methods(
        model=model,
        imgs_u8=imgs_u8,
        class_indices=class_indices,
        background_norm=background_norm,
        n_warmup=n_warmup,
        ig_steps=ig_steps,
        lime_samples=lime_samples,
        lime_batch_size=lime_batch_size,
        shap_nsamples=shap_nsamples,
        seed=seed,
    )

    runtime_df = summarize_timings(
        timings_by_method, n_images=len(imgs_u8), n_warmup=n_warmup, gpu_name=gpu_name
    )

    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_out = tables_dir / "runtime.csv"
    fig_out = figures_dir / "runtime.png"
    runtime_df.to_csv(csv_out, index=False)
    plot_runtime_log(runtime_df, fig_out)

    print("\n" + runtime_df.to_string(index=False))
    print(f"\nSaved:\n  {csv_out}\n  {fig_out}")
    return csv_out, fig_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark XAI runtime on first 50 subset B images.")
    parser.add_argument("--n-images", type=int, default=50)
    parser.add_argument("--n-warmup", type=int, default=5)
    parser.add_argument("--ig-steps", type=int, default=50)
    parser.add_argument("--lime-samples", type=int, default=1000)
    parser.add_argument("--lime-batch-size", type=int, default=100)
    parser.add_argument("--shap-nsamples", type=int, default=50)
    parser.add_argument("--n-bg", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_benchmark_pipeline(
        n_images=args.n_images,
        n_warmup=args.n_warmup,
        ig_steps=args.ig_steps,
        lime_samples=args.lime_samples,
        lime_batch_size=args.lime_batch_size,
        shap_nsamples=args.shap_nsamples,
        n_bg=args.n_bg,
        seed=args.seed,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
