"""Generate publication-ready figures F1-F6 solely from results/tables, results/preds, and overlays.png.

Does NOT recompute any metrics or model outputs. Saves 300-dpi PNGs in ``results/figures/``:
- ``F1_internal_vs_external.png``: Internal (NIH test) vs external (VinBigData) ensemble AUROC with 95% CIs
- ``F2_error_detection.png``: Pooled error-detection AUROC for M0..M7 with 95% CIs
- ``F3_risk_coverage.png``: Risk-coverage curves from ``risk_coverage.csv``
- ``F4_localisation.png``: Pointing-Game hit rate & box energy per target and method with 95% CIs
- ``F5_runtime.png``: Log-scale runtime per image (median & IQR) across XAI methods
- ``F6_overlays.png``: Reuses ``results/figures/overlays.png``

How to run:
    python scripts/make_figures.py
    P60_PROFILE=kaggle python scripts/make_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402

FIG_DPI = 300


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
        }
    )


def make_f1_internal_vs_external(tables_dir: Path, figures_dir: Path) -> Path | None:
    src = tables_dir / "internal_vs_external_auroc.csv"
    if not src.is_file():
        print(f"SKIP F1: missing {src}")
        return None

    df = pd.read_csv(src)
    ens = df[df["model"] == "ensemble"].copy()
    targets = [t for t in SHARED_TARGETS if t in set(ens["target"])]

    nih_vals, nih_lo, nih_hi = [], [], []
    vin_vals, vin_lo, vin_hi = [], [], []
    for t in targets:
        r_nih = ens[(ens["target"] == t) & (ens["dataset"] == "nih_test")].iloc[0]
        r_vin = ens[(ens["target"] == t) & (ens["dataset"] == "vinbigdata")].iloc[0]
        v_n, v_v = float(r_nih["auroc"]), float(r_vin["auroc"])
        nih_vals.append(v_n)
        nih_lo.append(max(0.0, v_n - float(r_nih["ci_low"])))
        nih_hi.append(max(0.0, float(r_nih["ci_high"]) - v_n))
        vin_vals.append(v_v)
        vin_lo.append(max(0.0, v_v - float(r_vin["ci_low"])))
        vin_hi.append(max(0.0, float(r_vin["ci_high"]) - v_v))

    x = np.arange(len(targets), dtype=np.float64)
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(
        x - width / 2,
        nih_vals,
        width=width,
        yerr=[nih_lo, nih_hi],
        capsize=3.5,
        label="NIH ChestX-ray14 Test (Internal)",
        color="#2b6cb0",
        alpha=0.92,
    )
    ax.bar(
        x + width / 2,
        vin_vals,
        width=width,
        yerr=[vin_lo, vin_hi],
        capsize=3.5,
        label="VinBigData (External)",
        color="#dd6b20",
        alpha=0.92,
    )
    ax.set_ylabel("Ensemble AUROC (score, 0-1)")
    ax.set_xlabel("Thoracic Finding Target")
    ax.set_title("F1: Internal vs. External Ensemble AUROC per Finding (95% Bootstrap CI)")
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=25, ha="right")
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()

    out = figures_dir / "F1_internal_vs_external.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_f2_error_detection(tables_dir: Path, figures_dir: Path) -> Path | None:
    src = tables_dir / "error_detection_pooled.csv"
    if not src.is_file():
        print(f"SKIP F2: missing {src}")
        return None

    df = pd.read_csv(src)
    x = np.arange(len(df), dtype=np.float64)
    vals = df["auroc"].to_numpy(dtype=np.float64)
    err_lo = np.maximum(0.0, vals - df["ci_low"].to_numpy(dtype=np.float64))
    err_hi = np.maximum(0.0, df["ci_high"].to_numpy(dtype=np.float64) - vals)
    labels = [f"{r.model}\n({r.features})" for r in df.itertuples(index=False)]
    colors = ["#718096" if r.model == "M0" else "#2f855a" for r in df.itertuples(index=False)]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=4, color=colors, alpha=0.9)
    m0_auc = float(df.loc[df["model"] == "M0", "auroc"].iloc[0])
    ax.axhline(m0_auc, color="#2d3748", linestyle="--", linewidth=1.2, label=f"M0 Baseline ({m0_auc:.3f})")
    ax.set_ylabel("Pooled Error-Detection AUROC (score, 0-1)")
    ax.set_xlabel("Logistic Regression Model Variant (with Target One-Hot)")
    ax.set_title("F2: Pooled Error-Detection AUROC across Models M0-M7 (GroupKFold-5, 95% CI)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    y_min = max(0.45, float(np.nanmin(df["ci_low"])) - 0.05)
    y_max = min(1.03, float(np.nanmax(df["ci_high"])) + 0.04)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()

    out = figures_dir / "F2_error_detection.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_f3_risk_coverage(tables_dir: Path, figures_dir: Path) -> Path | None:
    src = tables_dir / "risk_coverage.csv"
    if not src.is_file():
        print(f"SKIP F3: missing {src}")
        return None

    rc_df = pd.read_csv(src)
    pooled_path = tables_dir / "error_detection_pooled.csv"
    auroc_map: dict[str, float] = {}
    if pooled_path.is_file():
        p_df = pd.read_csv(pooled_path)
        auroc_map = dict(zip(p_df["model"].astype(str), p_df["auroc"].astype(float)))

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for (model_name, model_role, features), grp in rc_df.groupby(
        ["model", "model_role", "features"], sort=False
    ):
        g = grp.sort_values("coverage", ascending=True)
        auc_suffix = (
            f", AUROC={auroc_map[str(model_name)]:.3f}" if str(model_name) in auroc_map else ""
        )
        ax.plot(
            g["coverage"] * 100.0,
            g["error_rate"] * 100.0,
            marker="o",
            linewidth=2.2,
            label=f"{model_name} ({model_role}: {features}{auc_suffix})",
        )

    ax.set_xlabel("Coverage (% lowest predicted-risk rows kept)")
    ax.set_ylabel("Error Rate among Kept Predictions (%)")
    ax.set_title("F3: Selective Prediction Risk-Coverage Curve (Subset A)")
    ax.set_xlim(102.0, 18.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()

    out = figures_dir / "F3_risk_coverage.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_f4_localisation(tables_dir: Path, figures_dir: Path) -> Path | None:
    src = tables_dir / "localisation.csv"
    if not src.is_file():
        print(f"SKIP F4: missing {src}")
        return None

    df = pd.read_csv(src)
    targets = [t for t in SHARED_TARGETS if t in set(df["target"])]
    if "OVERALL" in set(df["target"]):
        targets.append("OVERALL")
    methods = list(dict.fromkeys(df["method"].astype(str).tolist()))

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 8.2), sharex=True)
    x = np.arange(len(targets), dtype=np.float64)
    width = 0.78 / max(1, len(methods))

    for panel_idx, (metric_col, lo_col, hi_col, ylabel, title) in enumerate(
        (
            (
                "hit_rate",
                "hit_ci_low",
                "hit_ci_high",
                "Pointing-Game Hit Rate (proportion, 0-1)",
                "F4: DenseNet-121 Box Localisation per Finding and CAM Method (95% CI)",
            ),
            (
                "box_energy",
                "energy_ci_low",
                "energy_ci_high",
                "Box Energy Ratio (inside box / total, 0-1)",
                "",
            ),
        )
    ):
        ax = axes[panel_idx]
        for m_idx, method in enumerate(methods):
            vals, err_lo, err_hi = [], [], []
            for t in targets:
                sub = df[(df["target"] == t) & (df["method"].astype(str) == method)]
                if sub.empty:
                    vals.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    r = sub.iloc[0]
                    v = float(r[metric_col])
                    vals.append(v)
                    err_lo.append(max(0.0, v - float(r[lo_col])))
                    err_hi.append(max(0.0, float(r[hi_col]) - v))
            offset = (m_idx - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width,
                yerr=[err_lo, err_hi],
                capsize=3,
                label=method,
                alpha=0.9,
            )
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        if title:
            ax.set_title(title)
        if panel_idx == 0:
            ax.legend(loc="upper right", ncol=max(1, len(methods)))

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(targets, rotation=25, ha="right")
    axes[1].set_xlabel("Thoracic Finding Target")
    fig.tight_layout()

    out = figures_dir / "F4_localisation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_f5_runtime(tables_dir: Path, figures_dir: Path) -> Path | None:
    src = tables_dir / "runtime.csv"
    if not src.is_file():
        print(f"SKIP F5: missing {src}")
        return None

    df = pd.read_csv(src).sort_values("median_seconds", ascending=True).reset_index(drop=True)
    y = np.arange(len(df), dtype=np.float64)
    medians = df["median_seconds"].to_numpy(dtype=np.float64)
    err_lo = np.maximum(0.0, medians - df["q25_seconds"].to_numpy(dtype=np.float64))
    err_hi = np.maximum(0.0, df["q75_seconds"].to_numpy(dtype=np.float64) - medians)
    gpu_name = str(df["gpu_name"].iloc[0]) if not df.empty else "Unknown"

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(y, medians, xerr=[err_lo, err_hi], capsize=4, color="#2b6cb0", alpha=0.9)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(df["method"].tolist())
    ax.set_xlabel("Runtime per Image (seconds, log scale)")
    ax.set_ylabel("Explanation Method")
    ax.set_title(
        f"F5: Explanation Runtime per Image (median & IQR, n={int(df['n_images'].iloc[0])}, {gpu_name})"
    )
    ax.grid(True, axis="x", which="both", linestyle="--", alpha=0.4)
    for yi, med in zip(y, medians):
        ax.text(med * 1.15, yi, f"{med:.4f}s", va="center", fontsize=8.5)
    fig.tight_layout()

    out = figures_dir / "F5_runtime.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_f6_overlays(figures_dir: Path) -> Path | None:
    src = figures_dir / "overlays.png"
    if not src.is_file():
        print(f"SKIP F6: missing {src} (run scripts/make_overlay_figure.py first)")
        return None
    out = figures_dir / "F6_overlays.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    print(f"Saved {out} (reused {src.name})")
    return out


def run_make_figures(profile: str | None = None) -> list[Path]:
    """Generate all F1-F6 figures whose source table/file exists."""
    _apply_pub_style()
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        make_f1_internal_vs_external(tables_dir, figures_dir),
        make_f2_error_detection(tables_dir, figures_dir),
        make_f3_risk_coverage(tables_dir, figures_dir),
        make_f4_localisation(tables_dir, figures_dir),
        make_f5_runtime(tables_dir, figures_dir),
        make_f6_overlays(figures_dir),
    ]
    return [p for p in candidates if p is not None]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 300-dpi publication figures F1-F6 from saved tables only."
    )
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()
    run_make_figures(profile=args.profile)


if __name__ == "__main__":
    main()
