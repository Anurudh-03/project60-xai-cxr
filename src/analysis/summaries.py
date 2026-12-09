"""Build summary tables from Subset A signals, Swin comparison, and Subset B LIME/SHAP.

Reads:
- ``results/signals/signals_A.csv.gz``
- ``results/signals/signals_A_swin.csv.gz``
- ``results/signals/lime_shap_B.csv.gz``

Writes:
- ``results/tables/agreement_summary.csv``
- ``results/tables/arch_comparison.csv``
- ``results/tables/lime_shap_agreement.csv``

How to run:
    python -m src.analysis.summaries
    P60_PROFILE=kaggle python -m src.analysis.summaries
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402

SIGNAL_COLS: tuple[str, ...] = (
    "stability",
    "agreement",
    "localisation",
    "discriminativeness",
)


def _summarize_signals_df(df: pd.DataFrame, model_name: str | None = None) -> pd.DataFrame:
    """Compute per-target and OVERALL NaN-aware mean/std for each signal."""
    rows: list[dict[str, Any]] = []
    targets = [t for t in SHARED_TARGETS if t in set(df["target"])]

    def _row_stats(sub: pd.DataFrame, target_label: str) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        if model_name is not None:
            entry["model"] = model_name
        entry["target"] = target_label
        entry["n_images"] = int(sub["image_id"].nunique())
        entry["n_rows"] = int(len(sub))
        for sig in SIGNAL_COLS:
            vals = sub[sig].dropna()
            entry[f"{sig}_mean"] = float(vals.mean()) if not vals.empty else float("nan")
            entry[f"{sig}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
            entry[f"{sig}_n_valid"] = int(len(vals))
        return entry

    for target in targets:
        sub = df[df["target"] == target]
        rows.append(_row_stats(sub, target_label=target))
    rows.append(_row_stats(df, target_label="OVERALL"))
    return pd.DataFrame(rows)


def compute_summary_tables(
    signals_dn: pd.DataFrame,
    signals_swin: pd.DataFrame | None = None,
    lime_shap_b: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Compute agreement_summary, arch_comparison, and lime_shap_agreement DataFrames."""
    agreement_summary = _summarize_signals_df(signals_dn)

    arch_comparison: pd.DataFrame | None = None
    if signals_swin is not None and not signals_swin.empty:
        dn = signals_dn.copy()
        sw = signals_swin.copy()
        dn["image_id"] = dn["image_id"].astype(str)
        sw["image_id"] = sw["image_id"].astype(str)

        shared_ids = sorted(set(dn["image_id"]) & set(sw["image_id"]))
        if not shared_ids:
            raise ValueError("No shared image_ids between signals_A.csv.gz and signals_A_swin.csv.gz.")

        dn_shared = dn[dn["image_id"].isin(shared_ids)]
        sw_shared = sw[sw["image_id"].isin(shared_ids)]
        arch_comparison = pd.concat(
            [
                _summarize_signals_df(dn_shared, model_name="densenet121"),
                _summarize_signals_df(sw_shared, model_name="swin_tiny"),
            ],
            ignore_index=True,
        )

    lime_shap_agreement: pd.DataFrame | None = None
    if lime_shap_b is not None and not lime_shap_b.empty:
        pairs = (
            ("LIME vs Grad-CAM++", "spearman_lime_gc", "iou_lime_gc"),
            ("SHAP vs Grad-CAM++", "spearman_shap_gc", "iou_shap_gc"),
            ("LIME vs SHAP", "spearman_lime_shap", "iou_lime_shap"),
        )
        ls_rows: list[dict[str, Any]] = []
        for pair_label, sp_col, iou_col in pairs:
            sp_vals = lime_shap_b[sp_col].dropna()
            iou_vals = lime_shap_b[iou_col].dropna()
            ls_rows.append(
                {
                    "pair": pair_label,
                    "n_images": int(len(lime_shap_b)),
                    "spearman_mean": float(sp_vals.mean()) if not sp_vals.empty else float("nan"),
                    "spearman_std": float(sp_vals.std(ddof=1)) if len(sp_vals) > 1 else float("nan"),
                    "spearman_median": float(sp_vals.median()) if not sp_vals.empty else float("nan"),
                    "spearman_n_valid": int(len(sp_vals)),
                    "iou_mean": float(iou_vals.mean()) if not iou_vals.empty else float("nan"),
                    "iou_std": float(iou_vals.std(ddof=1)) if len(iou_vals) > 1 else float("nan"),
                    "iou_median": float(iou_vals.median()) if not iou_vals.empty else float("nan"),
                    "iou_n_valid": int(len(iou_vals)),
                }
            )
        lime_shap_agreement = pd.DataFrame(ls_rows)

    return agreement_summary, arch_comparison, lime_shap_agreement


def run_summaries_pipeline(profile: str | None = None) -> dict[str, Path]:
    """Read signal CSVs from results/signals and write summary CSVs under results/tables."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    signals_dir = results_dir / "signals"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    dn_path = signals_dir / "signals_A.csv.gz"
    swin_path = signals_dir / "signals_A_swin.csv.gz"
    ls_path = signals_dir / "lime_shap_B.csv.gz"

    if not dn_path.is_file():
        raise FileNotFoundError(f"Missing {dn_path}. Run `python -m src.signals.run_signals` first.")

    signals_dn = pd.read_csv(dn_path)
    signals_swin = pd.read_csv(swin_path) if swin_path.is_file() else None
    if signals_swin is None:
        print(f"Note: {swin_path} not found; skipping arch_comparison.csv.")
    lime_shap_b = pd.read_csv(ls_path) if ls_path.is_file() else None
    if lime_shap_b is None:
        print(f"Note: {ls_path} not found; skipping lime_shap_agreement.csv.")

    agreement_df, arch_df, ls_df = compute_summary_tables(
        signals_dn=signals_dn,
        signals_swin=signals_swin,
        lime_shap_b=lime_shap_b,
    )

    saved: dict[str, Path] = {}
    ag_out = tables_dir / "agreement_summary.csv"
    agreement_df.to_csv(ag_out, index=False)
    saved["agreement_summary"] = ag_out
    print(f"Saved {ag_out}\n" + agreement_df.to_string(index=False))

    if arch_df is not None:
        arch_out = tables_dir / "arch_comparison.csv"
        arch_df.to_csv(arch_out, index=False)
        saved["arch_comparison"] = arch_out
        print(f"\nSaved {arch_out}\n" + arch_df[arch_df["target"] == "OVERALL"].to_string(index=False))

    if ls_df is not None:
        ls_out = tables_dir / "lime_shap_agreement.csv"
        ls_df.to_csv(ls_out, index=False)
        saved["lime_shap_agreement"] = ls_out
        print(f"\nSaved {ls_out}\n" + ls_df.to_string(index=False))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build agreement, architecture comparison, and LIME/SHAP summary tables."
    )
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()
    run_summaries_pipeline(profile=args.profile)


if __name__ == "__main__":
    main()
