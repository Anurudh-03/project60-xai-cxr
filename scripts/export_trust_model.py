"""Export the best pooled-AUROC error-detection trust model to app/weights/trust_model.json.

Reads Step 5.1 outputs (``error_detection_pooled.csv``, ``risk_coverage.csv``) and
Subset A inputs (``external_predictions.csv.gz``, ``signals_A.csv.gz``,
``calibration.json``, ``subsets/A.csv``), selects the model variant with highest
pooled AUROC, computes the risk-score cutoff corresponding to 80% coverage, fits
the standardisation pipeline + logistic regression on Subset A, and writes all
parameters to ``app/weights/trust_model.json`` for CPU inference in ``app/app.py``.

How to run:
    python scripts/export_trust_model.py
    P60_PROFILE=kaggle python scripts/export_trust_model.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.error_detection import (  # noqa: E402
    MODEL_SPECS,
    _fit_oof_logistic_regression,
    build_error_detection_dataframe,
    build_logistic_pipeline,
)
from src.config import load_paths  # noqa: E402

DEFAULT_TRUST_OUT = REPO_ROOT / "app" / "weights" / "trust_model.json"


def export_trust_model_payload(
    df: pd.DataFrame,
    pooled_df: pd.DataFrame,
    rc_df: pd.DataFrame | None = None,
    coverage_cutoff: float = 0.80,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Select best pooled-AUROC model, compute 80%-coverage cutoff, fit full model."""
    valid_pooled = pooled_df.dropna(subset=["auroc"])
    if valid_pooled.empty:
        raise ValueError("No valid AUROC entries found in error_detection_pooled.csv.")

    best_row = valid_pooled.loc[valid_pooled["auroc"].idxmax()]
    best_model = str(best_row["model"])
    if best_model not in MODEL_SPECS:
        raise KeyError(f"Best model '{best_model}' not found in MODEL_SPECS.")
    feature_cols = list(MODEL_SPECS[best_model])

    oof_probs = _fit_oof_logistic_regression(
        df=df, feature_cols=feature_cols, n_splits=n_splits, seed=seed
    )
    k_kept: int | None = None
    error_rate_at_cov: float | None = None
    if rc_df is not None and not rc_df.empty:
        sub_rc = rc_df[
            (rc_df["model"].astype(str) == best_model)
            & (np.isclose(rc_df["coverage"].astype(float), coverage_cutoff, atol=1e-4))
        ]
        if not sub_rc.empty:
            k_kept = int(sub_rc.iloc[0]["n_kept"])
            error_rate_at_cov = float(sub_rc.iloc[0]["error_rate"])

    n_total = len(oof_probs)
    if k_kept is None:
        k_kept = int(round(coverage_cutoff * n_total))
    k_kept = max(1, min(n_total, k_kept))
    sorted_oof = np.sort(oof_probs)
    risk_threshold = float(sorted_oof[k_kept - 1])
    if error_rate_at_cov is None:
        order = np.argsort(oof_probs, kind="mergesort")
        error_rate_at_cov = float(np.mean(df["error"].to_numpy()[order[:k_kept]]))

    clf = build_logistic_pipeline(feature_cols=feature_cols, seed=seed)
    X_full = df[feature_cols + ["target"]].copy()
    y_full = df["error"].to_numpy(dtype=np.int64)
    clf.fit(X_full, y_full)

    pre = clf.named_steps["pre"]
    num_pipe = pre.named_transformers_["num"]
    cat_enc = pre.named_transformers_["cat"]
    lr = clf.named_steps["lr"]

    imputer = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]

    return {
        "model_name": best_model,
        "best_pooled_auroc": float(best_row["auroc"]),
        "numeric_features": feature_cols,
        "targets": [str(t) for t in cat_enc.categories_[0].tolist()],
        "imputer_medians": [float(v) for v in imputer.statistics_.tolist()],
        "scaler_mean": [float(v) for v in scaler.mean_.tolist()],
        "scaler_scale": [float(v) for v in scaler.scale_.tolist()],
        "coef": [float(v) for v in lr.coef_[0].tolist()],
        "intercept": float(lr.intercept_[0]),
        "coverage_cutoff": float(coverage_cutoff),
        "n_kept_at_cutoff": int(k_kept),
        "n_total": int(n_total),
        "error_rate_at_cutoff": float(error_rate_at_cov),
        "risk_threshold": risk_threshold,
    }


def run_export(
    out_path: str | Path | None = None,
    coverage_cutoff: float = 0.80,
    n_splits: int = 5,
    seed: int = 42,
    profile: str | None = None,
) -> Path:
    """Export trust_model.json from saved Step 5.1 tables and Subset A inputs."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])

    preds_path = results_dir / "preds" / "external_predictions.csv.gz"
    signals_path = results_dir / "signals" / "signals_A.csv.gz"
    calib_path = results_dir / "calibration.json"
    subset_a_path = results_dir / "subsets" / "A.csv"
    pooled_path = results_dir / "tables" / "error_detection_pooled.csv"
    rc_path = results_dir / "tables" / "risk_coverage.csv"

    for p in (preds_path, signals_path, calib_path, subset_a_path, pooled_path, rc_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input not found: {p}")

    preds_df = pd.read_csv(preds_path)
    signals_df = pd.read_csv(signals_path)
    subset_a_df = pd.read_csv(subset_a_path)
    thresholds = json.loads(calib_path.read_text(encoding="utf-8"))["thresholds"]
    pooled_df = pd.read_csv(pooled_path)
    rc_df = pd.read_csv(rc_path)

    df = build_error_detection_dataframe(
        preds_df=preds_df,
        signals_df=signals_df,
        subset_a_df=subset_a_df,
        thresholds=thresholds,
    )
    payload = export_trust_model_payload(
        df=df,
        pooled_df=pooled_df,
        rc_df=rc_df,
        coverage_cutoff=coverage_cutoff,
        n_splits=n_splits,
        seed=seed,
    )

    dest = Path(out_path) if out_path is not None else DEFAULT_TRUST_OUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Exported best model {payload['model_name']} "
        f"(AUROC={payload['best_pooled_auroc']:.4f}, features={payload['numeric_features']}) "
        f"with 80%-coverage risk_threshold={payload['risk_threshold']:.6f} -> {dest}"
    )
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export best error-detection model parameters to app/weights/trust_model.json."
    )
    parser.add_argument("--out", type=str, default=str(DEFAULT_TRUST_OUT))
    parser.add_argument("--coverage-cutoff", type=float, default=0.80)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_export(
        out_path=args.out,
        coverage_cutoff=args.coverage_cutoff,
        n_splits=args.n_splits,
        seed=args.seed,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
