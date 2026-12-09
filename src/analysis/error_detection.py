"""Error-detection models (M0-M7) and risk-coverage analysis on Subset A.

Tests whether explanation-reliability signals (stability, agreement, localisation,
discriminativeness) and 3-model ensemble disagreement detect incorrect VinBigData
predictions better than margin/confidence alone.

Inputs (resolved via ``configs/paths.yaml``):
- ``results/preds/external_predictions.csv.gz``
- ``results/signals/signals_A.csv.gz``
- ``results/calibration.json``
- ``results/subsets/A.csv``

Outputs:
- ``results/tables/error_detection_pooled.csv``
- ``results/tables/error_detection_per_target.csv``
- ``results/tables/risk_coverage.csv``
- ``results/figures/risk_coverage.png``

How to run:
    python -m src.analysis.error_detection
    P60_PROFILE=kaggle python -m src.analysis.error_detection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402

SIGNAL_COLS: tuple[str, ...] = (
    "stability",
    "agreement",
    "localisation",
    "discriminativeness",
)

MODEL_SPECS: dict[str, list[str]] = {
    "M0": ["margin"],
    "M1": ["margin", "disagreement"],
    "M2": ["margin", "stability"],
    "M3": ["margin", "agreement"],
    "M4": ["margin", "localisation"],
    "M5": ["margin", "discriminativeness"],
    "M6": ["margin", "stability", "agreement", "localisation", "discriminativeness"],
    "M7": ["margin", "disagreement", "stability", "agreement", "localisation", "discriminativeness"],
}


def build_error_detection_dataframe(
    preds_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    subset_a_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """Restrict predictions & signals to subset A and compute error label and features."""
    a_ids = subset_a_df["image_id"].astype(str).unique().tolist()
    a_set = set(a_ids)

    preds = preds_df.copy()
    preds["image_id"] = preds["image_id"].astype(str)
    preds = preds[preds["image_id"].isin(a_set)].copy()

    sigs = signals_df.copy()
    sigs["image_id"] = sigs["image_id"].astype(str)
    sigs = sigs[sigs["image_id"].isin(a_set)].copy()

    df = preds.merge(
        sigs[["image_id", "target", *SIGNAL_COLS]],
        on=["image_id", "target"],
        how="inner",
        validate="one_to_one",
    )
    if df.empty:
        raise ValueError("Empty table after merging external_predictions, signals_A, and subset A.")

    missing_thresh = sorted(set(df["target"].astype(str)) - set(thresholds.keys()))
    if missing_thresh:
        raise KeyError(f"Thresholds missing for targets: {missing_thresh}")

    thr_arr = df["target"].astype(str).map(thresholds).to_numpy(dtype=np.float64)
    ens_prob = df["ens_prob"].to_numpy(dtype=np.float64)
    y_true = df["label"].to_numpy(dtype=np.int64)

    pred_bin = (ens_prob >= thr_arr).astype(np.int64)
    df["pred"] = pred_bin
    df["error"] = (pred_bin != y_true).astype(np.int64)
    df["margin"] = np.abs(ens_prob - thr_arr)

    prob_cols = ["p_densenet", "p_swin", "p_effnet"]
    df["disagreement"] = np.std(df[prob_cols].to_numpy(dtype=np.float64), axis=1)
    return df.reset_index(drop=True)


def build_logistic_pipeline(feature_cols: list[str], seed: int = 42) -> Pipeline:
    """Construct the fold-level imputation + scaling + target one-hot + logistic pipeline."""
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_cols,
            ),
            (
                "cat",
                OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                ["target"],
            ),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            (
                "lr",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def _fit_oof_logistic_regression(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Compute out-of-fold predicted error probabilities with GroupKFold(5) by image_id."""
    y = df["error"].to_numpy(dtype=np.int64)
    groups = df["image_id"].astype(str).to_numpy()
    n_unique_groups = len(np.unique(groups))
    splits = min(n_splits, n_unique_groups)
    if splits < 2:
        raise ValueError(f"Need at least 2 distinct image_ids for GroupKFold, got {n_unique_groups}.")

    X = df[feature_cols + ["target"]].copy()
    oof_probs = np.full(len(df), np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=splits)

    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        y_train = y[train_idx]
        if len(np.unique(y_train)) < 2:
            oof_probs[test_idx] = float(y_train[0])
            continue

        clf = build_logistic_pipeline(feature_cols=feature_cols, seed=seed)
        clf.fit(X.iloc[train_idx], y_train)
        oof_probs[test_idx] = clf.predict_proba(X.iloc[test_idx])[:, 1]

    return oof_probs


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware binary AUROC via Mann-Whitney U (matches sklearn roc_auc_score)."""
    n_pos = int(np.sum(y_true))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    pos_rank_sum = float(np.sum(ranks[y_true == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _paired_image_bootstrap_cis(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    groups: np.ndarray,
    baseline_model: str = "M0",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point AUROC, paired diff vs M0, and 95% image-bootstrap CIs."""
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    group_indices = [np.flatnonzero(inverse == g) for g in range(len(unique_groups))]
    n_groups = len(unique_groups)

    rng = np.random.default_rng(seed)
    boot_indices = [
        np.concatenate([group_indices[g] for g in rng.integers(0, n_groups, size=n_groups)])
        for _ in range(n_boot)
    ]

    p_base = preds_by_model[baseline_model]
    stats: dict[str, dict[str, float]] = {}

    # Evaluate baseline replicates once so paired differences share exact bootstrap draws.
    base_reps = np.array([_safe_auroc(y_true[idx], p_base[idx]) for idx in boot_indices], dtype=np.float64)

    for model_name, p_model in preds_by_model.items():
        auc_point = _safe_auroc(y_true, p_model)
        base_point = _safe_auroc(y_true, p_base)
        diff_point = 0.0 if model_name == baseline_model else auc_point - base_point

        model_reps = np.array(
            [_safe_auroc(y_true[idx], p_model[idx]) for idx in boot_indices], dtype=np.float64
        )
        valid_m = model_reps[~np.isnan(model_reps)]
        if len(valid_m) > 0:
            ci_low, ci_high = np.percentile(valid_m, [2.5, 97.5])
        else:
            ci_low, ci_high = float("nan"), float("nan")

        if model_name == baseline_model:
            diff_ci_low, diff_ci_high = 0.0, 0.0
        else:
            diff_reps = model_reps - base_reps
            valid_d = diff_reps[~np.isnan(diff_reps)]
            if len(valid_d) > 0:
                diff_ci_low, diff_ci_high = np.percentile(valid_d, [2.5, 97.5])
            else:
                diff_ci_low, diff_ci_high = float("nan"), float("nan")

        stats[model_name] = {
            "auroc": float(auc_point),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "diff_vs_m0": float(diff_point),
            "diff_ci_low": float(diff_ci_low),
            "diff_ci_high": float(diff_ci_high),
        }

    return stats


def compute_risk_coverage(
    y_error: np.ndarray,
    oof_probs: np.ndarray,
    model_name: str,
    model_role: str,
    features: str,
    coverages: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sort rows by predicted error probability ascending and compute error rate over coverage."""
    if coverages is None:
        coverages = np.linspace(1.0, 0.20, 17)
    n_total = len(y_error)
    order = np.argsort(oof_probs, kind="mergesort")
    sorted_err = y_error[order]

    rows: list[dict[str, Any]] = []
    for cov in coverages:
        k = max(1, min(n_total, int(round(float(cov) * n_total))))
        err_rate = float(np.mean(sorted_err[:k]))
        rows.append(
            {
                "model": model_name,
                "model_role": model_role,
                "features": features,
                "coverage": round(float(cov), 4),
                "n_kept": int(k),
                "n_total": int(n_total),
                "error_rate": err_rate,
            }
        )
    return pd.DataFrame(rows)


def plot_risk_coverage(
    rc_df: pd.DataFrame,
    auroc_map: dict[str, float],
    out_path: Path,
) -> Path:
    """Plot risk-coverage curves for M0 and the best pooled-AUROC model."""
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for (model_name, model_role, features), grp in rc_df.groupby(
        ["model", "model_role", "features"], sort=False
    ):
        g = grp.sort_values("coverage", ascending=True)
        auc = auroc_map.get(str(model_name), float("nan"))
        role_tag = "baseline" if model_role == "baseline" else "best"
        ax.plot(
            g["coverage"] * 100.0,
            g["error_rate"] * 100.0,
            marker="o",
            linewidth=2.0,
            label=f"{model_name} ({role_tag}: {features}, AUROC={auc:.3f})",
        )

    ax.set_xlabel("Coverage (% lowest-risk predictions kept)")
    ax.set_ylabel("Error Rate among Kept Predictions (%)")
    ax.set_title("Selective Prediction Risk-Coverage Curve (Subset A)")
    ax.set_xlim(102.0, 18.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_error_detection(
    df: pd.DataFrame,
    n_splits: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Fit M0-M7 via GroupKFold(5), compute pooled & per-target CIs, and risk-coverage."""
    oof_by_model: dict[str, np.ndarray] = {}
    for model_name, cols in MODEL_SPECS.items():
        oof_by_model[model_name] = _fit_oof_logistic_regression(
            df, feature_cols=cols, n_splits=n_splits, seed=seed
        )

    y_err = df["error"].to_numpy(dtype=np.int64)
    groups = df["image_id"].astype(str).to_numpy()
    n_rows = len(df)
    n_errors = int(y_err.sum())
    n_images = int(len(np.unique(groups)))

    pooled_stats = _paired_image_bootstrap_cis(
        y_true=y_err,
        preds_by_model=oof_by_model,
        groups=groups,
        baseline_model="M0",
        n_boot=n_boot,
        seed=seed,
    )

    pooled_rows: list[dict[str, Any]] = []
    for model_name, cols in MODEL_SPECS.items():
        s = pooled_stats[model_name]
        pooled_rows.append(
            {
                "model": model_name,
                "features": "+".join(cols),
                **s,
                "n_rows": n_rows,
                "n_errors": n_errors,
                "n_images": n_images,
            }
        )
    pooled_df = pd.DataFrame(pooled_rows)

    per_target_rows: list[dict[str, Any]] = []
    for target in df["target"].drop_duplicates().tolist():
        mask = (df["target"] == target).to_numpy()
        yt_sub = y_err[mask]
        grp_sub = groups[mask]
        preds_sub = {m: p[mask] for m, p in oof_by_model.items()}
        t_stats = _paired_image_bootstrap_cis(
            y_true=yt_sub,
            preds_by_model=preds_sub,
            groups=grp_sub,
            baseline_model="M0",
            n_boot=n_boot,
            seed=seed,
        )
        t_n_rows = int(len(yt_sub))
        t_n_err = int(yt_sub.sum())
        t_n_imgs = int(len(np.unique(grp_sub)))
        for model_name, cols in MODEL_SPECS.items():
            per_target_rows.append(
                {
                    "target": str(target),
                    "model": model_name,
                    "features": "+".join(cols),
                    **t_stats[model_name],
                    "n_rows": t_n_rows,
                    "n_errors": t_n_err,
                    "n_images": t_n_imgs,
                }
            )
    per_target_df = pd.DataFrame(per_target_rows)

    valid_pooled = pooled_df.dropna(subset=["auroc"])
    best_model = (
        str(valid_pooled.loc[valid_pooled["auroc"].idxmax(), "model"])
        if not valid_pooled.empty
        else "M0"
    )

    rc_parts = [
        compute_risk_coverage(
            y_error=y_err,
            oof_probs=oof_by_model["M0"],
            model_name="M0",
            model_role="baseline",
            features="+".join(MODEL_SPECS["M0"]),
        )
    ]
    if best_model != "M0":
        rc_parts.append(
            compute_risk_coverage(
                y_error=y_err,
                oof_probs=oof_by_model[best_model],
                model_name=best_model,
                model_role="best",
                features="+".join(MODEL_SPECS[best_model]),
            )
        )
    rc_df = pd.concat(rc_parts, ignore_index=True)
    return pooled_df, per_target_df, rc_df, best_model


def format_pooled_summary_table(pooled_df: pd.DataFrame) -> str:
    """Format compact CLI summary table for pooled AUROC and difference vs M0."""
    display_rows = []
    for r in pooled_df.itertuples(index=False):
        diff_str = (
            "0.0000 (ref)"
            if r.model == "M0"
            else f"{r.diff_vs_m0:+.4f} [{r.diff_ci_low:+.4f}, {r.diff_ci_high:+.4f}]"
        )
        display_rows.append(
            {
                "model": r.model,
                "features": r.features,
                "pooled_AUROC": f"{r.auroc:.4f}",
                "95%_CI": f"[{r.ci_low:.4f}, {r.ci_high:.4f}]",
                "diff_vs_M0_CI": diff_str,
            }
        )
    return pd.DataFrame(display_rows).to_string(index=False)


def run_pipeline(
    n_splits: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
    profile: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Run full error-detection evaluation from results/ files and save outputs."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])

    preds_path = results_dir / "preds" / "external_predictions.csv.gz"
    signals_path = results_dir / "signals" / "signals_A.csv.gz"
    calib_path = results_dir / "calibration.json"
    subset_a_path = results_dir / "subsets" / "A.csv"

    for p in (preds_path, signals_path, calib_path, subset_a_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input file not found: {p}")

    preds_df = pd.read_csv(preds_path)
    signals_df = pd.read_csv(signals_path)
    subset_a_df = pd.read_csv(subset_a_path)
    thresholds = json.loads(calib_path.read_text(encoding="utf-8"))["thresholds"]

    df = build_error_detection_dataframe(
        preds_df=preds_df,
        signals_df=signals_df,
        subset_a_df=subset_a_df,
        thresholds=thresholds,
    )
    for col in SIGNAL_COLS:
        n_na = int(df[col].isna().sum())
        if n_na > 0:
            print(f"Note: {n_na} NaN rows in '{col}' will be median-imputed inside CV folds.")

    pooled_df, per_target_df, rc_df, best_model = run_error_detection(
        df=df,
        n_splits=n_splits,
        n_boot=n_boot,
        seed=seed,
    )

    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pooled_out = tables_dir / "error_detection_pooled.csv"
    per_target_out = tables_dir / "error_detection_per_target.csv"
    rc_out = tables_dir / "risk_coverage.csv"
    fig_out = figures_dir / "risk_coverage.png"

    pooled_df.to_csv(pooled_out, index=False)
    per_target_df.to_csv(per_target_out, index=False)
    rc_df.to_csv(rc_out, index=False)

    auroc_map = dict(zip(pooled_df["model"], pooled_df["auroc"]))
    plot_risk_coverage(rc_df, auroc_map=auroc_map, out_path=fig_out)

    print(
        f"Evaluated {len(df)} rows across {df['image_id'].nunique()} images "
        f"({int(df['error'].sum())} errors, GroupKFold={n_splits}, best={best_model})."
    )
    print(format_pooled_summary_table(pooled_df))
    print(f"\nSaved:\n  {pooled_out}\n  {per_target_out}\n  {rc_out}\n  {fig_out}")
    return pooled_out, per_target_out, rc_out, fig_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate error-detection models M0-M7 on Subset A with GroupKFold(5)."
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_pipeline(
        n_splits=args.n_splits,
        n_boot=args.n_boot,
        seed=args.seed,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
