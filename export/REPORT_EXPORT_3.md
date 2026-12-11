# Project 60 — Report Export 3

Strictly grounded on files present under `E:\mdpux\project60-xai-cxr\` and code read directly from disk.

---

## Part A. File Discovery & Exported Figures

### 1. Recursive Search Results (`E:\mdpux\project60-xai-cxr`)

| pattern | full_path | size_bytes | modified |
| --- | --- | --- | --- |
| localisation*.csv | MISSING | N/A | N/A |
| runtime*.csv | MISSING | N/A | N/A |
| benchmark*.csv | MISSING | N/A | N/A |
| agreement_summary*.csv | MISSING | N/A | N/A |
| overlays.png | E:\mdpux\project60-xai-cxr\export\figures\overlays.png | 678819 | 2026-12-09 03:36:04 |
| overlays.png | E:\mdpux\project60-xai-cxr\signal\results\figures\overlays.png | 678819 | 2026-12-09 03:36:04 |
| lime_shap_overlays.png | E:\mdpux\project60-xai-cxr\export\figures\lime_shap_overlays.png | 5072096 | 2026-12-09 09:14:59 |
| risk_coverage.png | E:\mdpux\project60-xai-cxr\analysis\results\figures\risk_coverage.png | 134224 | 2026-12-09 03:31:48 |
| risk_coverage.png | E:\mdpux\project60-xai-cxr\export\figures\risk_coverage.png | 134224 | 2026-12-09 03:31:48 |
| vin_boxes_224.json | MISSING | N/A | N/A |
| metrics.csv | MISSING | N/A | N/A |
| *.log | MISSING | N/A | N/A |

Why missing entries are `MISSING`:
- `localisation*.csv`, `vin_boxes_224.json`: `vin_boxes_224.json` was not generated or included in the downloaded Kaggle folders (`data/` and `work/` do not exist on this laptop).
- `runtime*.csv`, `benchmark*.csv`: `scripts/benchmark_runtime.py` exists (`scripts/benchmark_runtime.py`), but was not run on Kaggle and cannot run locally (no GPU and no `vin_224.npy` / `nih_224.npy`).
- `agreement_summary*.csv`: `src/analysis/summaries.py` exists, but was not run into a saved `agreement_summary*.csv` on disk (a summary table `signal_summary.csv` exists in root).
- `metrics.csv`, `*.log`: neither training epoch logs nor stdout `.log` files were included in the downloaded Kaggle folders (`signal/`, `lime and shap/`, `Swin/`, `analysis/`, `evalution/`).

### 2. All `.png` Files Found & Copied into `export/figures/`

| full_path | size_bytes | modified |
| --- | --- | --- |
| E:\mdpux\project60-xai-cxr\analysis\results\figures\risk_coverage.png | 134224 | 2026-12-09 03:31:48 |
| E:\mdpux\project60-xai-cxr\export\figures\lime_shap_overlays.png | 5072096 | 2026-12-09 09:14:59 |
| E:\mdpux\project60-xai-cxr\export\figures\overlays.png | 678819 | 2026-12-09 03:36:04 |
| E:\mdpux\project60-xai-cxr\export\figures\risk_coverage.png | 134224 | 2026-12-09 03:31:48 |
| E:\mdpux\project60-xai-cxr\signal\results\figures\overlays.png | 678819 | 2026-12-09 03:36:04 |

**Figures in `export/figures/`:**

- `E:\mdpux\project60-xai-cxr\export\figures\lime_shap_overlays.png` (`5072096` bytes)
- `E:\mdpux\project60-xai-cxr\export\figures\overlays.png` (`678819` bytes)
- `E:\mdpux\project60-xai-cxr\export\figures\risk_coverage.png` (`134224` bytes)

---

## Part B. Error-Detection Code Facts (`src/analysis/error_detection.py`)

- **Model & Preprocessing (`build_logistic_pipeline`):** `sklearn.linear_model.LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)` (`seed=42` by default, default L2 penalty and `lbfgs` solver) inside a `sklearn.pipeline.Pipeline`. Continuous features pass through `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])` fitted strictly inside each training fold; `target` passes through `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` (unscaled 0/1) in **all** models `M0`–`M7`.
- **CV Scheme (`_fit_oof_logistic_regression`):** `sklearn.model_selection.GroupKFold(n_splits=min(5, n_unique_groups))` (`n_splits=5` default), grouped by `groups = df["image_id"].astype(str).to_numpy()`. **No shuffling** is performed (standard deterministic `GroupKFold`).
- **Bootstrap Resamples & Seed (`_paired_image_bootstrap_cis`):** `n_boot = 1000`, `seed = 42` (`np.random.default_rng(42)`). Each replicate resamples `n_groups` unique `image_id`s with replacement (`rng.integers(0, n_groups, size=n_groups)`) and concatenates all rows for those sampled images.
- **95% CI of `diff_vs_m0`:** Uses **paired image-level bootstrap** over one shared `boot_indices` list of `1,000` image draws. For every replicate, `_safe_auroc` (tie-aware Mann-Whitney U via `scipy.stats.rankdata`) is evaluated on the exact same resampled rows for `M0` (`base_reps`) and `Mk` (`model_reps`). Differences `diff_reps = model_reps - base_reps` are computed, NaNs are removed (`diff_reps[~np.isnan(diff_reps)]`), and `[diff_ci_low, diff_ci_high] = np.percentile(valid_d, [2.5, 97.5])`.
- **Exact Definitions of `margin` and `disagreement` (`build_error_detection_dataframe`):**
  - `thr_arr = df["target"].astype(str).map(thresholds).to_numpy(dtype=np.float64)` (from `calibration.json["thresholds"]`)
  - `pred_bin = (ens_prob >= thr_arr).astype(np.int64)`
  - `error = (pred_bin != y_true).astype(np.int64)`
  - `margin = np.abs(ens_prob - thr_arr)` (`|ens_prob - threshold[target]|`)
  - `disagreement = np.std(df[["p_densenet", "p_swin", "p_effnet"]].to_numpy(dtype=np.float64), axis=1)` (population SD `ddof=0` across the 3 calibrated model probabilities).

### Full Source: `src/analysis/error_detection.py`

```python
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
```

---

## Part C. Localisation and Runtime Execution Status

1. **Localisation (`src/analysis/localisation.py`):**
   - **Status:** **MISSING** (`results/tables/localisation.csv` could not be generated).
   - **Check:** `src/analysis/localisation.py` exists and `signal/results/signals/signals_A.csv.gz` exists, but **`vin_boxes_224.json` and `vin_224.npy` are MISSING** from disk (`data/` and `work/` do not exist on this CPU laptop), so Step 4's precondition (`vin_boxes_224.json` exists) is false (`localisation.py` stops cleanly with `SystemExit(1)` if run without `vin_boxes_224.json`).
2. **Runtime Benchmark (`scripts/benchmark_runtime.py`):**
   - **Status:** **MISSING** (`results/tables/runtime.csv` could not be generated).
   - **Check:** `scripts/benchmark_runtime.py` exists (`50` images, batch size `1`, GPU CUDA timing with `5` ignored warmups for Grad-CAM++, HiResCAM, LayerCAM, Integrated Gradients, LIME, SHAP), **`vin_224.npy`, `vin_index.csv`, `nih_224.npy`, and `nih_index.csv` are MISSING** on this machine, and no CUDA GPU is available (`CUDA: False`, CPU-only PyTorch). Running this benchmark requires the preprocessed `.npy`/`.csv` datasets and GPU on Kaggle.

---

## Part D. Existing Result CSVs Rendered as Markdown Tables

### `signal_summary.csv`

| target | n_rows | n_images | stability_mean | stability_std | stability_min | stability_max | stability_nan | agreement_mean | agreement_std | agreement_min | agreement_max | agreement_nan | localisation_mean | localisation_std | localisation_min | localisation_max | localisation_nan | discriminativeness_mean | discriminativeness_std | discriminativeness_min | discriminativeness_max | discriminativeness_nan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | 3000 | 3000 | 0.988906 | 0.00663 | 0.888115 | 0.997996 | 0 | 0.300953 | 0.271052 | -0.138898 | 0.997869 | 0 | 0.507533 | 0.074976 | 0.194709 | 0.743587 | 0 | 0.055676 | 0.024643 | 0.012106 | 0.295178 | 0 |
| Cardiomegaly | 3000 | 3000 | 0.991851 | 0.005351 | 0.919143 | 0.998958 | 0 | 0.177269 | 0.264469 | -0.172033 | 0.994886 | 0 | 0.599003 | 0.085186 | 0.22284 | 0.868363 | 0 | 0.051779 | 0.021686 | 0.011915 | 0.184695 | 0 |
| Consolidation | 3000 | 3000 | 0.991014 | 0.006302 | 0.848623 | 0.998359 | 0 | 0.205292 | 0.279289 | -0.161665 | 0.998353 | 0 | 0.485543 | 0.067697 | 0.239144 | 0.754571 | 0 | 0.037937 | 0.01457 | 0.008854 | 0.170479 | 0 |
| Infiltration | 3000 | 3000 | 0.99301 | 0.004158 | 0.939989 | 0.998739 | 0 | 0.284035 | 0.172364 | -0.127208 | 0.99749 | 0 | 0.485712 | 0.061785 | 0.230771 | 0.720451 | 0 | 0.036846 | 0.016449 | 0.008854 | 0.215455 | 0 |
| Nodule/Mass | 3000 | 3000 | 0.990362 | 0.007286 | 0.780512 | 0.998773 | 0 | 0.408272 | 0.311786 | -0.102274 | 0.998563 | 0 | 0.482256 | 0.082747 | 0.198962 | 0.783752 | 0 | 0.043062 | 0.017361 | 0.010565 | 0.170479 | 0 |
| Pleural effusion | 3000 | 3000 | 0.989635 | 0.006294 | 0.920923 | 0.99834 | 0 | 0.293443 | 0.257558 | -0.094144 | 0.997193 | 0 | 0.493715 | 0.08249 | 0.175501 | 0.782452 | 0 | 0.046728 | 0.020974 | 0.009849 | 0.215455 | 0 |
| Pleural thickening | 3000 | 3000 | 0.990416 | 0.0066 | 0.883547 | 0.998753 | 0 | 0.249628 | 0.310494 | -0.166853 | 0.995827 | 0 | 0.545454 | 0.078068 | 0.195408 | 0.779227 | 0 | 0.044592 | 0.017076 | 0.01072 | 0.173196 | 0 |
| Pneumothorax | 3000 | 3000 | 0.988091 | 0.008533 | 0.891455 | 0.998112 | 0 | 0.173621 | 0.224836 | -0.164672 | 0.997318 | 0 | 0.570469 | 0.068365 | 0.225348 | 0.794279 | 0 | 0.043788 | 0.019139 | 0.0095 | 0.182345 | 0 |
| Pulmonary fibrosis | 3000 | 3000 | 0.992072 | 0.004791 | 0.888131 | 0.998338 | 0 | 0.328526 | 0.326203 | -0.065828 | 0.998105 | 0 | 0.594292 | 0.062534 | 0.266386 | 0.795451 | 0 | 0.046543 | 0.022218 | 0.01072 | 0.172188 | 0 |
| All | 27000 | 3000 | 0.990595 | 0.00651 | 0.780512 | 0.998958 | 0 | 0.269004 | 0.281775 | -0.172033 | 0.998563 | 0 | 0.529331 | 0.087178 | 0.175501 | 0.868363 | 0 | 0.045217 | 0.020382 | 0.008854 | 0.295178 | 0 |

### `analysis/results/tables/error_detection_pooled.csv`

| model | features | auroc | ci_low | ci_high | diff_vs_m0 | diff_ci_low | diff_ci_high | n_rows | n_errors | n_images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | margin | 0.6913 | 0.6845 | 0.6987 | 0.0000 | 0.0000 | 0.0000 | 27000 | 6305 | 3000 |
| M1 | margin+disagreement | 0.8441 | 0.8386 | 0.8503 | 0.1528 | 0.1462 | 0.1593 | 27000 | 6305 | 3000 |
| M2 | margin+stability | 0.6922 | 0.6851 | 0.6996 | 0.0009 | -0.0002 | 0.0019 | 27000 | 6305 | 3000 |
| M3 | margin+agreement | 0.7081 | 0.7017 | 0.7152 | 0.0168 | 0.0138 | 0.0201 | 27000 | 6305 | 3000 |
| M4 | margin+localisation | 0.7554 | 0.7479 | 0.7638 | 0.0641 | 0.0567 | 0.0719 | 27000 | 6305 | 3000 |
| M5 | margin+discriminativeness | 0.6965 | 0.6893 | 0.7035 | 0.0051 | 0.0029 | 0.0073 | 27000 | 6305 | 3000 |
| M6 | margin+stability+agreement+localisation+discriminativeness | 0.7633 | 0.7564 | 0.7713 | 0.0720 | 0.0645 | 0.0796 | 27000 | 6305 | 3000 |
| M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8532 | 0.8476 | 0.8590 | 0.1618 | 0.1545 | 0.1690 | 27000 | 6305 | 3000 |

### `analysis/results/tables/error_detection_per_target.csv`

| target | model | features | auroc | ci_low | ci_high | diff_vs_m0 | diff_ci_low | diff_ci_high | n_rows | n_errors | n_images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | M0 | margin | 0.4285 | 0.3861 | 0.4726 | 0.0000 | 0.0000 | 0.0000 | 3000 | 354 | 3000 |
| Atelectasis | M1 | margin+disagreement | 0.9107 | 0.8938 | 0.9268 | 0.4822 | 0.4360 | 0.5278 | 3000 | 354 | 3000 |
| Atelectasis | M2 | margin+stability | 0.4678 | 0.4277 | 0.5112 | 0.0393 | 0.0267 | 0.0512 | 3000 | 354 | 3000 |
| Atelectasis | M3 | margin+agreement | 0.7119 | 0.6833 | 0.7395 | 0.2834 | 0.2411 | 0.3248 | 3000 | 354 | 3000 |
| Atelectasis | M4 | margin+localisation | 0.7776 | 0.7532 | 0.8019 | 0.3490 | 0.3020 | 0.3950 | 3000 | 354 | 3000 |
| Atelectasis | M5 | margin+discriminativeness | 0.6157 | 0.5789 | 0.6513 | 0.1872 | 0.1551 | 0.2201 | 3000 | 354 | 3000 |
| Atelectasis | M6 | margin+stability+agreement+localisation+discriminativeness | 0.8135 | 0.7933 | 0.8360 | 0.3850 | 0.3386 | 0.4288 | 3000 | 354 | 3000 |
| Atelectasis | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9247 | 0.9100 | 0.9382 | 0.4962 | 0.4497 | 0.5411 | 3000 | 354 | 3000 |
| Cardiomegaly | M0 | margin | 0.5429 | 0.5169 | 0.5706 | 0.0000 | 0.0000 | 0.0000 | 3000 | 647 | 3000 |
| Cardiomegaly | M1 | margin+disagreement | 0.8174 | 0.8006 | 0.8358 | 0.2745 | 0.2469 | 0.3007 | 3000 | 647 | 3000 |
| Cardiomegaly | M2 | margin+stability | 0.5630 | 0.5353 | 0.5902 | 0.0200 | 0.0007 | 0.0380 | 3000 | 647 | 3000 |
| Cardiomegaly | M3 | margin+agreement | 0.6660 | 0.6425 | 0.6900 | 0.1230 | 0.0960 | 0.1508 | 3000 | 647 | 3000 |
| Cardiomegaly | M4 | margin+localisation | 0.6678 | 0.6427 | 0.6919 | 0.1249 | 0.0946 | 0.1525 | 3000 | 647 | 3000 |
| Cardiomegaly | M5 | margin+discriminativeness | 0.3915 | 0.3665 | 0.4175 | -0.1515 | -0.1865 | -0.1198 | 3000 | 647 | 3000 |
| Cardiomegaly | M6 | margin+stability+agreement+localisation+discriminativeness | 0.6587 | 0.6342 | 0.6821 | 0.1157 | 0.0849 | 0.1452 | 3000 | 647 | 3000 |
| Cardiomegaly | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.7490 | 0.7274 | 0.7706 | 0.2060 | 0.1787 | 0.2315 | 3000 | 647 | 3000 |
| Consolidation | M0 | margin | 0.5106 | 0.4654 | 0.5551 | 0.0000 | 0.0000 | 0.0000 | 3000 | 323 | 3000 |
| Consolidation | M1 | margin+disagreement | 0.9296 | 0.9124 | 0.9438 | 0.4190 | 0.3710 | 0.4673 | 3000 | 323 | 3000 |
| Consolidation | M2 | margin+stability | 0.5637 | 0.5238 | 0.6051 | 0.0531 | 0.0300 | 0.0751 | 3000 | 323 | 3000 |
| Consolidation | M3 | margin+agreement | 0.6427 | 0.6122 | 0.6749 | 0.1321 | 0.0849 | 0.1785 | 3000 | 323 | 3000 |
| Consolidation | M4 | margin+localisation | 0.7710 | 0.7419 | 0.8007 | 0.2603 | 0.2101 | 0.3098 | 3000 | 323 | 3000 |
| Consolidation | M5 | margin+discriminativeness | 0.7136 | 0.6791 | 0.7466 | 0.2029 | 0.1625 | 0.2414 | 3000 | 323 | 3000 |
| Consolidation | M6 | margin+stability+agreement+localisation+discriminativeness | 0.7743 | 0.7464 | 0.8023 | 0.2636 | 0.2155 | 0.3127 | 3000 | 323 | 3000 |
| Consolidation | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9215 | 0.9048 | 0.9365 | 0.4109 | 0.3637 | 0.4595 | 3000 | 323 | 3000 |
| Infiltration | M0 | margin | 0.4780 | 0.4556 | 0.5003 | 0.0000 | 0.0000 | 0.0000 | 3000 | 1005 | 3000 |
| Infiltration | M1 | margin+disagreement | 0.8024 | 0.7864 | 0.8181 | 0.3244 | 0.2949 | 0.3552 | 3000 | 1005 | 3000 |
| Infiltration | M2 | margin+stability | 0.4802 | 0.4573 | 0.5024 | 0.0022 | -0.0058 | 0.0104 | 3000 | 1005 | 3000 |
| Infiltration | M3 | margin+agreement | 0.7301 | 0.7114 | 0.7501 | 0.2521 | 0.2299 | 0.2767 | 3000 | 1005 | 3000 |
| Infiltration | M4 | margin+localisation | 0.6435 | 0.6233 | 0.6641 | 0.1656 | 0.1366 | 0.1934 | 3000 | 1005 | 3000 |
| Infiltration | M5 | margin+discriminativeness | 0.5092 | 0.4869 | 0.5319 | 0.0312 | 0.0106 | 0.0506 | 3000 | 1005 | 3000 |
| Infiltration | M6 | margin+stability+agreement+localisation+discriminativeness | 0.6859 | 0.6671 | 0.7068 | 0.2079 | 0.1802 | 0.2357 | 3000 | 1005 | 3000 |
| Infiltration | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8090 | 0.7930 | 0.8245 | 0.3310 | 0.3007 | 0.3607 | 3000 | 1005 | 3000 |
| Nodule/Mass | M0 | margin | 0.6336 | 0.6120 | 0.6549 | 0.0000 | 0.0000 | 0.0000 | 3000 | 1209 | 3000 |
| Nodule/Mass | M1 | margin+disagreement | 0.8404 | 0.8251 | 0.8568 | 0.2068 | 0.1827 | 0.2322 | 3000 | 1209 | 3000 |
| Nodule/Mass | M2 | margin+stability | 0.6317 | 0.6106 | 0.6520 | -0.0019 | -0.0159 | 0.0122 | 3000 | 1209 | 3000 |
| Nodule/Mass | M3 | margin+agreement | 0.5592 | 0.5386 | 0.5773 | -0.0744 | -0.0976 | -0.0506 | 3000 | 1209 | 3000 |
| Nodule/Mass | M4 | margin+localisation | 0.7579 | 0.7414 | 0.7760 | 0.1243 | 0.1026 | 0.1478 | 3000 | 1209 | 3000 |
| Nodule/Mass | M5 | margin+discriminativeness | 0.6068 | 0.5864 | 0.6282 | -0.0268 | -0.0490 | -0.0064 | 3000 | 1209 | 3000 |
| Nodule/Mass | M6 | margin+stability+agreement+localisation+discriminativeness | 0.7269 | 0.7095 | 0.7458 | 0.0932 | 0.0714 | 0.1187 | 3000 | 1209 | 3000 |
| Nodule/Mass | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8502 | 0.8364 | 0.8656 | 0.2166 | 0.1939 | 0.2396 | 3000 | 1209 | 3000 |
| Pleural effusion | M0 | margin | 0.3956 | 0.3446 | 0.4465 | 0.0000 | 0.0000 | 0.0000 | 3000 | 256 | 3000 |
| Pleural effusion | M1 | margin+disagreement | 0.9297 | 0.9132 | 0.9439 | 0.5341 | 0.4831 | 0.5882 | 3000 | 256 | 3000 |
| Pleural effusion | M2 | margin+stability | 0.4458 | 0.3980 | 0.4928 | 0.0503 | 0.0318 | 0.0699 | 3000 | 256 | 3000 |
| Pleural effusion | M3 | margin+agreement | 0.7110 | 0.6783 | 0.7407 | 0.3154 | 0.2712 | 0.3610 | 3000 | 256 | 3000 |
| Pleural effusion | M4 | margin+localisation | 0.8236 | 0.7979 | 0.8474 | 0.4281 | 0.3797 | 0.4787 | 3000 | 256 | 3000 |
| Pleural effusion | M5 | margin+discriminativeness | 0.5540 | 0.5132 | 0.5917 | 0.1585 | 0.1234 | 0.1966 | 3000 | 256 | 3000 |
| Pleural effusion | M6 | margin+stability+agreement+localisation+discriminativeness | 0.8443 | 0.8217 | 0.8665 | 0.4488 | 0.4004 | 0.4992 | 3000 | 256 | 3000 |
| Pleural effusion | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9369 | 0.9220 | 0.9501 | 0.5413 | 0.4888 | 0.5937 | 3000 | 256 | 3000 |
| Pleural thickening | M0 | margin | 0.5726 | 0.5452 | 0.5998 | 0.0000 | 0.0000 | 0.0000 | 3000 | 735 | 3000 |
| Pleural thickening | M1 | margin+disagreement | 0.8536 | 0.8373 | 0.8700 | 0.2810 | 0.2515 | 0.3103 | 3000 | 735 | 3000 |
| Pleural thickening | M2 | margin+stability | 0.5800 | 0.5543 | 0.6066 | 0.0074 | -0.0131 | 0.0270 | 3000 | 735 | 3000 |
| Pleural thickening | M3 | margin+agreement | 0.6356 | 0.6145 | 0.6609 | 0.0630 | 0.0351 | 0.0928 | 3000 | 735 | 3000 |
| Pleural thickening | M4 | margin+localisation | 0.7409 | 0.7195 | 0.7621 | 0.1683 | 0.1374 | 0.2004 | 3000 | 735 | 3000 |
| Pleural thickening | M5 | margin+discriminativeness | 0.6578 | 0.6343 | 0.6812 | 0.0852 | 0.0572 | 0.1143 | 3000 | 735 | 3000 |
| Pleural thickening | M6 | margin+stability+agreement+localisation+discriminativeness | 0.7641 | 0.7429 | 0.7838 | 0.1915 | 0.1608 | 0.2245 | 3000 | 735 | 3000 |
| Pleural thickening | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8582 | 0.8436 | 0.8725 | 0.2856 | 0.2585 | 0.3150 | 3000 | 735 | 3000 |
| Pneumothorax | M0 | margin | 0.5538 | 0.5221 | 0.5850 | 0.0000 | 0.0000 | 0.0000 | 3000 | 568 | 3000 |
| Pneumothorax | M1 | margin+disagreement | 0.9185 | 0.9054 | 0.9311 | 0.3647 | 0.3322 | 0.3970 | 3000 | 568 | 3000 |
| Pneumothorax | M2 | margin+stability | 0.5493 | 0.5201 | 0.5787 | -0.0045 | -0.0326 | 0.0221 | 3000 | 568 | 3000 |
| Pneumothorax | M3 | margin+agreement | 0.6306 | 0.6035 | 0.6590 | 0.0767 | 0.0426 | 0.1116 | 3000 | 568 | 3000 |
| Pneumothorax | M4 | margin+localisation | 0.6022 | 0.5738 | 0.6295 | 0.0484 | 0.0081 | 0.0888 | 3000 | 568 | 3000 |
| Pneumothorax | M5 | margin+discriminativeness | 0.5574 | 0.5277 | 0.5850 | 0.0036 | -0.0338 | 0.0375 | 3000 | 568 | 3000 |
| Pneumothorax | M6 | margin+stability+agreement+localisation+discriminativeness | 0.6168 | 0.5891 | 0.6438 | 0.0630 | 0.0222 | 0.1035 | 3000 | 568 | 3000 |
| Pneumothorax | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8449 | 0.8267 | 0.8622 | 0.2911 | 0.2568 | 0.3242 | 3000 | 568 | 3000 |
| Pulmonary fibrosis | M0 | margin | 0.5894 | 0.5677 | 0.6089 | 0.0000 | 0.0000 | 0.0000 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M1 | margin+disagreement | 0.7240 | 0.7059 | 0.7418 | 0.1346 | 0.1108 | 0.1602 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M2 | margin+stability | 0.5541 | 0.5326 | 0.5735 | -0.0353 | -0.0545 | -0.0165 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M3 | margin+agreement | 0.5001 | 0.4803 | 0.5213 | -0.0893 | -0.1151 | -0.0635 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M4 | margin+localisation | 0.5773 | 0.5573 | 0.5978 | -0.0120 | -0.0386 | 0.0148 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M5 | margin+discriminativeness | 0.6222 | 0.6014 | 0.6420 | 0.0328 | 0.0092 | 0.0567 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M6 | margin+stability+agreement+localisation+discriminativeness | 0.5820 | 0.5608 | 0.6029 | -0.0074 | -0.0325 | 0.0196 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.6625 | 0.6421 | 0.6807 | 0.0731 | 0.0488 | 0.0973 | 3000 | 1208 | 3000 |

### `analysis/results/tables/risk_coverage.csv`

| model | model_role | features | coverage | n_kept | n_total | error_rate |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | baseline | margin | 1.0000 | 27000 | 27000 | 0.2335 |
| M0 | baseline | margin | 0.9500 | 25650 | 27000 | 0.2130 |
| M0 | baseline | margin | 0.9000 | 24300 | 27000 | 0.2043 |
| M0 | baseline | margin | 0.8500 | 22950 | 27000 | 0.1938 |
| M0 | baseline | margin | 0.8000 | 21600 | 27000 | 0.1892 |
| M0 | baseline | margin | 0.7500 | 20250 | 27000 | 0.1782 |
| M0 | baseline | margin | 0.7000 | 18900 | 27000 | 0.1729 |
| M0 | baseline | margin | 0.6500 | 17550 | 27000 | 0.1548 |
| M0 | baseline | margin | 0.6000 | 16200 | 27000 | 0.1472 |
| M0 | baseline | margin | 0.5500 | 14850 | 27000 | 0.1438 |
| M0 | baseline | margin | 0.5000 | 13500 | 27000 | 0.1312 |
| M0 | baseline | margin | 0.4500 | 12150 | 27000 | 0.1234 |
| M0 | baseline | margin | 0.4000 | 10800 | 27000 | 0.1152 |
| M0 | baseline | margin | 0.3500 | 9450 | 27000 | 0.1058 |
| M0 | baseline | margin | 0.3000 | 8100 | 27000 | 0.0952 |
| M0 | baseline | margin | 0.2500 | 6750 | 27000 | 0.0999 |
| M0 | baseline | margin | 0.2000 | 5400 | 27000 | 0.0993 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 1.0000 | 27000 | 27000 | 0.2335 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9500 | 25650 | 27000 | 0.2099 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9000 | 24300 | 27000 | 0.1826 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8500 | 22950 | 27000 | 0.1583 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8000 | 21600 | 27000 | 0.1359 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.7500 | 20250 | 27000 | 0.1156 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.7000 | 18900 | 27000 | 0.0954 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.6500 | 17550 | 27000 | 0.0787 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.6000 | 16200 | 27000 | 0.0660 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.5500 | 14850 | 27000 | 0.0541 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.5000 | 13500 | 27000 | 0.0453 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.4500 | 12150 | 27000 | 0.0377 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.4000 | 10800 | 27000 | 0.0314 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.3500 | 9450 | 27000 | 0.0262 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.3000 | 8100 | 27000 | 0.0201 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.2500 | 6750 | 27000 | 0.0156 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.2000 | 5400 | 27000 | 0.0120 |

### `evalution/results/tables/nih_test_14labels.csv`

| label | model | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | 0.7618 | 0.7534 | 0.7697 | 0.3265 | 0.0331 | 3279 | 25596 |
| Atelectasis | swin_tiny | 0.7734 | 0.7651 | 0.7808 | 0.3525 | 0.0219 | 3279 | 25596 |
| Atelectasis | efficientnet_b3 | 0.7643 | 0.7562 | 0.7719 | 0.3415 | 0.0179 | 3279 | 25596 |
| Atelectasis | ensemble | 0.7779 | 0.7698 | 0.7853 | 0.3581 | 0.0114 | 3279 | 25596 |
| Cardiomegaly | densenet121 | 0.8766 | 0.8661 | 0.8870 | 0.3272 | 0.0086 | 1069 | 25596 |
| Cardiomegaly | swin_tiny | 0.8787 | 0.8682 | 0.8889 | 0.3371 | 0.0138 | 1069 | 25596 |
| Cardiomegaly | efficientnet_b3 | 0.8675 | 0.8559 | 0.8790 | 0.3272 | 0.0153 | 1069 | 25596 |
| Cardiomegaly | ensemble | 0.8945 | 0.8856 | 0.9035 | 0.3553 | 0.0111 | 1069 | 25596 |
| Effusion | densenet121 | 0.8233 | 0.8172 | 0.8293 | 0.5103 | 0.0377 | 4658 | 25596 |
| Effusion | swin_tiny | 0.8292 | 0.8231 | 0.8350 | 0.5148 | 0.0325 | 4658 | 25596 |
| Effusion | efficientnet_b3 | 0.8232 | 0.8172 | 0.8293 | 0.5145 | 0.0195 | 4658 | 25596 |
| Effusion | ensemble | 0.8352 | 0.8296 | 0.8411 | 0.5319 | 0.0180 | 4658 | 25596 |
| Infiltration | densenet121 | 0.6876 | 0.6801 | 0.6950 | 0.3886 | 0.0524 | 6112 | 25596 |
| Infiltration | swin_tiny | 0.7015 | 0.6939 | 0.7085 | 0.4032 | 0.0336 | 6112 | 25596 |
| Infiltration | efficientnet_b3 | 0.6977 | 0.6904 | 0.7044 | 0.3946 | 0.0500 | 6112 | 25596 |
| Infiltration | ensemble | 0.7047 | 0.6972 | 0.7118 | 0.4034 | 0.0338 | 6112 | 25596 |
| Mass | densenet121 | 0.8048 | 0.7940 | 0.8151 | 0.2982 | 0.0206 | 1748 | 25596 |
| Mass | swin_tiny | 0.8214 | 0.8115 | 0.8306 | 0.3257 | 0.0159 | 1748 | 25596 |
| Mass | efficientnet_b3 | 0.7927 | 0.7809 | 0.8039 | 0.2923 | 0.0176 | 1748 | 25596 |
| Mass | ensemble | 0.8279 | 0.8179 | 0.8370 | 0.3306 | 0.0111 | 1748 | 25596 |
| Nodule | densenet121 | 0.7187 | 0.7054 | 0.7328 | 0.2113 | 0.0077 | 1623 | 25596 |
| Nodule | swin_tiny | 0.7479 | 0.7356 | 0.7610 | 0.2344 | 0.0159 | 1623 | 25596 |
| Nodule | efficientnet_b3 | 0.7279 | 0.7151 | 0.7418 | 0.2008 | 0.0164 | 1623 | 25596 |
| Nodule | ensemble | 0.7510 | 0.7387 | 0.7642 | 0.2356 | 0.0121 | 1623 | 25596 |
| Pneumonia | densenet121 | 0.6918 | 0.6695 | 0.7126 | 0.0479 | 0.0011 | 555 | 25596 |
| Pneumonia | swin_tiny | 0.7206 | 0.6992 | 0.7410 | 0.0532 | 0.0024 | 555 | 25596 |
| Pneumonia | efficientnet_b3 | 0.7060 | 0.6856 | 0.7265 | 0.0481 | 0.0034 | 555 | 25596 |
| Pneumonia | ensemble | 0.7238 | 0.7024 | 0.7445 | 0.0539 | 0.0023 | 555 | 25596 |
| Pneumothorax | densenet121 | 0.8443 | 0.8363 | 0.8524 | 0.4065 | 0.0420 | 2665 | 25596 |
| Pneumothorax | swin_tiny | 0.8584 | 0.8509 | 0.8657 | 0.4231 | 0.0479 | 2665 | 25596 |
| Pneumothorax | efficientnet_b3 | 0.8522 | 0.8442 | 0.8601 | 0.4072 | 0.0519 | 2665 | 25596 |
| Pneumothorax | ensemble | 0.8700 | 0.8632 | 0.8769 | 0.4356 | 0.0446 | 2665 | 25596 |
| Consolidation | densenet121 | 0.7411 | 0.7304 | 0.7517 | 0.1616 | 0.0192 | 1815 | 25596 |
| Consolidation | swin_tiny | 0.7567 | 0.7467 | 0.7667 | 0.1733 | 0.0152 | 1815 | 25596 |
| Consolidation | efficientnet_b3 | 0.7365 | 0.7264 | 0.7464 | 0.1568 | 0.0103 | 1815 | 25596 |
| Consolidation | ensemble | 0.7576 | 0.7477 | 0.7676 | 0.1739 | 0.0103 | 1815 | 25596 |
| Edema | densenet121 | 0.8331 | 0.8209 | 0.8449 | 0.1571 | 0.0083 | 925 | 25596 |
| Edema | swin_tiny | 0.8457 | 0.8343 | 0.8565 | 0.1650 | 0.0114 | 925 | 25596 |
| Edema | efficientnet_b3 | 0.8348 | 0.8227 | 0.8465 | 0.1650 | 0.0054 | 925 | 25596 |
| Edema | ensemble | 0.8511 | 0.8403 | 0.8616 | 0.1735 | 0.0065 | 925 | 25596 |
| Emphysema | densenet121 | 0.8876 | 0.8758 | 0.8984 | 0.3820 | 0.0084 | 1093 | 25596 |
| Emphysema | swin_tiny | 0.8994 | 0.8888 | 0.9091 | 0.3909 | 0.0110 | 1093 | 25596 |
| Emphysema | efficientnet_b3 | 0.8901 | 0.8794 | 0.9005 | 0.3595 | 0.0100 | 1093 | 25596 |
| Emphysema | ensemble | 0.9123 | 0.9031 | 0.9210 | 0.4051 | 0.0077 | 1093 | 25596 |
| Fibrosis | densenet121 | 0.7850 | 0.7630 | 0.8065 | 0.0835 | 0.0015 | 435 | 25596 |
| Fibrosis | swin_tiny | 0.8129 | 0.7916 | 0.8329 | 0.0965 | 0.0012 | 435 | 25596 |
| Fibrosis | efficientnet_b3 | 0.7971 | 0.7758 | 0.8181 | 0.0852 | 0.0013 | 435 | 25596 |
| Fibrosis | ensemble | 0.8220 | 0.8025 | 0.8419 | 0.0999 | 0.0019 | 435 | 25596 |
| Pleural_Thickening | densenet121 | 0.7550 | 0.7405 | 0.7675 | 0.1247 | 0.0123 | 1143 | 25596 |
| Pleural_Thickening | swin_tiny | 0.7665 | 0.7529 | 0.7799 | 0.1370 | 0.0077 | 1143 | 25596 |
| Pleural_Thickening | efficientnet_b3 | 0.7428 | 0.7277 | 0.7562 | 0.1209 | 0.0074 | 1143 | 25596 |
| Pleural_Thickening | ensemble | 0.7699 | 0.7558 | 0.7827 | 0.1356 | 0.0072 | 1143 | 25596 |
| Hernia | densenet121 | 0.7723 | 0.7119 | 0.8301 | 0.1522 | 0.0091 | 86 | 25596 |
| Hernia | swin_tiny | 0.7429 | 0.6843 | 0.7988 | 0.0131 | 0.0067 | 86 | 25596 |
| Hernia | efficientnet_b3 | 0.8124 | 0.7673 | 0.8542 | 0.0555 | 0.0089 | 86 | 25596 |
| Hernia | ensemble | 0.8401 | 0.7855 | 0.8865 | 0.1425 | 0.0082 | 86 | 25596 |

### `evalution/results/tables/internal_vs_external_auroc.csv`

| target | model | dataset | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | nih_test | 0.7618 | 0.7534 | 0.7697 | 0.3265 | 0.0331 | 3279 | 25596 |
| Atelectasis | swin_tiny | nih_test | 0.7734 | 0.7651 | 0.7808 | 0.3525 | 0.0219 | 3279 | 25596 |
| Atelectasis | efficientnet_b3 | nih_test | 0.7643 | 0.7562 | 0.7719 | 0.3415 | 0.0179 | 3279 | 25596 |
| Atelectasis | ensemble | nih_test | 0.7779 | 0.7698 | 0.7853 | 0.3581 | 0.0114 | 3279 | 25596 |
| Cardiomegaly | densenet121 | nih_test | 0.8766 | 0.8661 | 0.8870 | 0.3272 | 0.0086 | 1069 | 25596 |
| Cardiomegaly | swin_tiny | nih_test | 0.8787 | 0.8682 | 0.8889 | 0.3371 | 0.0138 | 1069 | 25596 |
| Cardiomegaly | efficientnet_b3 | nih_test | 0.8675 | 0.8559 | 0.8790 | 0.3272 | 0.0153 | 1069 | 25596 |
| Cardiomegaly | ensemble | nih_test | 0.8945 | 0.8856 | 0.9035 | 0.3553 | 0.0111 | 1069 | 25596 |
| Consolidation | densenet121 | nih_test | 0.7411 | 0.7304 | 0.7517 | 0.1616 | 0.0192 | 1815 | 25596 |
| Consolidation | swin_tiny | nih_test | 0.7567 | 0.7467 | 0.7667 | 0.1733 | 0.0152 | 1815 | 25596 |
| Consolidation | efficientnet_b3 | nih_test | 0.7365 | 0.7264 | 0.7464 | 0.1568 | 0.0103 | 1815 | 25596 |
| Consolidation | ensemble | nih_test | 0.7576 | 0.7477 | 0.7676 | 0.1739 | 0.0103 | 1815 | 25596 |
| Infiltration | densenet121 | nih_test | 0.6876 | 0.6801 | 0.6950 | 0.3886 | 0.0524 | 6112 | 25596 |
| Infiltration | swin_tiny | nih_test | 0.7015 | 0.6939 | 0.7085 | 0.4032 | 0.0336 | 6112 | 25596 |
| Infiltration | efficientnet_b3 | nih_test | 0.6977 | 0.6904 | 0.7044 | 0.3946 | 0.0500 | 6112 | 25596 |
| Infiltration | ensemble | nih_test | 0.7047 | 0.6972 | 0.7118 | 0.4034 | 0.0338 | 6112 | 25596 |
| Nodule/Mass | densenet121 | nih_test | 0.7504 | 0.7407 | 0.7600 | 0.3492 | 0.0365 | 3052 | 25596 |
| Nodule/Mass | swin_tiny | nih_test | 0.7704 | 0.7613 | 0.7799 | 0.3780 | 0.0402 | 3052 | 25596 |
| Nodule/Mass | efficientnet_b3 | nih_test | 0.7449 | 0.7351 | 0.7548 | 0.3455 | 0.0479 | 3052 | 25596 |
| Nodule/Mass | ensemble | nih_test | 0.7753 | 0.7663 | 0.7849 | 0.3840 | 0.0380 | 3052 | 25596 |
| Pleural effusion | densenet121 | nih_test | 0.8233 | 0.8172 | 0.8293 | 0.5103 | 0.0377 | 4658 | 25596 |
| Pleural effusion | swin_tiny | nih_test | 0.8292 | 0.8231 | 0.8350 | 0.5148 | 0.0325 | 4658 | 25596 |
| Pleural effusion | efficientnet_b3 | nih_test | 0.8232 | 0.8172 | 0.8293 | 0.5145 | 0.0195 | 4658 | 25596 |
| Pleural effusion | ensemble | nih_test | 0.8352 | 0.8296 | 0.8411 | 0.5319 | 0.0180 | 4658 | 25596 |
| Pleural thickening | densenet121 | nih_test | 0.7550 | 0.7405 | 0.7675 | 0.1247 | 0.0123 | 1143 | 25596 |
| Pleural thickening | swin_tiny | nih_test | 0.7665 | 0.7529 | 0.7799 | 0.1370 | 0.0077 | 1143 | 25596 |
| Pleural thickening | efficientnet_b3 | nih_test | 0.7428 | 0.7277 | 0.7562 | 0.1209 | 0.0074 | 1143 | 25596 |
| Pleural thickening | ensemble | nih_test | 0.7699 | 0.7558 | 0.7827 | 0.1356 | 0.0072 | 1143 | 25596 |
| Pneumothorax | densenet121 | nih_test | 0.8443 | 0.8363 | 0.8524 | 0.4065 | 0.0420 | 2665 | 25596 |
| Pneumothorax | swin_tiny | nih_test | 0.8584 | 0.8509 | 0.8657 | 0.4231 | 0.0479 | 2665 | 25596 |
| Pneumothorax | efficientnet_b3 | nih_test | 0.8522 | 0.8442 | 0.8601 | 0.4072 | 0.0519 | 2665 | 25596 |
| Pneumothorax | ensemble | nih_test | 0.8700 | 0.8632 | 0.8769 | 0.4356 | 0.0446 | 2665 | 25596 |
| Pulmonary fibrosis | densenet121 | nih_test | 0.7850 | 0.7630 | 0.8065 | 0.0835 | 0.0015 | 435 | 25596 |
| Pulmonary fibrosis | swin_tiny | nih_test | 0.8129 | 0.7916 | 0.8329 | 0.0965 | 0.0012 | 435 | 25596 |
| Pulmonary fibrosis | efficientnet_b3 | nih_test | 0.7971 | 0.7758 | 0.8181 | 0.0852 | 0.0013 | 435 | 25596 |
| Pulmonary fibrosis | ensemble | nih_test | 0.8220 | 0.8025 | 0.8419 | 0.0999 | 0.0019 | 435 | 25596 |
| Atelectasis | densenet121 | vinbigdata | 0.7906 | 0.7428 | 0.8367 | 0.0118 | 0.0330 | 62 | 15000 |
| Atelectasis | swin_tiny | vinbigdata | 0.7595 | 0.7176 | 0.7983 | 0.0112 | 0.0354 | 62 | 15000 |
| Atelectasis | efficientnet_b3 | vinbigdata | 0.7261 | 0.6801 | 0.7672 | 0.0080 | 0.0483 | 62 | 15000 |
| Atelectasis | ensemble | vinbigdata | 0.7721 | 0.7341 | 0.8104 | 0.0098 | 0.0389 | 62 | 15000 |
| Cardiomegaly | densenet121 | vinbigdata | 0.9060 | 0.8991 | 0.9134 | 0.6408 | 0.0848 | 1817 | 15000 |
| Cardiomegaly | swin_tiny | vinbigdata | 0.8794 | 0.8718 | 0.8875 | 0.5468 | 0.0879 | 1817 | 15000 |
| Cardiomegaly | efficientnet_b3 | vinbigdata | 0.8901 | 0.8815 | 0.8987 | 0.5871 | 0.0947 | 1817 | 15000 |
| Cardiomegaly | ensemble | vinbigdata | 0.9151 | 0.9090 | 0.9211 | 0.6335 | 0.0892 | 1817 | 15000 |
| Consolidation | densenet121 | vinbigdata | 0.9191 | 0.8883 | 0.9453 | 0.1291 | 0.0172 | 121 | 15000 |
| Consolidation | swin_tiny | vinbigdata | 0.9601 | 0.9468 | 0.9705 | 0.1767 | 0.0137 | 121 | 15000 |
| Consolidation | efficientnet_b3 | vinbigdata | 0.9626 | 0.9521 | 0.9718 | 0.1960 | 0.0195 | 121 | 15000 |
| Consolidation | ensemble | vinbigdata | 0.9670 | 0.9565 | 0.9757 | 0.2047 | 0.0181 | 121 | 15000 |
| Infiltration | densenet121 | vinbigdata | 0.7491 | 0.7149 | 0.7798 | 0.1355 | 0.1288 | 245 | 15000 |
| Infiltration | swin_tiny | vinbigdata | 0.8729 | 0.8465 | 0.8972 | 0.2794 | 0.1001 | 245 | 15000 |
| Infiltration | efficientnet_b3 | vinbigdata | 0.8313 | 0.7986 | 0.8603 | 0.2254 | 0.0801 | 245 | 15000 |
| Infiltration | ensemble | vinbigdata | 0.8474 | 0.8180 | 0.8727 | 0.2413 | 0.1039 | 245 | 15000 |
| Nodule/Mass | densenet121 | vinbigdata | 0.8434 | 0.8203 | 0.8655 | 0.3120 | 0.0303 | 405 | 15000 |
| Nodule/Mass | swin_tiny | vinbigdata | 0.8684 | 0.8485 | 0.8874 | 0.3401 | 0.0298 | 405 | 15000 |
| Nodule/Mass | efficientnet_b3 | vinbigdata | 0.8383 | 0.8159 | 0.8602 | 0.3251 | 0.0244 | 405 | 15000 |
| Nodule/Mass | ensemble | vinbigdata | 0.8749 | 0.8556 | 0.8927 | 0.3686 | 0.0284 | 405 | 15000 |
| Pleural effusion | densenet121 | vinbigdata | 0.9472 | 0.9360 | 0.9559 | 0.6760 | 0.0210 | 634 | 15000 |
| Pleural effusion | swin_tiny | vinbigdata | 0.9570 | 0.9481 | 0.9655 | 0.7297 | 0.0223 | 634 | 15000 |
| Pleural effusion | efficientnet_b3 | vinbigdata | 0.9389 | 0.9265 | 0.9498 | 0.7031 | 0.0231 | 634 | 15000 |
| Pleural effusion | ensemble | vinbigdata | 0.9581 | 0.9487 | 0.9661 | 0.7385 | 0.0251 | 634 | 15000 |
| Pleural thickening | densenet121 | vinbigdata | 0.8196 | 0.8055 | 0.8348 | 0.3021 | 0.0353 | 882 | 15000 |
| Pleural thickening | swin_tiny | vinbigdata | 0.8720 | 0.8601 | 0.8837 | 0.3787 | 0.0318 | 882 | 15000 |
| Pleural thickening | efficientnet_b3 | vinbigdata | 0.8743 | 0.8619 | 0.8853 | 0.3879 | 0.0292 | 882 | 15000 |
| Pleural thickening | ensemble | vinbigdata | 0.8822 | 0.8713 | 0.8937 | 0.3991 | 0.0321 | 882 | 15000 |
| Pneumothorax | densenet121 | vinbigdata | 0.8164 | 0.7453 | 0.8824 | 0.0574 | 0.0151 | 58 | 15000 |
| Pneumothorax | swin_tiny | vinbigdata | 0.8890 | 0.8374 | 0.9340 | 0.0838 | 0.0133 | 58 | 15000 |
| Pneumothorax | efficientnet_b3 | vinbigdata | 0.8715 | 0.8223 | 0.9170 | 0.0806 | 0.0156 | 58 | 15000 |
| Pneumothorax | ensemble | vinbigdata | 0.9079 | 0.8694 | 0.9419 | 0.0945 | 0.0147 | 58 | 15000 |
| Pulmonary fibrosis | densenet121 | vinbigdata | 0.7561 | 0.7401 | 0.7717 | 0.2638 | 0.0447 | 1017 | 15000 |
| Pulmonary fibrosis | swin_tiny | vinbigdata | 0.8071 | 0.7929 | 0.8224 | 0.3781 | 0.0446 | 1017 | 15000 |
| Pulmonary fibrosis | efficientnet_b3 | vinbigdata | 0.8094 | 0.7959 | 0.8234 | 0.3433 | 0.0473 | 1017 | 15000 |
| Pulmonary fibrosis | ensemble | vinbigdata | 0.8183 | 0.8053 | 0.8323 | 0.3799 | 0.0456 | 1017 | 15000 |
