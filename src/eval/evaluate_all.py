"""Internal (NIH test) and external (VinBigData) evaluation across models and ensemble.

Computes per-target AUROC (with 95% bootstrap CIs), AUPRC, and ECE for each
calibrated model and the 3-model ensemble, saves:
- results/tables/internal_vs_external_auroc.csv
- results/tables/nih_test_14labels.csv
- results/preds/external_predictions.csv.gz
- results/preds/nih_test_predictions.csv.gz
and prints a compact internal-vs-external ensemble summary table.

How to run:
    python -m src.eval.evaluate_all
    P60_PROFILE=kaggle python -m src.eval.evaluate_all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import NIH_LABELS, SHARED_TARGETS  # noqa: E402
from src.data.dataset import resolve_nih_data_paths  # noqa: E402
from src.eval.calibrate import DEFAULT_RUNS, sigmoid_np  # noqa: E402
from src.eval.metrics import bootstrap_ci, expected_calibration_error  # noqa: E402
from src.eval.predict import (  # noqa: E402
    nih_labels_to_shared,
    nih_probs_to_shared,
    predict_logits,
    resolve_vin_data_paths,
)

MODEL_PRED_COL = {
    "densenet121": "p_densenet",
    "swin_tiny": "p_swin",
    "efficientnet_b3": "p_effnet",
}


def _single_auroc(yt: np.ndarray, yp: np.ndarray) -> float:
    if len(np.unique(yt)) < 2:
        return float("nan")
    return float(roc_auc_score(yt, yp))


def _evaluate_binary_column(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    n_pos = int(np.sum(y_true))
    n_total = int(len(y_true))
    if len(np.unique(y_true)) < 2:
        auroc = float("nan")
        ci_low, ci_high = float("nan"), float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true, y_prob))
        ci_low, ci_high = bootstrap_ci(_single_auroc, y_true, y_prob, n=n_boot, seed=seed)
        auprc = float(average_precision_score(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob)
    return {
        "auroc": auroc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "auprc": auprc,
        "ece": ece,
        "n_pos": n_pos,
        "n_total": n_total,
    }


def _build_long_predictions(
    image_ids: list[str],
    shared_labels: np.ndarray,
    shared_probs_by_run: dict[str, np.ndarray],
    ens_probs: np.ndarray,
    runs: list[str],
) -> pd.DataFrame:
    target_names = list(SHARED_TARGETS.keys())
    n_imgs = len(image_ids)
    n_targets = len(target_names)

    rep_ids = np.repeat(np.asarray(image_ids, dtype=object), n_targets)
    rep_targets = np.tile(np.asarray(target_names, dtype=object), n_imgs)

    data: dict[str, Any] = {
        "image_id": rep_ids,
        "target": rep_targets,
        "label": shared_labels.reshape(-1).astype(np.int64),
    }
    for run in runs:
        col_name = MODEL_PRED_COL.get(run, f"p_{run}")
        data[col_name] = shared_probs_by_run[run].reshape(-1).astype(np.float32)
    data["ens_prob"] = ens_probs.reshape(-1).astype(np.float32)
    return pd.DataFrame(data)


def evaluate_datasets(
    nih_test_logits_by_run: dict[str, np.ndarray],
    nih_test_labels_14: np.ndarray,
    nih_test_ids: list[str],
    vin_logits_by_run: dict[str, np.ndarray],
    vin_labels_shared: np.ndarray,
    vin_ids: list[str],
    temperatures: dict[str, float],
    runs: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute all internal and external tables and long-format prediction DataFrames."""
    nih_probs_14_by_run = {
        r: sigmoid_np(nih_test_logits_by_run[r] / float(temperatures[r])) for r in runs
    }
    vin_probs_14_by_run = {
        r: sigmoid_np(vin_logits_by_run[r] / float(temperatures[r])) for r in runs
    }

    nih_ens_14 = np.mean(np.stack([nih_probs_14_by_run[r] for r in runs], axis=0), axis=0)
    nih_shared_by_run = {r: nih_probs_to_shared(nih_probs_14_by_run[r]) for r in runs}
    vin_shared_by_run = {r: nih_probs_to_shared(vin_probs_14_by_run[r]) for r in runs}

    nih_ens_shared = np.mean(np.stack([nih_shared_by_run[r] for r in runs], axis=0), axis=0)
    vin_ens_shared = np.mean(np.stack([vin_shared_by_run[r] for r in runs], axis=0), axis=0)

    nih_shared_labels = nih_labels_to_shared(nih_test_labels_14)

    rows_14: list[dict[str, Any]] = []
    model_14_map = {**nih_probs_14_by_run, "ensemble": nih_ens_14}
    for col_idx, lbl in enumerate(NIH_LABELS):
        for model_name, probs in model_14_map.items():
            stats = _evaluate_binary_column(
                nih_test_labels_14[:, col_idx], probs[:, col_idx], n_boot=n_boot, seed=seed
            )
            rows_14.append({"label": lbl, "model": model_name, **stats})
    df_14 = pd.DataFrame(rows_14)

    rows_shared: list[dict[str, Any]] = []
    target_names = list(SHARED_TARGETS.keys())
    for ds_name, labels_mat, probs_map in (
        ("nih_test", nih_shared_labels, {**nih_shared_by_run, "ensemble": nih_ens_shared}),
        ("vinbigdata", vin_labels_shared, {**vin_shared_by_run, "ensemble": vin_ens_shared}),
    ):
        for col_idx, target in enumerate(target_names):
            for model_name, probs in probs_map.items():
                stats = _evaluate_binary_column(
                    labels_mat[:, col_idx], probs[:, col_idx], n_boot=n_boot, seed=seed
                )
                rows_shared.append(
                    {"target": target, "model": model_name, "dataset": ds_name, **stats}
                )
    df_shared = pd.DataFrame(
        rows_shared,
        columns=[
            "target",
            "model",
            "dataset",
            "auroc",
            "ci_low",
            "ci_high",
            "auprc",
            "ece",
            "n_pos",
            "n_total",
        ],
    )

    nih_long = _build_long_predictions(
        nih_test_ids, nih_shared_labels, nih_shared_by_run, nih_ens_shared, runs
    )
    vin_long = _build_long_predictions(
        vin_ids, vin_labels_shared, vin_shared_by_run, vin_ens_shared, runs
    )
    return df_shared, df_14, vin_long, nih_long


def _load_or_predict_split_logits(
    run: str,
    cache_path: Path,
    npy_path: Path,
    index_path: Path,
    split: str | None,
    expected_len: int,
    results_dir: Path,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    if cache_path.is_file():
        arr = np.load(cache_path)
        if len(arr) == expected_len:
            return arr
    logits = predict_logits(
        model_run=run,
        npy_path=npy_path,
        index_csv=index_path,
        split=split,
        batch_size=batch_size,
        results_dir=results_dir,
        num_workers=num_workers,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, logits)
    return logits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate calibrated models and ensemble on NIH test and VinBigData."
    )
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    calib_path = results_dir / "calibration.json"
    if not calib_path.is_file():
        raise FileNotFoundError(
            f"Missing {calib_path}. Run `python -m src.eval.calibrate` first."
        )
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    runs: list[str] = list(calib.get("runs", DEFAULT_RUNS))
    temperatures: dict[str, float] = calib["temperatures"]

    nih_npy, nih_idx_path = resolve_nih_data_paths(paths)
    vin_npy, vin_idx_path = resolve_vin_data_paths(paths)

    nih_df = pd.read_csv(nih_idx_path)
    nih_test_df = nih_df[nih_df["split"] == "test"].reset_index(drop=True)
    nih_test_labels_14 = nih_test_df[list(NIH_LABELS)].to_numpy(dtype=np.float32)
    nih_test_ids = nih_test_df["image_id"].astype(str).tolist()

    vin_df = pd.read_csv(vin_idx_path)
    vin_labels_shared = vin_df[list(SHARED_TARGETS.keys())].to_numpy(dtype=np.int64)
    vin_ids = vin_df["image_id"].astype(str).tolist()

    preds_dir = results_dir / "preds"
    nih_logits_by_run: dict[str, np.ndarray] = {}
    vin_logits_by_run: dict[str, np.ndarray] = {}

    for run in runs:
        nih_logits_by_run[run] = _load_or_predict_split_logits(
            run=run,
            cache_path=preds_dir / f"{run}_nih_test_logits.npy",
            npy_path=nih_npy,
            index_path=nih_idx_path,
            split="test",
            expected_len=len(nih_test_df),
            results_dir=results_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        vin_logits_by_run[run] = _load_or_predict_split_logits(
            run=run,
            cache_path=preds_dir / f"{run}_vin_logits.npy",
            npy_path=vin_npy,
            index_path=vin_idx_path,
            split=None,
            expected_len=len(vin_df),
            results_dir=results_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    df_shared, df_14, vin_long, nih_long = evaluate_datasets(
        nih_test_logits_by_run=nih_logits_by_run,
        nih_test_labels_14=nih_test_labels_14,
        nih_test_ids=nih_test_ids,
        vin_logits_by_run=vin_logits_by_run,
        vin_labels_shared=vin_labels_shared,
        vin_ids=vin_ids,
        temperatures=temperatures,
        runs=runs,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    shared_csv = tables_dir / "internal_vs_external_auroc.csv"
    nih14_csv = tables_dir / "nih_test_14labels.csv"
    ext_preds_csv = preds_dir / "external_predictions.csv.gz"
    nih_preds_csv = preds_dir / "nih_test_predictions.csv.gz"

    df_shared.to_csv(shared_csv, index=False)
    df_14.to_csv(nih14_csv, index=False)
    vin_long.to_csv(ext_preds_csv, index=False, compression="gzip")
    nih_long.to_csv(nih_preds_csv, index=False, compression="gzip")

    print(f"Saved {shared_csv}")
    print(f"Saved {nih14_csv}")
    print(f"Saved {ext_preds_csv}")
    print(f"Saved {nih_preds_csv}\n")

    ens = df_shared[df_shared["model"] == "ensemble"]
    nih_map = ens[ens["dataset"] == "nih_test"].set_index("target")["auroc"].to_dict()
    vin_map = ens[ens["dataset"] == "vinbigdata"].set_index("target")["auroc"].to_dict()

    print(f"{'Target':<22} {'NIH Test':>10} {'VinBigData':>12} {'Diff (Ext-Int)':>16}")
    print("-" * 64)
    for target in SHARED_TARGETS:
        a_nih = nih_map.get(target, float("nan"))
        a_vin = vin_map.get(target, float("nan"))
        diff = a_vin - a_nih
        print(f"{target:<22} {a_nih:>10.4f} {a_vin:>12.4f} {diff:>+16.4f}")


if __name__ == "__main__":
    main()
