"""Build stratified-minimum analysis subset A (default 3,000) and subset B (300) from vin_index.csv.

Selects up to 100 positive images per SHARED_TARGET (where available), fills the
remaining slots up to --size-a (default 3,000) at random with seed 42, shuffles A deterministically
so subset B (the first 300 rows of A) is representative across targets and
negatives, and writes results/subsets/A.csv and results/subsets/B.csv.

How to run:
    python -m src.analysis.make_subsets
    P60_PROFILE=kaggle python -m src.analysis.make_subsets
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.predict import resolve_vin_data_paths  # noqa: E402

DEFAULT_N_A = 3000
DEFAULT_N_B = 300
DEFAULT_MIN_POS = 100
DEFAULT_SEED = 42


def build_subsets(
    vin_df: pd.DataFrame,
    n_a: int = DEFAULT_N_A,
    n_b: int = DEFAULT_N_B,
    min_pos_per_target: int = DEFAULT_MIN_POS,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (subset_a_ids_df, subset_b_ids_df, subset_a_full_df)."""
    df = vin_df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n_target_a = min(n_a, len(df))

    selected_indices: list[int] = []
    selected_set: set[int] = set()

    target_names = [t for t in SHARED_TARGETS.keys() if t in df.columns]
    # Process rarest targets first so scarce positives are secured first.
    target_names_sorted = sorted(target_names, key=lambda t: int(df[t].sum()))

    for target in target_names_sorted:
        already_pos = sum(int(df.loc[idx, target]) == 1 for idx in selected_indices)
        needed = min_pos_per_target - already_pos
        if needed <= 0:
            continue
        candidates = [
            int(idx)
            for idx in np.flatnonzero(df[target].to_numpy() == 1)
            if int(idx) not in selected_set
        ]
        if not candidates:
            continue
        take = min(needed, len(candidates), max(0, n_target_a - len(selected_indices)))
        if take <= 0:
            break
        chosen = rng.choice(candidates, size=take, replace=False)
        for idx in chosen.tolist():
            selected_indices.append(int(idx))
            selected_set.add(int(idx))

    remaining_needed = n_target_a - len(selected_indices)
    if remaining_needed > 0:
        pool = np.array([i for i in range(len(df)) if i not in selected_set], dtype=np.int64)
        take = min(remaining_needed, len(pool))
        if take > 0:
            chosen = rng.choice(pool, size=take, replace=False)
            selected_indices.extend(int(i) for i in chosen.tolist())

    # Shuffle A deterministically so the first n_b rows (subset B) are representative of A.
    perm = rng.permutation(len(selected_indices))
    ordered_indices = [selected_indices[int(p)] for p in perm]

    subset_a_full = df.iloc[ordered_indices].reset_index(drop=True)
    subset_a = subset_a_full[["image_id"]].copy()
    subset_b = subset_a.iloc[: min(n_b, len(subset_a))].reset_index(drop=True)
    return subset_a, subset_b, subset_a_full


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build analysis subset A (default 3,000) and subset B (300) from vin_index.csv."
    )
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--size-a", type=int, default=DEFAULT_N_A)
    parser.add_argument("--n-b", type=int, default=DEFAULT_N_B)
    parser.add_argument("--min-pos", type=int, default=DEFAULT_MIN_POS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    _, vin_idx_path = resolve_vin_data_paths(paths)
    vin_df = pd.read_csv(vin_idx_path)

    subset_a, subset_b, subset_a_full = build_subsets(
        vin_df,
        n_a=args.size_a,
        n_b=args.n_b,
        min_pos_per_target=args.min_pos,
        seed=args.seed,
    )

    subsets_dir = Path(paths["results_dir"]) / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    a_path = subsets_dir / "A.csv"
    b_path = subsets_dir / "B.csv"
    subset_a.to_csv(a_path, index=False)
    subset_b.to_csv(b_path, index=False)

    print(f"Saved {a_path} ({len(subset_a)} images) and {b_path} ({len(subset_b)} images).")
    print("\nPositive counts per target in subset A:")
    for target in SHARED_TARGETS:
        if target in subset_a_full.columns:
            print(f"  {target}: {int(subset_a_full[target].sum())}")


if __name__ == "__main__":
    main()

