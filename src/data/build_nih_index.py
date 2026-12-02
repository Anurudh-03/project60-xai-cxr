"""Build nih_index.csv from NIH ChestX-ray14 labels and official split lists.

Reads ``Data_Entry_2017.csv``, ``train_val_list.txt``, and ``test_list.txt`` from
``paths['nih_raw']`` (configured in ``configs/paths.yaml`` via ``P60_PROFILE``),
assigns patient-level splits (official ``test_list.txt`` as ``test``; 90/10
patient-level split of ``train_val_list.txt`` with seed 42 into ``train`` and
``val``), encodes the 14 ``NIH_LABELS`` as 0/1 columns, and writes
``nih_index.csv`` to ``paths['work_dir']``.

How to run:
    python -m src.data.build_nih_index
    P60_PROFILE=kaggle python -m src.data.build_nih_index
    python -m src.data.build_nih_index --nih-raw data/raw/nih --work-dir work
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import NIH_LABELS  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_VAL_FRACTION = 0.1
SPLIT_ORDER = ("train", "val", "test")


def read_split_list(list_path: str | Path) -> list[str]:
    """Read image filenames from an NIH official split list (.txt)."""
    with open(list_path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def encode_finding_labels(finding_series: pd.Series) -> pd.DataFrame:
    """Convert pipe-separated 'Finding Labels' strings into 14 0/1 columns."""
    label_to_idx = {label: i for i, label in enumerate(NIH_LABELS)}
    matrix = np.zeros((len(finding_series), len(NIH_LABELS)), dtype=np.int64)

    for row_idx, raw_value in enumerate(finding_series.fillna("").astype(str)):
        tokens = [tok.strip() for tok in raw_value.split("|") if tok.strip()]
        if not tokens or tokens == ["No Finding"]:
            continue
        for tok in tokens:
            if tok == "No Finding":
                continue
            if tok not in label_to_idx:
                raise ValueError(f"Unknown NIH finding label '{tok}' in row {row_idx}.")
            matrix[row_idx, label_to_idx[tok]] = 1

    return pd.DataFrame(matrix, columns=list(NIH_LABELS), index=finding_series.index)


def assign_patient_splits(
    df: pd.DataFrame,
    train_val_ids: Iterable[str],
    test_ids: Iterable[str],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
    image_col: str = "image_id",
    patient_col: str = "patient_id",
) -> pd.Series:
    """Assign 'train', 'val', or 'test' at the patient level and verify no leakage.

    Test images are exactly those in ``test_ids``. Patients in ``train_val_ids``
    are split 90/10 (by unique patient_id, deterministically with ``seed``)
    into ``train`` and ``val`` so all images of a patient share one split.
    Raises ``ValueError`` if any ``patient_id`` appears in more than one split.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    train_val_set = set(train_val_ids)
    test_set = set(test_ids)
    image_overlap = train_val_set & test_set
    if image_overlap:
        raise ValueError(
            f"{len(image_overlap)} image(s) appear in both train_val_list and test_list."
        )

    img_series = df[image_col].astype(str)
    is_test = img_series.isin(test_set)
    is_train_val = img_series.isin(train_val_set)

    unassigned = ~(is_test | is_train_val)
    if unassigned.any():
        examples = img_series[unassigned].head(5).tolist()
        raise ValueError(
            f"{int(unassigned.sum())} image(s) in label CSV are in neither "
            f"train_val_list nor test_list. Examples: {examples}"
        )

    test_patients = set(df.loc[is_test, patient_col].tolist())
    train_val_patients_all = set(df.loc[is_train_val, patient_col].tolist())
    cross_split_patients = test_patients & train_val_patients_all
    if cross_split_patients:
        raise ValueError(
            f"Patient leakage detected between train_val and test: "
            f"{len(cross_split_patients)} patient(s) appear in both."
        )

    unique_tv_patients = sorted(train_val_patients_all)
    if len(unique_tv_patients) < 2:
        raise ValueError(
            f"Need at least 2 unique train_val patients to split, got {len(unique_tv_patients)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = np.array(unique_tv_patients, dtype=object)
    rng.shuffle(shuffled)

    n_val = max(1, min(len(unique_tv_patients) - 1, int(round(len(unique_tv_patients) * val_fraction))))
    val_patients = set(shuffled[:n_val].tolist())
    train_patients = set(shuffled[n_val:].tolist())

    splits = pd.Series(index=df.index, dtype="object")
    splits.loc[is_test] = "test"
    splits.loc[is_train_val & df[patient_col].isin(val_patients)] = "val"
    splits.loc[is_train_val & df[patient_col].isin(train_patients)] = "train"

    if splits.isna().any():
        raise ValueError("Some rows could not be assigned a split.")

    validate_no_patient_overlap(df[patient_col], splits)
    return splits


def validate_no_patient_overlap(patient_ids: pd.Series, splits: pd.Series) -> None:
    """Raise ValueError if any patient_id appears in more than one split."""
    patients_by_split: dict[str, set] = {}
    for split_name in SPLIT_ORDER:
        mask = splits == split_name
        patients_by_split[split_name] = set(patient_ids[mask].tolist())

    for i, s1 in enumerate(SPLIT_ORDER):
        for s2 in SPLIT_ORDER[i + 1 :]:
            overlap = patients_by_split[s1] & patients_by_split[s2]
            if overlap:
                raise ValueError(
                    f"Patient overlap between '{s1}' and '{s2}': "
                    f"{len(overlap)} shared patient_id(s), e.g. {sorted(overlap)[:5]}"
                )


def build_nih_index_df(
    entry_df: pd.DataFrame,
    train_val_ids: Iterable[str],
    test_ids: Iterable[str],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Construct the complete nih_index DataFrame from raw Data_Entry_2017 table."""
    required_cols = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required_cols - set(entry_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in NIH CSV: {sorted(missing)}")

    base = pd.DataFrame(
        {
            "image_id": entry_df["Image Index"].astype(str),
            "patient_id": entry_df["Patient ID"],
        },
        index=entry_df.index,
    )
    base["split"] = assign_patient_splits(
        base,
        train_val_ids=train_val_ids,
        test_ids=test_ids,
        val_fraction=val_fraction,
        seed=seed,
    )
    label_df = encode_finding_labels(entry_df["Finding Labels"])
    out = pd.concat([base, label_df], axis=1).reset_index(drop=True)
    out["npy_row"] = np.arange(len(out), dtype=np.int64)

    ordered_cols = ["image_id", "patient_id", "split", *NIH_LABELS, "npy_row"]
    return out[ordered_cols]


def summarize_nih_index(index_df: pd.DataFrame) -> str:
    """Format per-split image counts, patient counts, and per-label positive counts."""
    validate_no_patient_overlap(index_df["patient_id"], index_df["split"])
    lines = [
        f"Total images: {len(index_df)}",
        f"Total unique patients: {index_df['patient_id'].nunique()}",
    ]
    for split_name in SPLIT_ORDER:
        sub = index_df[index_df["split"] == split_name]
        lines.append(
            f"\n[{split_name}] images={len(sub)}, patients={sub['patient_id'].nunique()}"
        )
        for label in NIH_LABELS:
            lines.append(f"  {label}: {int(sub[label].sum())}")
    lines.append("\nPatient overlap check: PASSED (0 patients shared across splits).")
    return "\n".join(lines)


def build_nih_index(
    nih_raw: str | Path,
    work_dir: str | Path,
    seed: int = DEFAULT_SEED,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> Path:
    """Load NIH CSV + split lists, build nih_index.csv in work_dir, and print summary."""
    nih_dir = Path(nih_raw)
    csv_path = nih_dir / "Data_Entry_2017.csv"
    train_val_path = nih_dir / "train_val_list.txt"
    test_path = nih_dir / "test_list.txt"

    entry_df = pd.read_csv(csv_path)
    train_val_ids = read_split_list(train_val_path)
    test_ids = read_split_list(test_path)

    index_df = build_nih_index_df(
        entry_df,
        train_val_ids=train_val_ids,
        test_ids=test_ids,
        val_fraction=val_fraction,
        seed=seed,
    )

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nih_index.csv"
    index_df.to_csv(out_path, index=False)

    print(f"Wrote {out_path}")
    print(summarize_nih_index(index_df))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build nih_index.csv with official test split and 90/10 patient-level train/val split."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional paths.yaml profile override (defaults to P60_PROFILE or 'local').",
    )
    parser.add_argument(
        "--nih-raw",
        type=str,
        default=None,
        help="Optional override for paths.nih_raw from configs/paths.yaml.",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Optional override for paths.work_dir from configs/paths.yaml.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for 90/10 patient split (default: 42).",
    )
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    nih_raw = args.nih_raw or paths["nih_raw"]
    work_dir = args.work_dir or paths["work_dir"]

    build_nih_index(nih_raw=nih_raw, work_dir=work_dir, seed=args.seed)


if __name__ == "__main__":
    main()
