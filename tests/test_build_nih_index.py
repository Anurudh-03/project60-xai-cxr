import pandas as pd
import pytest

from src.constants import NIH_LABELS
from src.data.build_nih_index import assign_patient_splits, build_nih_index_df


def _make_fake_entry_df() -> tuple[pd.DataFrame, list[str], list[str]]:
    # 10 train_val patients (patients 1..10, 2 images each) + 2 test patients (11, 12)
    rows = []
    train_val_ids = []
    test_ids = []

    for pid in range(1, 11):
        for k in range(2):
            img_id = f"{pid:08d}_{k:03d}.png"
            labels = "No Finding" if (pid + k) % 2 == 0 else "Cardiomegaly|Effusion"
            rows.append(
                {
                    "Image Index": img_id,
                    "Finding Labels": labels,
                    "Patient ID": pid,
                }
            )
            train_val_ids.append(img_id)

    for pid in (11, 12):
        img_id = f"{pid:08d}_000.png"
        rows.append(
            {
                "Image Index": img_id,
                "Finding Labels": "Atelectasis|Hernia",
                "Patient ID": pid,
            }
        )
        test_ids.append(img_id)

    return pd.DataFrame(rows), train_val_ids, test_ids


def test_patient_split_keeps_patients_together_and_disjoint() -> None:
    entry_df, train_val_ids, test_ids = _make_fake_entry_df()
    index_df = build_nih_index_df(entry_df, train_val_ids, test_ids, val_fraction=0.1, seed=42)

    expected_cols = ["image_id", "patient_id", "split", *NIH_LABELS, "npy_row"]
    assert list(index_df.columns) == expected_cols
    assert list(index_df["npy_row"]) == list(range(len(entry_df)))

    # Test split must match test_list.txt exactly.
    assert set(index_df.loc[index_df["split"] == "test", "image_id"]) == set(test_ids)

    # Every patient must belong to a single split (train, val, or test).
    splits_per_patient = index_df.groupby("patient_id")["split"].nunique()
    assert (splits_per_patient == 1).all()

    # Deterministic 90/10 split of 10 train_val patients -> 9 train, 1 val.
    assert index_df.loc[index_df["split"] == "train", "patient_id"].nunique() == 9
    assert index_df.loc[index_df["split"] == "val", "patient_id"].nunique() == 1
    assert index_df.loc[index_df["split"] == "test", "patient_id"].nunique() == 2

    # Check label encoding for 'No Finding' and multi-label pipe strings.
    row_no_finding = index_df[index_df["image_id"] == "00000001_001.png"].iloc[0]
    assert sum(int(row_no_finding[lbl]) for lbl in NIH_LABELS) == 0

    row_multi = index_df[index_df["image_id"] == "00000001_000.png"].iloc[0]
    assert int(row_multi["Cardiomegaly"]) == 1
    assert int(row_multi["Effusion"]) == 1
    assert sum(int(row_multi[lbl]) for lbl in NIH_LABELS) == 2

    # Re-running with same seed produces identical splits.
    index_df_2 = build_nih_index_df(entry_df, train_val_ids, test_ids, val_fraction=0.1, seed=42)
    assert index_df["split"].tolist() == index_df_2["split"].tolist()


def test_patient_split_raises_on_patient_leakage() -> None:
    df = pd.DataFrame(
        {
            "image_id": ["a.png", "b.png", "c.png"],
            "patient_id": [1, 1, 2],
        }
    )
    with pytest.raises(ValueError, match="Patient leakage"):
        assign_patient_splits(df, train_val_ids=["a.png", "c.png"], test_ids=["b.png"], seed=42)
