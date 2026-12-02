import numpy as np
import pandas as pd
import pytest

from scripts.make_sample_grid import compute_npy_stats, make_sample_grid
from src.constants import NIH_LABELS, SHARED_TARGETS


def test_make_sample_grid_and_chunked_stats(tmp_path) -> None:
    rng = np.random.default_rng(42)
    nih_arr = rng.integers(0, 256, size=(6, 224, 224), dtype=np.uint8)
    vin_arr = rng.integers(0, 256, size=(5, 224, 224), dtype=np.uint8)

    nih_npy = tmp_path / "nih_224.npy"
    vin_npy = tmp_path / "vin_224.npy"
    np.save(nih_npy, nih_arr)
    np.save(vin_npy, vin_arr)

    nih_rows = []
    for i in range(6):
        row = {"image_id": f"nih_{i}.png", "patient_id": i, "split": "train", "npy_row": i}
        for lbl in NIH_LABELS:
            row[lbl] = 1 if (i % 2 == 0 and lbl == "Cardiomegaly") else 0
        nih_rows.append(row)
    nih_idx = tmp_path / "nih_index.csv"
    pd.DataFrame(nih_rows).to_csv(nih_idx, index=False)

    vin_rows = []
    for i in range(5):
        row = {"image_id": f"vin_{i}", "npy_row": i}
        for t in SHARED_TARGETS:
            row[t] = 1 if (i == 1 and t == "Pneumothorax") else 0
        vin_rows.append(row)
    vin_idx = tmp_path / "vin_index.csv"
    pd.DataFrame(vin_rows).to_csv(vin_idx, index=False)

    out_png = tmp_path / "figures" / "sample_grid.png"
    saved_path, stats = make_sample_grid(
        nih_npy_path=nih_npy,
        nih_index_path=nih_idx,
        vin_npy_path=vin_npy,
        vin_index_path=vin_idx,
        output_path=out_png,
        seed=42,
        chunk_rows=2,
    )

    assert saved_path.is_file()
    assert saved_path.stat().st_size > 0

    nih_mean, nih_std = compute_npy_stats(nih_npy, chunk_rows=2)
    assert nih_mean == pytest.approx(float(nih_arr.mean()), abs=1e-4)
    assert nih_std == pytest.approx(float(nih_arr.std()), abs=1e-4)
    assert stats["vin_224"][0] == pytest.approx(float(vin_arr.mean()), abs=1e-4)
    assert stats["vin_224"][1] == pytest.approx(float(vin_arr.std()), abs=1e-4)
