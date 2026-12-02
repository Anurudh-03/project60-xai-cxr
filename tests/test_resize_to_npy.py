import cv2
import numpy as np
import pandas as pd
import pytest

from src.constants import SHARED_TARGETS
from src.data.resize_to_npy import (
    build_vin_index_and_boxes,
    run_nih_mode,
    run_vin_mode,
    scale_box_to_224,
)


def test_scale_box_to_224_non_square_and_clamping() -> None:
    # Original width=2000, height=1000 -> sx = 224/2000 = 0.112, sy = 224/1000 = 0.224
    scaled = scale_box_to_224((100.0, 250.0, 1000.0, 750.0), orig_width=2000, orig_height=1000)
    assert scaled == pytest.approx([11.2, 56.0, 112.0, 168.0], abs=1e-4)

    # Out-of-bounds coordinates are clamped to [0, 224].
    clamped = scale_box_to_224((-50.0, 10.0, 2500.0, 1200.0), orig_width=2000, orig_height=1000)
    assert clamped == pytest.approx([0.0, 2.24, 224.0, 224.0], abs=1e-4)

    with pytest.raises(ValueError, match="must be positive"):
        scale_box_to_224((0.0, 0.0, 10.0, 10.0), orig_width=0, orig_height=1000)


def test_build_vin_index_and_boxes_consensus_and_any_rad_boxes() -> None:
    train_df = pd.DataFrame(
        [
            # img_a: 2 distinct rads annotate Cardiomegaly -> 1; 1 rad annotates Atelectasis -> 0
            {
                "image_id": "img_a",
                "class_name": "Cardiomegaly",
                "rad_id": "R1",
                "x_min": 100.0,
                "y_min": 100.0,
                "x_max": 500.0,
                "y_max": 500.0,
            },
            {
                "image_id": "img_a",
                "class_name": "Cardiomegaly",
                "rad_id": "R2",
                "x_min": 110.0,
                "y_min": 110.0,
                "x_max": 510.0,
                "y_max": 510.0,
            },
            {
                "image_id": "img_a",
                "class_name": "Atelectasis",
                "rad_id": "R1",
                "x_min": 200.0,
                "y_min": 200.0,
                "x_max": 400.0,
                "y_max": 400.0,
            },
            # img_b: same rad R1 annotates Pneumothorax twice -> only 1 distinct rad -> 0
            {
                "image_id": "img_b",
                "class_name": "Pneumothorax",
                "rad_id": "R1",
                "x_min": 50.0,
                "y_min": 50.0,
                "x_max": 150.0,
                "y_max": 150.0,
            },
            {
                "image_id": "img_b",
                "class_name": "Pneumothorax",
                "rad_id": "R1",
                "x_min": 60.0,
                "y_min": 60.0,
                "x_max": 160.0,
                "y_max": 160.0,
            },
            # img_c: only 'No finding' -> all zeros, no boxes
            {
                "image_id": "img_c",
                "class_name": "No finding",
                "rad_id": "R3",
                "x_min": float("nan"),
                "y_min": float("nan"),
                "x_max": float("nan"),
                "y_max": float("nan"),
            },
        ]
    )
    orig_sizes = {
        "img_a": (1000.0, 1000.0),
        "img_b": (448.0, 448.0),
        "img_c": (1000.0, 1000.0),
    }

    index_df, boxes = build_vin_index_and_boxes(train_df, orig_sizes=orig_sizes, target_size=224)

    assert list(index_df.columns) == ["image_id", "npy_row", *SHARED_TARGETS.keys()]
    assert index_df["npy_row"].tolist() == [0, 1, 2]

    row_a = index_df[index_df["image_id"] == "img_a"].iloc[0]
    assert int(row_a["Cardiomegaly"]) == 1
    assert int(row_a["Atelectasis"]) == 0

    row_b = index_df[index_df["image_id"] == "img_b"].iloc[0]
    assert int(row_b["Pneumothorax"]) == 0

    row_c = index_df[index_df["image_id"] == "img_c"].iloc[0]
    assert sum(int(row_c[t]) for t in SHARED_TARGETS) == 0

    # Boxes include annotations from ANY radiologist (even single-radiologist Atelectasis & Pneumothorax).
    assert len(boxes["img_a"]["Cardiomegaly"]) == 2
    assert len(boxes["img_a"]["Atelectasis"]) == 1
    assert boxes["img_a"]["Atelectasis"][0] == pytest.approx([44.8, 44.8, 89.6, 89.6], abs=1e-4)
    assert len(boxes["img_b"]["Pneumothorax"]) == 2
    assert boxes["img_b"]["Pneumothorax"][0] == pytest.approx([25.0, 25.0, 75.0, 75.0], abs=1e-4)
    assert "img_c" not in boxes


def test_run_nih_mode_writes_memmap_and_errors_on_missing(tmp_path) -> None:
    nih_raw = tmp_path / "nih_raw"
    (nih_raw / "images_001" / "images").mkdir(parents=True)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    img = np.full((300, 300), 128, dtype=np.uint8)
    cv2.imwrite(str(nih_raw / "images_001" / "images" / "a.png"), img)
    cv2.imwrite(str(nih_raw / "images_001" / "images" / "b.png"), img)

    pd.DataFrame(
        [
            {"image_id": "a.png", "patient_id": 1, "split": "train", "npy_row": 0},
            {"image_id": "b.png", "patient_id": 2, "split": "val", "npy_row": 1},
        ]
    ).to_csv(work_dir / "nih_index.csv", index=False)

    out_npy = run_nih_mode(nih_raw=nih_raw, work_dir=work_dir, workers=2, chunk_size=1)
    arr = np.load(out_npy, mmap_mode="r")
    assert arr.shape == (2, 224, 224)
    assert arr.dtype == np.uint8
    assert int(arr[0, 0, 0]) == 128
    del arr

    # Missing PNG raises FileNotFoundError.
    pd.DataFrame(
        [{"image_id": "missing.png", "patient_id": 3, "split": "test", "npy_row": 0}]
    ).to_csv(work_dir / "nih_index.csv", index=False)
    with pytest.raises(FileNotFoundError, match="missing"):
        run_nih_mode(nih_raw=nih_raw, work_dir=work_dir, workers=1)


def test_run_vin_mode_stops_when_orig_sizes_missing(tmp_path) -> None:
    vin_raw = tmp_path / "vin_raw"
    (vin_raw / "train").mkdir(parents=True)
    work_dir = tmp_path / "work"

    cv2.imwrite(str(vin_raw / "train" / "x1.png"), np.zeros((256, 256), dtype=np.uint8))
    pd.DataFrame(
        [
            {
                "image_id": "x1",
                "class_name": "Cardiomegaly",
                "rad_id": "R1",
                "x_min": 10.0,
                "y_min": 20.0,
                "x_max": 100.0,
                "y_max": 200.0,
            }
        ]
    ).to_csv(vin_raw / "train.csv", index=False)

    # No train_meta.csv -> must stop and NOT write vin_boxes_224.json.
    with pytest.raises(SystemExit):
        run_vin_mode(vin_raw=vin_raw, work_dir=work_dir, workers=1)
    assert not (work_dir / "vin_boxes_224.json").exists()

