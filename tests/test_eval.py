import numpy as np
import pandas as pd
import pytest
import torch

from src.constants import NIH_LABELS, SHARED_TARGETS
from src.eval.calibrate import calibrate_models, optimal_youden_threshold
from src.eval.evaluate_all import evaluate_datasets
from src.eval.metrics import (
    bootstrap_ci,
    expected_calibration_error,
    mean_auroc,
    per_label_auprc,
    per_label_auroc,
)
from src.eval.predict import nih_probs_to_shared, predict_logits
from src.models.factory import create_model


def test_metrics_hand_computed_perfect_random_and_single_class() -> None:
    # Perfect predictions on columns 0 and 1; column 2 has only positives (skipped).
    y_true = np.array(
        [
            [1, 0, 1],
            [0, 1, 1],
            [1, 0, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )
    y_prob = np.array(
        [
            [0.9, 0.1, 0.7],
            [0.1, 0.9, 0.3],
            [0.8, 0.2, 0.6],
            [0.2, 0.8, 0.4],
        ],
        dtype=np.float64,
    )
    aurocs = per_label_auroc(y_true, y_prob)
    assert aurocs[0] == pytest.approx(1.0)
    assert aurocs[1] == pytest.approx(1.0)
    assert np.isnan(aurocs[2])
    assert mean_auroc(y_true, y_prob) == pytest.approx(1.0)

    auprcs = per_label_auprc(y_true, y_prob)
    assert auprcs[0] == pytest.approx(1.0)
    assert auprcs[1] == pytest.approx(1.0)
    assert np.isnan(auprcs[2])

    # Symmetric random-rank predictions -> AUROC = 0.5 exactly.
    y_rand_true = np.array([[1], [1], [0], [0]], dtype=np.float64)
    y_rand_prob = np.array([[0.8], [0.2], [0.8], [0.2]], dtype=np.float64)
    assert per_label_auroc(y_rand_true, y_rand_prob)[0] == pytest.approx(0.5)

    # Hand-computed ECE: perfect 0/1 probabilities -> ECE = 0.0; constant 0.7 on 50% pos -> 0.2.
    assert expected_calibration_error(np.array([0, 1, 0, 1]), np.array([0.0, 1.0, 0.0, 1.0])) == pytest.approx(0.0)
    assert expected_calibration_error(np.array([0, 1, 0, 1]), np.array([0.7, 0.7, 0.7, 0.7])) == pytest.approx(0.2)


def test_bootstrap_ci_unpaired_and_grouped() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1], dtype=np.float64)
    y_prob = np.clip(y_true * 0.7 + rng.uniform(0.0, 0.3, size=len(y_true)), 0.0, 1.0)

    lo, hi = bootstrap_ci(lambda yt, yp: float(np.mean(yp)), y_true, y_prob, n=200, seed=42)
    assert lo < float(np.mean(y_prob)) < hi

    groups = np.array(["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"])
    glo, ghi = bootstrap_ci(
        lambda yt, yp: float(np.mean(yp)), y_true, y_prob, n=200, seed=42, groups=groups
    )
    assert glo <= ghi


def test_calibration_youden_and_shared_nodule_mass_max() -> None:
    probs_14 = np.zeros((2, 14), dtype=np.float32)
    nodule_idx = NIH_LABELS.index("Nodule")
    mass_idx = NIH_LABELS.index("Mass")
    probs_14[0, nodule_idx] = 0.2
    probs_14[0, mass_idx] = 0.85
    probs_14[1, nodule_idx] = 0.7
    probs_14[1, mass_idx] = 0.3
    shared = nih_probs_to_shared(probs_14)
    nm_idx = list(SHARED_TARGETS.keys()).index("Nodule/Mass")
    assert shared.shape == (2, 9)
    assert shared[0, nm_idx] == pytest.approx(0.85)
    assert shared[1, nm_idx] == pytest.approx(0.7)

    thr = optimal_youden_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.7, 0.9]))
    assert 0.3 < thr <= 0.7

    rng = np.random.default_rng(42)
    val_labels = rng.integers(0, 2, size=(40, 14)).astype(np.float32)
    val_logits = (val_labels * 2.0 - 1.0) * 5.0
    calib = calibrate_models(
        {"densenet121": val_logits, "swin_tiny": val_logits, "efficientnet_b3": val_logits},
        val_labels,
        runs=["densenet121", "swin_tiny", "efficientnet_b3"],
    )
    assert set(calib["temperatures"].keys()) == {"densenet121", "swin_tiny", "efficientnet_b3"}
    assert len(calib["thresholds"]) == 9


def test_evaluate_datasets_outputs_expected_tables_and_columns() -> None:
    rng = np.random.default_rng(42)
    n_nih, n_vin = 12, 10
    nih_labels = rng.integers(0, 2, size=(n_nih, 14)).astype(np.float32)
    vin_labels = rng.integers(0, 2, size=(n_vin, 9)).astype(np.int64)
    nih_logits = (nih_labels * 2 - 1) * 1.5
    vin_logits = rng.normal(size=(n_vin, 14)).astype(np.float32)

    runs = ["densenet121", "swin_tiny", "efficientnet_b3"]
    df_shared, df_14, vin_long, nih_long = evaluate_datasets(
        nih_test_logits_by_run={r: nih_logits for r in runs},
        nih_test_labels_14=nih_labels,
        nih_test_ids=[f"nih_{i}.png" for i in range(n_nih)],
        vin_logits_by_run={r: vin_logits for r in runs},
        vin_labels_shared=vin_labels,
        vin_ids=[f"vin_{i}" for i in range(n_vin)],
        temperatures={r: 1.0 for r in runs},
        runs=runs,
        n_boot=20,
        seed=42,
    )
    assert list(df_shared.columns) == [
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
    ]
    assert len(df_shared) == 9 * 4 * 2
    assert len(df_14) == 14 * 4
    assert list(vin_long.columns) == [
        "image_id",
        "target",
        "label",
        "p_densenet",
        "p_swin",
        "p_effnet",
        "ens_prob",
    ]
    assert len(vin_long) == n_vin * 9
    assert len(nih_long) == n_nih * 9


def test_predict_logits_from_saved_checkpoint(tmp_path) -> None:
    arr = np.zeros((3, 224, 224), dtype=np.uint8)
    npy_path = tmp_path / "vin_224.npy"
    np.save(npy_path, arr)
    idx_path = tmp_path / "vin_index.csv"
    pd.DataFrame({"image_id": ["a", "b", "c"], "npy_row": [0, 1, 2]}).to_csv(idx_path, index=False)

    model = create_model("densenet121", num_classes=14, pretrained=False)
    ckpt_dir = tmp_path / "results" / "checkpoints" / "densenet121"
    ckpt_dir.mkdir(parents=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "config": {"timm_name": "densenet121"}},
        ckpt_dir / "best.pt",
    )
    logits = predict_logits(
        model_run="densenet121",
        npy_path=npy_path,
        index_csv=idx_path,
        split=None,
        batch_size=2,
        results_dir=tmp_path / "results",
        num_workers=0,
    )
    assert logits.shape == (3, 14)
    assert logits.dtype == np.float32
