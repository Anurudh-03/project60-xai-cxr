import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.analysis.make_subsets import build_subsets
from src.constants import SHARED_TARGETS
from src.signals.signals import (
    compute_signals_for_batch,
    discriminativeness_score,
    localisation_score,
    spearman_torch,
)
from src.xai.cam import CamExplainer, sanity_check_randomisation


class TinyConvNet(nn.Module):
    def __init__(self, num_classes: int = 14) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def test_cam_explainer_shape_range_and_sanity_on_cpu() -> None:
    model = TinyConvNet(num_classes=14)
    xb = torch.randn(2, 3, 224, 224)

    for method in ("gradcampp", "hirescam", "layercam"):
        explainer = CamExplainer(model, method=method)
        maps = explainer(xb, [0, 3])
        assert maps.shape == (2, 224, 224)
        assert maps.dtype == np.float32
        assert float(maps.min()) >= 0.0
        assert float(maps.max()) <= 1.0 + 1e-6

    rho = sanity_check_randomisation(model, xb, class_idx=0, method="gradcampp")
    assert isinstance(rho, float)


def test_spearman_torch_matches_scipy_with_ties() -> None:
    from scipy.stats import spearmanr

    a = torch.tensor([[0.0, 0.0, 1.0, 2.0, 2.0, 5.0], [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]])
    b = torch.tensor([[0.0, 1.0, 0.0, 2.0, 4.0, 3.0], [2.0, 1.0, 5.0, 1.0, 4.0, 8.0]])
    got = spearman_torch(a, b).numpy()
    exp0 = spearmanr(a[0].numpy(), b[0].numpy()).statistic
    exp1 = spearmanr(a[1].numpy(), b[1].numpy()).statistic
    assert got[0] == pytest.approx(exp0, abs=1e-5)
    assert got[1] == pytest.approx(exp1, abs=1e-5)


def test_localisation_and_discriminativeness_formulas() -> None:
    mask = np.zeros((10, 10), dtype=np.float32)
    mask[2:6, 2:6] = 1.0

    inside_map = np.zeros((10, 10), dtype=np.float32)
    inside_map[3:5, 3:5] = 1.0
    assert localisation_score(inside_map, mask) == pytest.approx(1.0)

    outside_map = np.zeros((10, 10), dtype=np.float32)
    outside_map[0:2, 0:2] = 1.0
    assert localisation_score(outside_map, mask) == pytest.approx(0.0)

    t_map = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert discriminativeness_score(t_map, [t_map, -t_map]) == pytest.approx(0.0, abs=1e-5)
    assert discriminativeness_score(t_map, [-t_map]) == pytest.approx(2.0, abs=1e-5)


def test_compute_signals_for_batch_columns_and_ranges() -> None:
    model = TinyConvNet(num_classes=14)
    rng = np.random.default_rng(42)
    imgs_u8 = rng.integers(0, 256, size=(2, 224, 224), dtype=np.uint8)
    masks = np.zeros((2, 224, 224), dtype=np.float32)
    masks[:, 40:180, 40:180] = 1.0

    df = compute_signals_for_batch(
        model=model,
        images_uint8=imgs_u8,
        image_ids=["img_0", "img_1"],
        npy_rows=[0, 1],
        thoracic_masks=masks,
        batch_size=2,
    )
    assert list(df.columns) == [
        "image_id",
        "target",
        "stability",
        "agreement",
        "localisation",
        "discriminativeness",
    ]
    assert len(df) == 2 * len(SHARED_TARGETS)
    assert (df["localisation"].between(0.0, 1.0)).all()


def test_make_subsets_guarantees_positives_and_b_slice() -> None:
    rows = []
    for i in range(60):
        row = {"image_id": f"v_{i}", "npy_row": i}
        for j, target in enumerate(SHARED_TARGETS.keys()):
            row[target] = 1 if (i % 9 == j and i < 36) else 0
        rows.append(row)
    vin_df = pd.DataFrame(rows)

    a_df, b_df, a_full = build_subsets(vin_df, n_a=30, n_b=10, min_pos_per_target=3, seed=42)
    assert len(a_df) == 30
    assert len(b_df) == 10
    assert b_df["image_id"].tolist() == a_df["image_id"].iloc[:10].tolist()
    for target in SHARED_TARGETS:
        assert int(a_full[target].sum()) >= 3
