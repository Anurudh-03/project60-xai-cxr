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
from src.xai.lime_shap import (
    LIME_SHAP_COLUMNS,
    compute_lime_shap_for_batch,
    lime_explanation_to_map,
    spearman_map_pair,
    top_fraction_iou,
)
import src.xai.run_lime_shap as run_lime_shap_mod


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


def test_lime_positive_weights_and_top_fraction_iou() -> None:
    class _FakeExp:
        segments = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]], dtype=np.int64)
        local_exp = {2: [(0, -0.8), (1, 0.25), (2, 0.50), (3, 0.0)]}

    lime_map = lime_explanation_to_map(_FakeExp(), class_idx=2)
    assert lime_map.dtype == np.float32
    assert lime_map[0, 0] == pytest.approx(0.0)
    assert lime_map[0, 2] == pytest.approx(0.5)
    assert lime_map[2, 0] == pytest.approx(1.0)
    assert lime_map[2, 2] == pytest.approx(0.0)

    m1 = np.zeros((10, 10), dtype=np.float32)
    m1[0:4, 0:5] = 1.0  # 20% pixels
    m2 = np.zeros((10, 10), dtype=np.float32)
    m2[6:10, 5:10] = 1.0  # disjoint 20% pixels
    assert top_fraction_iou(m1, m1, top_fraction=0.20) == pytest.approx(1.0)
    assert top_fraction_iou(m1, m2, top_fraction=0.20) == pytest.approx(0.0)
    assert top_fraction_iou(np.zeros((10, 10)), m1, top_fraction=0.20) == pytest.approx(0.0)

    g = np.arange(100, dtype=np.float32).reshape(10, 10)
    assert spearman_map_pair(g, g) == pytest.approx(1.0, abs=1e-5)
    assert spearman_map_pair(g, -g) == pytest.approx(-1.0, abs=1e-5)


def test_compute_lime_shap_for_batch_on_cpu() -> None:
    model = TinyConvNet(num_classes=14).eval()
    rng = np.random.default_rng(42)
    imgs_u8 = rng.integers(0, 256, size=(2, 224, 224), dtype=np.uint8)
    bg_norm = torch.randn(4, 3, 224, 224)

    df, maps = compute_lime_shap_for_batch(
        model=model,
        images_uint8=imgs_u8,
        image_ids=["v_0", "v_1"],
        npy_rows=[0, 1],
        primary_targets=["Cardiomegaly", "Nodule/Mass"],
        class_indices=[1, 4],
        background_norm=bg_norm,
        num_samples=15,
        lime_batch_size=10,
        shap_nsamples=4,
        seed=42,
    )
    assert tuple(df.columns) == LIME_SHAP_COLUMNS
    assert len(df) == 2
    assert (df["seconds_lime"] >= 0.0).all()
    assert (df["seconds_shap"] >= 0.0).all()
    for col in ("iou_lime_gc", "iou_shap_gc", "iou_lime_shap"):
        assert df[col].between(0.0, 1.0).all()
    for key in ("gradcampp", "lime", "shap"):
        assert maps[key].shape == (2, 224, 224)
        assert maps[key].dtype == np.float32
        assert float(maps[key].min()) >= 0.0
        assert float(maps[key].max()) <= 1.0 + 1e-6


def test_run_lime_shap_pipeline_and_resume(tmp_path, monkeypatch) -> None:
    from src.constants import NIH_LABELS

    rng = np.random.default_rng(42)
    nih_npy = tmp_path / "nih_224.npy"
    vin_npy = tmp_path / "vin_224.npy"
    nih_idx = tmp_path / "nih_index.csv"
    vin_idx = tmp_path / "vin_index.csv"
    results_dir = tmp_path / "results"
    (results_dir / "subsets").mkdir(parents=True)
    (results_dir / "preds").mkdir(parents=True)

    np.save(nih_npy, rng.integers(0, 256, size=(6, 224, 224), dtype=np.uint8))
    np.save(vin_npy, rng.integers(0, 256, size=(4, 224, 224), dtype=np.uint8))

    nih_rows = []
    for i in range(6):
        row = {"image_id": f"n_{i}", "npy_row": i, "split": "train"}
        for lbl in NIH_LABELS:
            row[lbl] = 0
        nih_rows.append(row)
    pd.DataFrame(nih_rows).to_csv(nih_idx, index=False)

    vin_rows = []
    pred_rows = []
    targets = list(SHARED_TARGETS.keys())
    for i in range(4):
        img_id = f"v_{i}"
        vin_rows.append({"image_id": img_id, "npy_row": i})
        for j, t in enumerate(targets):
            ens_prob = 0.9 if j == (i % len(targets)) else 0.1
            pred_rows.append({"image_id": img_id, "target": t, "ens_prob": ens_prob})
    pd.DataFrame(vin_rows).to_csv(vin_idx, index=False)
    pd.DataFrame({"image_id": [f"v_{i}" for i in range(4)]}).to_csv(
        results_dir / "subsets" / "B.csv", index=False
    )
    pd.DataFrame(pred_rows).to_csv(
        results_dir / "preds" / "external_predictions.csv.gz", index=False, compression="gzip"
    )

    fake_paths = {
        "nih_224": str(nih_npy),
        "nih_index": str(nih_idx),
        "vin_224": str(vin_npy),
        "vin_index": str(vin_idx),
        "work_dir": str(tmp_path),
        "results_dir": str(results_dir),
    }
    monkeypatch.setattr(run_lime_shap_mod, "load_paths", lambda profile=None: fake_paths)
    monkeypatch.setattr(
        run_lime_shap_mod,
        "load_model_from_checkpoint",
        lambda run_name, results_dir=None, device=None: (TinyConvNet(num_classes=14).eval(), {}),
    )

    out_csv = run_lime_shap_mod.run_lime_shap_pipeline(
        chunk_size=2,
        batch_size=2,
        num_samples=12,
        lime_batch_size=6,
        shap_nsamples=3,
        n_bg=3,
        n_save_maps=2,
        seed=42,
    )
    assert out_csv.is_file()
    df_out = pd.read_csv(out_csv)
    assert list(df_out.columns) == list(LIME_SHAP_COLUMNS)
    assert len(df_out) == 4
    assert df_out["target"].tolist() == [targets[i] for i in range(4)]

    npz_path = results_dir / "signals" / "lime_shap_B_maps20.npz"
    assert npz_path.is_file()
    with np.load(npz_path) as data:
        assert data["image_ids"].tolist() == ["v_0", "v_1"]
        assert data["lime"].shape == (2, 224, 224)
        assert data["shap"].shape == (2, 224, 224)
        assert data["gradcampp"].shape == (2, 224, 224)

    # Verify resume skips chunk 000 cleanly when only chunk 001 is deleted.
    calls = {"count": 0}
    orig_compute = run_lime_shap_mod.compute_lime_shap_for_batch

    def _counting_compute(*args, **kwargs):
        calls["count"] += 1
        return orig_compute(*args, **kwargs)

    (results_dir / "signals" / "chunk_lime_shap_001.csv.gz").unlink()
    monkeypatch.setattr(run_lime_shap_mod, "compute_lime_shap_for_batch", _counting_compute)
    out_csv_resumed = run_lime_shap_mod.run_lime_shap_pipeline(
        chunk_size=2,
        batch_size=2,
        num_samples=12,
        lime_batch_size=6,
        shap_nsamples=3,
        n_bg=3,
        n_save_maps=2,
        seed=42,
    )
    assert calls["count"] == 1
    assert len(pd.read_csv(out_csv_resumed)) == 4


def test_cam_explainer_releases_hooks_and_grads_between_batches() -> None:
    model = TinyConvNet(num_classes=14).eval()
    xb = torch.randn(3, 3, 224, 224)

    for method in ("gradcampp", "hirescam", "layercam"):
        explainer = CamExplainer(model, method=method)
        _ = explainer(xb, [0, 1, 2])
        for mod in model.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._backward_hooks) == 0
        for p in model.parameters():
            assert p.grad is None

    rng = np.random.default_rng(42)
    imgs_u8 = rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
    masks = np.ones((3, 224, 224), dtype=np.float32)
    _ = compute_signals_for_batch(
        model=model,
        images_uint8=imgs_u8,
        image_ids=["i0", "i1", "i2"],
        npy_rows=[0, 1, 2],
        thoracic_masks=masks,
        batch_size=2,
    )
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
    for p in model.parameters():
        assert p.grad is None


def test_run_signals_default_batch_size_by_model(tmp_path, monkeypatch) -> None:
    import src.signals.run_signals as run_signals_mod

    assert run_signals_mod.MODEL_DEFAULT_BATCH_SIZE["swin"] == 16
    assert run_signals_mod.MODEL_DEFAULT_BATCH_SIZE["densenet"] == 32

    seen_batches: list[int] = []
    vin_npy = tmp_path / "vin_224.npy"
    vin_idx = tmp_path / "vin_index.csv"
    results_dir = tmp_path / "results"
    (results_dir / "subsets").mkdir(parents=True)
    np.save(vin_npy, np.zeros((4, 224, 224), dtype=np.uint8))
    pd.DataFrame({"image_id": [f"v_{i}" for i in range(4)], "npy_row": list(range(4))}).to_csv(
        vin_idx, index=False
    )
    pd.DataFrame({"image_id": [f"v_{i}" for i in range(4)]}).to_csv(
        results_dir / "subsets" / "A.csv", index=False
    )
    fake_paths = {
        "vin_224": str(vin_npy),
        "vin_index": str(vin_idx),
        "work_dir": str(tmp_path),
        "results_dir": str(results_dir),
    }

    class _DummySeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

    monkeypatch.setattr(run_signals_mod, "load_paths", lambda profile=None: fake_paths)
    monkeypatch.setattr(
        run_signals_mod,
        "load_model_from_checkpoint",
        lambda run_name, results_dir=None, device=None: (TinyConvNet(num_classes=14).eval(), {}),
    )
    monkeypatch.setattr(run_signals_mod, "load_thoracic_segmenter", lambda device=None: _DummySeg())
    monkeypatch.setattr(
        run_signals_mod,
        "predict_thoracic_masks",
        lambda imgs_u8, seg_model, batch_size=32: seen_batches.append(batch_size)
        or np.ones_like(imgs_u8, dtype=np.float32),
    )
    monkeypatch.setattr(
        run_signals_mod,
        "compute_signals_for_batch",
        lambda model, images_uint8, image_ids, npy_rows, thoracic_masks, batch_size=32: seen_batches.append(
            batch_size
        )
        or pd.DataFrame(
            [
                {
                    "image_id": img_id,
                    "target": t,
                    "stability": 0.5,
                    "agreement": 0.5,
                    "localisation": 0.5,
                    "discriminativeness": 0.5,
                }
                for img_id in image_ids
                for t in SHARED_TARGETS
            ]
        ),
    )

    run_signals_mod.run_signals_pipeline(model_key="swin", chunk_size=4)
    assert seen_batches == [16, 16]

    seen_batches.clear()
    (results_dir / "signals" / "chunk_swin_000.csv.gz").unlink()
    run_signals_mod.run_signals_pipeline(model_key="swin", chunk_size=4, batch_size=8)
    assert seen_batches == [8, 8]


def test_swin_cam_target_layer_uses_last_block_norm1_and_spatial_grads() -> None:
    from src.models.factory import create_model
    from src.xai.cam import resolve_cam_target_and_reshape

    swin = create_model("swin_tiny_patch4_window7_224", num_classes=14, pretrained=False).eval()
    layers, reshape_fn = resolve_cam_target_and_reshape(swin)
    assert layers[0] is swin.layers[-1].blocks[-1].norm1
    assert layers[0] is not swin.norm
    assert reshape_fn is not None

    xb = torch.randn(2, 3, 224, 224)
    exp = CamExplainer(swin, method="gradcampp")
    maps = exp(xb, [0, 3])
    assert maps.shape == (2, 224, 224)
    assert float(maps.max()) <= 1.0 + 1e-6
    assert float(maps.reshape(2, -1).std(axis=1).min()) > 0.0


def test_compute_signals_for_single_target_matches_batch() -> None:
    from src.signals.signals import compute_signals_for_single_target

    model = TinyConvNet(num_classes=14).eval()
    rng = np.random.default_rng(42)
    img_u8 = rng.integers(0, 256, size=(224, 224), dtype=np.uint8)
    mask = np.zeros((224, 224), dtype=np.float32)
    mask[30:190, 30:190] = 1.0

    batch_df = compute_signals_for_batch(
        model=model,
        images_uint8=img_u8[None, :, :],
        image_ids=["img_0"],
        npy_rows=[0],
        thoracic_masks=mask[None, :, :],
        batch_size=1,
    )
    single_dict, gc_map = compute_signals_for_single_target(
        model=model,
        image_uint8=img_u8,
        target="Cardiomegaly",
        thoracic_mask=mask,
        row_seed_offset=0,
    )
    row = batch_df[batch_df["target"] == "Cardiomegaly"].iloc[0]
    for sig in ("stability", "agreement", "localisation", "discriminativeness"):
        assert single_dict[sig] == pytest.approx(float(row[sig]), abs=1e-5)
    assert gc_map.shape == (224, 224)
