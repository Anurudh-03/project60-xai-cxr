import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.constants import NIH_LABELS
from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, NIHMemmapDataset
from src.models.factory import create_model
from src.train.trainer import compute_mean_auroc, fit_and_evaluate, smoothed_bce_with_logits


def _make_fake_nih_files(tmp_path):
    rng = np.random.default_rng(42)
    # 8 images: 4 train, 2 val, 2 test
    arr = rng.integers(0, 256, size=(8, 224, 224), dtype=np.uint8)
    npy_path = tmp_path / "nih_224.npy"
    np.save(npy_path, arr)

    splits = ["train", "train", "train", "train", "val", "val", "test", "test"]
    rows = []
    for i, sp in enumerate(splits):
        row = {
            "image_id": f"img_{i}.png",
            "patient_id": i,
            "split": sp,
            "npy_row": i,
        }
        for j, lbl in enumerate(NIH_LABELS):
            # Give deterministic distinct positive patterns so label order is testable.
            row[lbl] = 1 if (i % 2 == 0 and j in (0, 2, 13)) or (i % 2 == 1 and j == 1) else 0
        rows.append(row)

    index_df = pd.DataFrame(rows)
    index_path = tmp_path / "nih_index.csv"
    index_df.to_csv(index_path, index=False)
    return npy_path, index_path, index_df, arr


def test_nih_dataset_shape_normalization_and_label_order(tmp_path) -> None:
    npy_path, _, index_df, arr = _make_fake_nih_files(tmp_path)

    train_ds = NIHMemmapDataset(npy_path, index_df, split="train", train_fraction=0.5, seed=42)
    assert len(train_ds) == 2

    val_ds = NIHMemmapDataset(npy_path, index_df, split="val", train_fraction=0.5, seed=42)
    # train_fraction must not shrink val or test.
    assert len(val_ds) == 2

    x, y = val_ds[0]
    assert x.shape == (3, 224, 224)
    assert x.dtype == torch.float32
    # Unnormalized repeated channels must match each other, and each normalized channel
    # must match ImageNet mean/std normalization of the grayscale [0, 1] image.
    base_01 = arr[4].astype(np.float32) / 255.0
    for ch in range(3):
        unnorm = x[ch].numpy() * IMAGENET_STD[ch] + IMAGENET_MEAN[ch]
        assert np.allclose(unnorm, base_01, atol=1e-5)
        expected_ch = (base_01 - IMAGENET_MEAN[ch]) / IMAGENET_STD[ch]
        assert np.allclose(x[ch].numpy(), expected_ch, atol=1e-5)

    assert y.shape == (14,)
    assert y.dtype == torch.float32
    expected_y = np.zeros(14, dtype=np.float32)
    expected_y[[0, 2, 13]] = 1.0  # Atelectasis, Effusion, Hernia
    assert np.array_equal(y.numpy(), expected_y)


@pytest.mark.parametrize(
    "timm_name",
    ["densenet121", "swin_tiny_patch4_window7_224", "efficientnet_b3"],
)
def test_model_factory_output_shape_14_on_cpu(timm_name: str) -> None:
    model = create_model(timm_name=timm_name, num_classes=14, pretrained=False)
    model.eval()
    x = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 14)


def test_smoothed_bce_and_mean_auroc_skips_single_class() -> None:
    logits = torch.zeros((2, 14), dtype=torch.float32)
    targets = torch.tensor([[1.0] + [0.0] * 13, [0.0] * 14], dtype=torch.float32)
    loss = smoothed_bce_with_logits(logits, targets, label_smoothing=0.05)
    assert torch.isfinite(loss)

    # Column 0 has both 0 and 1 (AUROC=1.0); columns 1..13 have only 0 -> skipped.
    y_true = np.zeros((4, 14), dtype=np.float32)
    y_true[:2, 0] = 1.0
    y_score = np.full((4, 14), 0.5, dtype=np.float32)
    y_score[:2, 0] = 0.9
    y_score[2:, 0] = 0.1
    assert compute_mean_auroc(y_true, y_score) == pytest.approx(1.0)


def test_trainer_checkpoints_resume_and_preds_on_tiny_data(tmp_path) -> None:
    npy_path, _, index_df, _ = _make_fake_nih_files(tmp_path)
    results_dir = tmp_path / "results"
    cfg = {
        "run_name": "tiny_test",
        "timm_name": "tiny_linear",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 2,
        "epochs": 1,
        "train_fraction": 1.0,
        "img_size": 224,
        "seed": 42,
        "label_smoothing": 0.05,
        "warmup_steps": 1,
        "patience": 2,
        "paths": {"results_dir": str(results_dir)},
    }

    class TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(3, 14)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.pool(x).flatten(1))

    train_ds = NIHMemmapDataset(npy_path, index_df, split="train")
    val_ds = NIHMemmapDataset(npy_path, index_df, split="val")
    test_ds = NIHMemmapDataset(npy_path, index_df, split="test")

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, num_workers=0)

    out = fit_and_evaluate(
        model=TinyNet(),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        test_image_ids=test_ds.image_ids,
        cfg=cfg,
        device=torch.device("cpu"),
        effective_run_name="tiny_test",
    )

    assert (results_dir / "checkpoints" / "tiny_test" / "last.pt").is_file()
    assert (results_dir / "checkpoints" / "tiny_test" / "best.pt").is_file()
    metrics_df = pd.read_csv(out["metrics_csv"])
    assert list(metrics_df.columns) == [
        "epoch",
        "train_loss",
        "val_loss",
        "val_mean_auroc",
        "epoch_seconds",
    ]
    assert len(metrics_df) == 1

    logits = np.load(out["logits_path"])
    assert logits.shape == (2, 14)
    ids_df = pd.read_csv(out["ids_path"])
    assert ids_df["image_id"].tolist() == ["img_6.png", "img_7.png"]

    # Second run with epochs=2 automatically resumes from last.pt and appends epoch 2.
    cfg["epochs"] = 2
    out2 = fit_and_evaluate(
        model=TinyNet(),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        test_image_ids=test_ds.image_ids,
        cfg=cfg,
        device=torch.device("cpu"),
        effective_run_name="tiny_test",
    )
    metrics_df2 = pd.read_csv(out2["metrics_csv"])
    assert metrics_df2["epoch"].tolist() == [1, 2]
