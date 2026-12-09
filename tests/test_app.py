import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import torch.nn as nn

from src.constants import SHARED_TARGETS
from tests.test_analysis import _make_fake_error_inputs
from tests.test_xai_and_signals import TinyConvNet


def test_export_trust_model_and_pure_numpy_parity(tmp_path, monkeypatch) -> None:
    import scripts.export_trust_model as exp_mod
    from app.app import score_trust_model
    from src.analysis.error_detection import (
        MODEL_SPECS,
        build_error_detection_dataframe,
        build_logistic_pipeline,
        run_error_detection,
    )

    preds_df, sig_df, sub_a_df, thresholds = _make_fake_error_inputs(n_images_a=20, n_extra=2)
    df = build_error_detection_dataframe(preds_df, sig_df, sub_a_df, thresholds)
    pooled_df, _, rc_df, best_model = run_error_detection(df, n_splits=5, n_boot=50, seed=42)

    results_dir = tmp_path / "results"
    (results_dir / "preds").mkdir(parents=True)
    (results_dir / "signals").mkdir(parents=True)
    (results_dir / "subsets").mkdir(parents=True)
    (results_dir / "tables").mkdir(parents=True)

    preds_df.to_csv(results_dir / "preds" / "external_predictions.csv.gz", index=False, compression="gzip")
    sig_df.to_csv(results_dir / "signals" / "signals_A.csv.gz", index=False, compression="gzip")
    sub_a_df.to_csv(results_dir / "subsets" / "A.csv", index=False)
    (results_dir / "calibration.json").write_text(json.dumps({"thresholds": thresholds}), encoding="utf-8")
    pooled_df.to_csv(results_dir / "tables" / "error_detection_pooled.csv", index=False)
    rc_df.to_csv(results_dir / "tables" / "risk_coverage.csv", index=False)

    monkeypatch.setattr(exp_mod, "load_paths", lambda profile=None: {"results_dir": str(results_dir)})
    out_json = tmp_path / "app" / "weights" / "trust_model.json"
    exp_mod.run_export(out_path=out_json, coverage_cutoff=0.80, n_splits=5, seed=42)
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["model_name"] == best_model
    feature_cols = MODEL_SPECS[best_model]
    clf = build_logistic_pipeline(feature_cols=feature_cols, seed=42).fit(
        df[feature_cols + ["target"]], df["error"]
    )
    sk_probs = clf.predict_proba(df[feature_cols + ["target"]])[:, 1]

    for i in range(len(df)):
        row = df.iloc[i]
        feats = {c: float(row[c]) for c in feature_cols}
        risk, verdict = score_trust_model(payload, feats, str(row["target"]))
        assert risk == pytest.approx(float(sk_probs[i]), abs=1e-9)
        expected_verdict = (
            "Low trust: needs clinician review" if risk > payload["risk_threshold"] else "Normal"
        )
        assert verdict == expected_verdict


def test_gradio_engine_and_ui_on_cpu(tmp_path, monkeypatch) -> None:
    import app.app as app_mod

    class _DummySeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.targets = ["Left Lung", "Right Lung", "Heart"]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b = x.shape[0]
            out = torch.full((b, 3, 224, 224), -5.0)
            out[:, :, 40:180, 40:180] = 5.0
            return out

    targets = list(SHARED_TARGETS.keys())
    thresholds = {t: 0.5 for t in targets}
    trust_payload = {
        "model_name": "M0",
        "best_pooled_auroc": 0.75,
        "numeric_features": ["margin"],
        "targets": targets,
        "imputer_medians": [0.2],
        "scaler_mean": [0.2],
        "scaler_scale": [0.1],
        "coef": [-2.0] + [0.0] * len(targets),
        "intercept": 0.0,
        "coverage_cutoff": 0.80,
        "risk_threshold": 0.99,  # force "Normal" on first check
    }

    models = {
        "densenet121": TinyConvNet(num_classes=14).eval(),
        "swin_tiny": TinyConvNet(num_classes=14).eval(),
        "efficientnet_b3": TinyConvNet(num_classes=14).eval(),
    }
    temps = {"densenet121": 1.0, "swin_tiny": 1.0, "efficientnet_b3": 1.0}
    engine = app_mod.XRayTrustEngine(
        models=models,
        temperatures=temps,
        thresholds=thresholds,
        trust_model=trust_payload,
        seg_model=_DummySeg(),
    )

    rng = np.random.default_rng(42)
    pil_rgb = Image.fromarray(rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8), mode="RGB")

    preds_df, overlay_rgb, verdict_md, signals_df = engine.predict_and_explain(pil_rgb, "Cardiomegaly")
    assert len(preds_df) == len(SHARED_TARGETS)
    assert list(preds_df.columns) == [
        "target",
        "ens_prob",
        "p_densenet",
        "p_swin",
        "p_effnet",
        "threshold",
        "flag",
    ]
    assert preds_df["flag"].tolist() == [
        bool(r.ens_prob >= r.threshold) for r in preds_df.itertuples(index=False)
    ]
    assert overlay_rgb.shape == (224, 224, 3)
    assert overlay_rgb.dtype == np.uint8
    assert "Normal" in verdict_md
    assert len(signals_df) == 6

    # Now lower risk_threshold to trigger clinician review warning.
    engine.trust_model["risk_threshold"] = 0.0
    _, _, low_trust_md, _ = engine.predict_and_explain(pil_rgb, "Cardiomegaly")
    assert "Low trust: needs clinician review" in low_trust_md

    demo = app_mod.build_gradio_blocks(engine)
    assert demo is not None
    assert "Research prototype. Not a medical device." in app_mod.DISCLAIMER_TEXT

    # Also verify from_weights_dir resolves weights cleanly when checkpoints exist.
    wdir = tmp_path / "weights"
    for run in ("densenet121", "swin_tiny", "efficientnet_b3"):
        (wdir / run).mkdir(parents=True)
        (wdir / run / "best.pt").write_bytes(b"stub")
    (wdir / "calibration.json").write_text(
        json.dumps({"temperatures": temps, "thresholds": thresholds}), encoding="utf-8"
    )
    (wdir / "trust_model.json").write_text(json.dumps(trust_payload), encoding="utf-8")

    monkeypatch.setattr(
        app_mod,
        "load_model_from_checkpoint",
        lambda run, ckpt_path=None, device=None: (TinyConvNet(num_classes=14).eval(), {}),
    )
    monkeypatch.setattr(app_mod, "load_thoracic_segmenter", lambda device=None: _DummySeg())
    loaded_engine = app_mod.XRayTrustEngine.from_weights_dir(wdir)
    assert len(loaded_engine.models) == 3
