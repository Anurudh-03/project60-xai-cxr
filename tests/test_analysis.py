import json

import numpy as np
import pandas as pd
import pytest

from src.analysis.error_detection import (
    MODEL_SPECS,
    build_error_detection_dataframe,
    run_error_detection,
    run_pipeline,
)


def _make_fake_error_inputs(n_images_a: int = 20, n_extra: int = 5):
    rng = np.random.default_rng(42)
    targets = ["Cardiomegaly", "Effusion"]
    thresholds = {"Cardiomegaly": 0.4, "Effusion": 0.6}

    subset_a_ids = [f"img_{i:03d}" for i in range(n_images_a)]
    all_ids = subset_a_ids + [f"extra_{i:03d}" for i in range(n_extra)]

    pred_rows = []
    sig_rows = []
    for i, img_id in enumerate(all_ids):
        for j, target in enumerate(targets):
            thr = thresholds[target]
            # Deliberately uninformative margin while flipping label half the time for error=0/1.
            offset = 0.05 + 0.02 * float(rng.random())
            ens_prob = float(np.clip(thr + (offset if (i % 2 == 0) else -offset), 0.01, 0.99))
            pred = int(ens_prob >= thr)
            is_err = int((i + j) % 2 == 1)
            label = 1 - pred if is_err else pred

            # Disagreement & other signals are noise; localisation perfectly predicts error.
            d = 0.05 + 0.01 * float(rng.normal())
            p_dn = float(np.clip(ens_prob - d, 0.0, 1.0))
            p_sw = float(np.clip(ens_prob, 0.0, 1.0))
            p_ef = float(np.clip(ens_prob + d, 0.0, 1.0))

            pred_rows.append(
                {
                    "image_id": img_id,
                    "target": target,
                    "label": label,
                    "p_densenet": p_dn,
                    "p_swin": p_sw,
                    "p_effnet": p_ef,
                    "ens_prob": ens_prob,
                }
            )
            sig_rows.append(
                {
                    "image_id": img_id,
                    "target": target,
                    "stability": float(rng.uniform(0.2, 0.8)),
                    "agreement": float(rng.uniform(0.2, 0.8)),
                    "localisation": 0.1 if is_err else 0.9,
                    "discriminativeness": float(rng.uniform(0.2, 0.8)),
                }
            )

    return (
        pd.DataFrame(pred_rows),
        pd.DataFrame(sig_rows),
        pd.DataFrame({"image_id": subset_a_ids}),
        thresholds,
    )


def test_build_dataframe_and_perfect_feature_error_detection() -> None:
    preds_df, sig_df, sub_a_df, thresholds = _make_fake_error_inputs(n_images_a=20, n_extra=5)
    df = build_error_detection_dataframe(preds_df, sig_df, sub_a_df, thresholds)

    # Extra images outside subset A must be excluded.
    assert len(df) == 40
    assert df["image_id"].nunique() == 20
    assert set(df["error"].unique()) == {0, 1}
    assert np.all(df["margin"] >= 0.0)
    assert np.all(df["disagreement"] >= 0.0)

    pooled_df, per_target_df, rc_df, best_model = run_error_detection(
        df, n_splits=5, n_boot=200, seed=42
    )
    assert list(pooled_df["model"]) == list(MODEL_SPECS.keys())
    assert len(per_target_df) == 2 * len(MODEL_SPECS)

    # M4, M6, M7 all contain localisation which perfectly separates error == 1 from error == 0.
    for m in ("M4", "M6", "M7"):
        row = pooled_df[pooled_df["model"] == m].iloc[0]
        assert row["auroc"] == pytest.approx(1.0)
        assert row["diff_vs_m0"] > 0.2
        assert row["diff_ci_low"] > 0.0

    m0_row = pooled_df[pooled_df["model"] == "M0"].iloc[0]
    assert m0_row["auroc"] < 0.75
    assert best_model in ("M4", "M6", "M7")

    # Best model keeps only error-free predictions at <= 50% coverage (half of rows have error=0).
    best_rc = rc_df[(rc_df["model"] == best_model) & (rc_df["coverage"] <= 0.50)]
    assert not best_rc.empty
    assert np.allclose(best_rc["error_rate"].to_numpy(), 0.0, atol=1e-12)
    assert rc_df["coverage"].min() == pytest.approx(0.20)
    assert rc_df["coverage"].max() == pytest.approx(1.00)

    from sklearn.metrics import roc_auc_score
    from src.analysis.error_detection import _safe_auroc

    yt_ties = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    ys_ties = np.array([0.8, 0.4, 0.8, 0.4, 0.6, 0.2], dtype=np.float64)
    assert _safe_auroc(yt_ties, ys_ties) == pytest.approx(roc_auc_score(yt_ties, ys_ties), abs=1e-12)


def test_error_detection_cli_pipeline_writes_all_outputs(tmp_path, monkeypatch) -> None:
    import src.analysis.error_detection as ed_mod

    preds_df, sig_df, sub_a_df, thresholds = _make_fake_error_inputs(n_images_a=20, n_extra=3)
    results_dir = tmp_path / "results"
    (results_dir / "preds").mkdir(parents=True)
    (results_dir / "signals").mkdir(parents=True)
    (results_dir / "subsets").mkdir(parents=True)

    preds_df.to_csv(results_dir / "preds" / "external_predictions.csv.gz", index=False, compression="gzip")
    sig_df.to_csv(results_dir / "signals" / "signals_A.csv.gz", index=False, compression="gzip")
    sub_a_df.to_csv(results_dir / "subsets" / "A.csv", index=False)
    (results_dir / "calibration.json").write_text(
        json.dumps({"thresholds": thresholds}), encoding="utf-8"
    )

    monkeypatch.setattr(
        ed_mod,
        "load_paths",
        lambda profile=None: {"results_dir": str(results_dir)},
    )

    pooled_out, per_target_out, rc_out, fig_out = run_pipeline(n_splits=5, n_boot=100, seed=42)
    assert pooled_out.is_file()
    assert per_target_out.is_file()
    assert rc_out.is_file()
    assert fig_out.is_file()
    assert fig_out.stat().st_size > 0
