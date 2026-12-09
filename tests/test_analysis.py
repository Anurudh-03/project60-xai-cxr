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


def test_localisation_metrics_missing_boxes_stop_and_pipeline(tmp_path, monkeypatch) -> None:
    import src.analysis.localisation as loc_mod
    from src.constants import SHARED_TARGETS
    from tests.test_xai_and_signals import TinyConvNet

    mask = loc_mod.boxes_to_union_mask([[2.0, 2.0, 6.0, 6.0]], height=10, width=10)
    cam_in = np.zeros((10, 10), dtype=np.float32)
    cam_in[3, 3] = 1.0
    assert loc_mod.pointing_game_hit(cam_in, mask) == 1.0
    assert loc_mod.box_energy_ratio(cam_in, mask) == pytest.approx(1.0)

    cam_out = np.zeros((10, 10), dtype=np.float32)
    cam_out[9, 9] = 3.0
    cam_out[3, 3] = 1.0
    assert loc_mod.pointing_game_hit(cam_out, mask) == 0.0
    assert loc_mod.box_energy_ratio(cam_out, mask) == pytest.approx(0.25)
    assert loc_mod.pointing_game_hit(np.zeros((10, 10)), mask) == 0.0

    # Stop cleanly if vin_boxes_224.json is missing.
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    monkeypatch.setattr(
        loc_mod,
        "load_paths",
        lambda profile=None: {
            "vin_224": str(tmp_path / "vin_224.npy"),
            "vin_index": str(tmp_path / "vin_index.csv"),
            "vin_boxes": str(tmp_path / "missing_boxes.json"),
            "work_dir": str(tmp_path),
            "results_dir": str(results_dir),
        },
    )
    with pytest.raises(SystemExit):
        loc_mod.run_localisation_pipeline(n_boot=20)

    # Full localisation pipeline on tiny fake data.
    rng = np.random.default_rng(42)
    vin_npy = tmp_path / "vin_224.npy"
    vin_idx = tmp_path / "vin_index.csv"
    boxes_json = tmp_path / "vin_boxes_224.json"
    (results_dir / "subsets").mkdir(parents=True)

    np.save(vin_npy, rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8))
    vin_rows = []
    boxes = {}
    for i in range(3):
        row = {"image_id": f"v_{i}", "npy_row": i}
        for t in SHARED_TARGETS:
            row[t] = 1 if (t == "Cardiomegaly" and i < 2) else 0
        vin_rows.append(row)
    boxes["v_0"] = {"Cardiomegaly": [[40.0, 40.0, 180.0, 180.0]]}
    boxes["v_1"] = {"Cardiomegaly": [[50.0, 50.0, 170.0, 170.0]]}

    pd.DataFrame(vin_rows).to_csv(vin_idx, index=False)
    pd.DataFrame({"image_id": ["v_0", "v_1", "v_2"]}).to_csv(
        results_dir / "subsets" / "A.csv", index=False
    )
    boxes_json.write_text(json.dumps(boxes), encoding="utf-8")

    monkeypatch.setattr(
        loc_mod,
        "load_paths",
        lambda profile=None: {
            "vin_224": str(vin_npy),
            "vin_index": str(vin_idx),
            "vin_boxes": str(boxes_json),
            "work_dir": str(tmp_path),
            "results_dir": str(results_dir),
        },
    )
    monkeypatch.setattr(
        loc_mod,
        "load_model_from_checkpoint",
        lambda run_name, results_dir=None, device=None: (TinyConvNet(num_classes=14).eval(), {}),
    )
    table_out, fig_out = loc_mod.run_localisation_pipeline(batch_size=2, n_boot=30, seed=42)
    assert table_out.is_file()
    assert fig_out.is_file()
    loc_df = pd.read_csv(table_out)
    assert set(loc_df["target"]) == {"Cardiomegaly", "OVERALL"}
    assert set(loc_df["method"]) == {"Grad-CAM++", "HiResCAM", "LayerCAM"}


def test_summaries_and_make_figures_pipeline(tmp_path, monkeypatch) -> None:
    import matplotlib.pyplot as plt
    import scripts.make_figures as mf_mod
    import src.analysis.summaries as sum_mod
    from src.constants import SHARED_TARGETS

    results_dir = tmp_path / "results"
    (results_dir / "signals").mkdir(parents=True)
    (results_dir / "tables").mkdir(parents=True)
    (results_dir / "figures").mkdir(parents=True)

    targets = list(SHARED_TARGETS.keys())[:3]
    dn_rows = []
    sw_rows = []
    for i in range(6):
        for t in targets:
            dn_rows.append(
                {
                    "image_id": f"img_{i}",
                    "target": t,
                    "stability": np.nan if i == 0 else 0.7,
                    "agreement": 0.6,
                    "localisation": 0.5,
                    "discriminativeness": 0.4,
                }
            )
    for i in range(4):
        for t in targets:
            sw_rows.append(
                {
                    "image_id": f"img_{i}",
                    "target": t,
                    "stability": 0.65,
                    "agreement": 0.55,
                    "localisation": 0.45,
                    "discriminativeness": 0.35,
                }
            )
    ls_rows = [
        {
            "image_id": f"img_{i}",
            "target": targets[0],
            "spearman_lime_gc": 0.3,
            "spearman_shap_gc": 0.4,
            "spearman_lime_shap": 0.25,
            "iou_lime_gc": 0.2,
            "iou_shap_gc": 0.35,
            "iou_lime_shap": 0.15,
            "seconds_lime": 1.0,
            "seconds_shap": 0.5,
        }
        for i in range(4)
    ]

    pd.DataFrame(dn_rows).to_csv(results_dir / "signals" / "signals_A.csv.gz", index=False, compression="gzip")
    pd.DataFrame(sw_rows).to_csv(results_dir / "signals" / "signals_A_swin.csv.gz", index=False, compression="gzip")
    pd.DataFrame(ls_rows).to_csv(results_dir / "signals" / "lime_shap_B.csv.gz", index=False, compression="gzip")

    monkeypatch.setattr(sum_mod, "load_paths", lambda profile=None: {"results_dir": str(results_dir)})
    saved_sum = sum_mod.run_summaries_pipeline()
    assert set(saved_sum.keys()) == {"agreement_summary", "arch_comparison", "lime_shap_agreement"}

    ag = pd.read_csv(saved_sum["agreement_summary"])
    overall_ag = ag[ag["target"] == "OVERALL"].iloc[0]
    assert overall_ag["stability_mean"] == pytest.approx(0.7)
    assert overall_ag["stability_n_valid"] == 15  # 3 NaNs were NOT filled with 0

    arch = pd.read_csv(saved_sum["arch_comparison"])
    assert (arch["n_images"] == 4).all()  # strictly restricted to shared 4 images

    ls = pd.read_csv(saved_sum["lime_shap_agreement"])
    assert len(ls) == 3

    # Build remaining fake tables & overlays.png so make_figures renders all F1-F6.
    auroc_rows = []
    for t in targets:
        for ds, base in (("nih_test", 0.85), ("vinbigdata", 0.78)):
            auroc_rows.append(
                {
                    "target": t,
                    "model": "ensemble",
                    "dataset": ds,
                    "auroc": base,
                    "ci_low": base - 0.02,
                    "ci_high": base + 0.02,
                }
            )
    pd.DataFrame(auroc_rows).to_csv(results_dir / "tables" / "internal_vs_external_auroc.csv", index=False)
    pd.DataFrame(
        [
            {"model": m, "features": m, "auroc": 0.6 + 0.03 * k, "ci_low": 0.58, "ci_high": 0.9}
            for k, m in enumerate(["M0", "M1", "M2"])
        ]
    ).to_csv(results_dir / "tables" / "error_detection_pooled.csv", index=False)
    pd.DataFrame(
        [
            {"model": "M0", "model_role": "baseline", "features": "margin", "coverage": c, "error_rate": 0.2 * c}
            for c in (1.0, 0.5, 0.2)
        ]
    ).to_csv(results_dir / "tables" / "risk_coverage.csv", index=False)
    pd.DataFrame(
        [
            {
                "target": t,
                "method": "Grad-CAM++",
                "hit_rate": 0.7,
                "hit_ci_low": 0.6,
                "hit_ci_high": 0.8,
                "box_energy": 0.4,
                "energy_ci_low": 0.3,
                "energy_ci_high": 0.5,
            }
            for t in targets
        ]
    ).to_csv(results_dir / "tables" / "localisation.csv", index=False)
    pd.DataFrame(
        [
            {
                "method": "Grad-CAM++",
                "median_seconds": 0.02,
                "iqr_seconds": 0.01,
                "q25_seconds": 0.015,
                "q75_seconds": 0.025,
                "mean_seconds": 0.021,
                "n_images": 50,
                "n_warmup": 5,
                "gpu_name": "TestGPU",
            }
        ]
    ).to_csv(results_dir / "tables" / "runtime.csv", index=False)

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fig.savefig(results_dir / "figures" / "overlays.png")
    plt.close(fig)

    monkeypatch.setattr(mf_mod, "load_paths", lambda profile=None: {"results_dir": str(results_dir)})
    figs = mf_mod.run_make_figures()
    assert len(figs) == 6
    for fname in (
        "F1_internal_vs_external.png",
        "F2_error_detection.png",
        "F3_risk_coverage.png",
        "F4_localisation.png",
        "F5_runtime.png",
        "F6_overlays.png",
    ):
        assert (results_dir / "figures" / fname).is_file()


def test_benchmark_runtime_on_cpu_tiny(tmp_path, monkeypatch) -> None:
    import scripts.benchmark_runtime as br_mod
    from src.constants import NIH_LABELS
    from tests.test_xai_and_signals import TinyConvNet

    rng = np.random.default_rng(42)
    results_dir = tmp_path / "results"
    (results_dir / "subsets").mkdir(parents=True)
    nih_npy = tmp_path / "nih_224.npy"
    vin_npy = tmp_path / "vin_224.npy"
    nih_idx = tmp_path / "nih_index.csv"
    vin_idx = tmp_path / "vin_index.csv"

    np.save(nih_npy, rng.integers(0, 256, size=(4, 224, 224), dtype=np.uint8))
    np.save(vin_npy, rng.integers(0, 256, size=(2, 224, 224), dtype=np.uint8))
    pd.DataFrame(
        [{"image_id": f"n_{i}", "npy_row": i, "split": "train", **{l: 0 for l in NIH_LABELS}} for i in range(4)]
    ).to_csv(nih_idx, index=False)
    pd.DataFrame([{"image_id": f"v_{i}", "npy_row": i} for i in range(2)]).to_csv(vin_idx, index=False)
    pd.DataFrame({"image_id": ["v_0", "v_1"]}).to_csv(results_dir / "subsets" / "B.csv", index=False)

    fake_paths = {
        "nih_224": str(nih_npy),
        "nih_index": str(nih_idx),
        "vin_224": str(vin_npy),
        "vin_index": str(vin_idx),
        "work_dir": str(tmp_path),
        "results_dir": str(results_dir),
    }
    monkeypatch.setattr(br_mod, "load_paths", lambda profile=None: fake_paths)
    monkeypatch.setattr(
        br_mod,
        "load_model_from_checkpoint",
        lambda run_name, results_dir=None, device=None: (TinyConvNet(num_classes=14).eval(), {}),
    )

    csv_out, fig_out = br_mod.run_benchmark_pipeline(
        n_images=2,
        n_warmup=1,
        ig_steps=2,
        lime_samples=10,
        lime_batch_size=5,
        shap_nsamples=2,
        n_bg=3,
    )
    assert csv_out.is_file()
    assert fig_out.is_file()
    rt = pd.read_csv(csv_out)
    assert len(rt) == 6
    assert set(rt["method"]) == {
        "Grad-CAM++",
        "HiResCAM",
        "LayerCAM",
        "Integrated Gradients",
        "LIME",
        "SHAP",
    }
    assert (rt["median_seconds"] >= 0.0).all()
    assert (rt["iqr_seconds"] >= 0.0).all()
