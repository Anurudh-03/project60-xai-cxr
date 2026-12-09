"""Gradio CPU demo app for Project 60 multi-label Chest X-ray & trust assessment.

Loads the three calibrated classifiers (DenseNet-121, Swin-T, EfficientNet-B3),
``calibration.json``, ``trust_model.json``, and the ``torchxrayvision`` thoracic
segmenter ONCE at startup from ``app/weights/``, then scores uploaded PNG/JPG
chest X-rays on CPU with live Grad-CAM++ overlays and reliability signals.

How to run:
    python -m app.app
    python app/app.py --weights-dir app/weights --port 7860
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.calibrate import DEFAULT_RUNS, sigmoid_np  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, nih_probs_to_shared  # noqa: E402
from src.signals.signals import (  # noqa: E402
    compute_signals_for_single_target,
    load_thoracic_segmenter,
    normalize_uint8_batch,
    predict_thoracic_masks,
)

DEFAULT_WEIGHTS_DIR = REPO_ROOT / "app" / "weights"
DISCLAIMER_TEXT = "**Disclaimer:** Research prototype. Not a medical device."


def resolve_checkpoint_path(weights_dir: Path, run_name: str) -> Path:
    """Resolve checkpoint file inside app/weights/ for a trained model run."""
    candidates = (
        weights_dir / run_name / "best.pt",
        weights_dir / f"{run_name}_best.pt",
        weights_dir / f"{run_name}.pt",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Missing checkpoint for '{run_name}' under {weights_dir}. "
        f"Expected e.g. {candidates[0]}."
    )


def preprocess_pil_to_uint8_224(image: Image.Image) -> np.ndarray:
    """Convert uploaded PNG/JPG PIL Image to grayscale (224, 224) uint8 via INTER_AREA."""
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)
    if arr.shape != (224, 224):
        arr = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_AREA)
    return arr


def render_cam_overlay_rgb(
    img_u8: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.40,
) -> np.ndarray:
    """Blend a [0, 1] 224x224 CAM heatmap onto a grayscale uint8 image as uint8 RGB."""
    base = np.repeat(img_u8.astype(np.float32)[:, :, None], 3, axis=2) / 255.0
    cmap = matplotlib.colormaps["jet"]
    heat_rgb = cmap(np.clip(cam_map, 0.0, 1.0))[:, :, :3].astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * heat_rgb
    return np.clip(blended * 255.0, 0.0, 255.0).astype(np.uint8)


def score_trust_model(
    trust_payload: dict[str, Any],
    features_dict: dict[str, float],
    target: str,
) -> tuple[float, str]:
    """Compute standardized logistic-regression error-risk probability and verdict."""
    num_features: list[str] = trust_payload["numeric_features"]
    medians: list[float] = trust_payload["imputer_medians"]
    means: list[float] = trust_payload["scaler_mean"]
    scales: list[float] = trust_payload["scaler_scale"]
    targets_order: list[str] = trust_payload["targets"]
    coef = np.asarray(trust_payload["coef"], dtype=np.float64)
    intercept = float(trust_payload["intercept"])

    z_num: list[float] = []
    for i, name in enumerate(num_features):
        val = float(features_dict[name])
        if np.isnan(val):
            val = float(medians[i])
        scale = float(scales[i])
        z_num.append((val - float(means[i])) / (scale if scale > 1e-12 else 1.0))

    one_hot = [1.0 if t == target else 0.0 for t in targets_order]
    x_vec = np.asarray(z_num + one_hot, dtype=np.float64)
    if len(x_vec) != len(coef):
        raise ValueError(
            f"Trust model feature length mismatch: vector={len(x_vec)}, coef={len(coef)}."
        )

    logit = float(np.clip(intercept + np.dot(coef, x_vec), -60.0, 60.0))
    risk_score = float(1.0 / (1.0 + np.exp(-logit)))
    risk_threshold = float(trust_payload["risk_threshold"])
    verdict = (
        "Low trust: needs clinician review"
        if risk_score > risk_threshold
        else "Normal"
    )
    return risk_score, verdict


class XRayTrustEngine:
    """In-memory CPU inference, Grad-CAM++, live signals, and trust-scoring engine."""

    def __init__(
        self,
        models: dict[str, torch.nn.Module],
        temperatures: dict[str, float],
        thresholds: dict[str, float],
        trust_model: dict[str, Any],
        seg_model: Any,
        runs: tuple[str, ...] | list[str] = DEFAULT_RUNS,
    ) -> None:
        self.device = torch.device("cpu")
        self.models = {k: v.to(self.device).eval() for k, v in models.items()}
        self.temperatures = {str(k): float(v) for k, v in temperatures.items()}
        self.thresholds = {str(k): float(v) for k, v in thresholds.items()}
        self.trust_model = trust_model
        self.seg_model = seg_model.to(self.device).eval()
        self.runs = list(runs)

    @classmethod
    def from_weights_dir(cls, weights_dir: str | Path = DEFAULT_WEIGHTS_DIR) -> "XRayTrustEngine":
        """Load models, calibration.json, trust_model.json, and PSPNet once on CPU."""
        wdir = Path(weights_dir)
        calib_path = wdir / "calibration.json"
        trust_path = wdir / "trust_model.json"
        for p in (calib_path, trust_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required weight artifact missing: {p}")

        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        trust_model = json.loads(trust_path.read_text(encoding="utf-8"))
        runs = list(calib.get("runs", DEFAULT_RUNS))
        cpu_device = torch.device("cpu")

        models: dict[str, torch.nn.Module] = {}
        for run in runs:
            ckpt = resolve_checkpoint_path(wdir, run)
            model, _ = load_model_from_checkpoint(run, ckpt_path=ckpt, device=cpu_device)
            models[run] = model

        seg_model = load_thoracic_segmenter(device=cpu_device)
        return cls(
            models=models,
            temperatures=calib["temperatures"],
            thresholds=calib["thresholds"],
            trust_model=trust_model,
            seg_model=seg_model,
            runs=runs,
        )

    def predict_and_explain(
        self,
        image: Image.Image | np.ndarray,
        selected_target: str,
    ) -> tuple[pd.DataFrame, np.ndarray, str, pd.DataFrame]:
        """Run calibrated ensemble, Grad-CAM++, live signals, and trust risk check."""
        if image is None:
            raise ValueError("Please upload a chest X-ray image (PNG or JPG).")
        if selected_target not in SHARED_TARGETS:
            raise ValueError(f"Invalid target '{selected_target}'.")

        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image)
        img_u8 = preprocess_pil_to_uint8_224(pil_img)
        x_norm = normalize_uint8_batch(img_u8[None, :, :], device=self.device)

        probs_14_by_run: dict[str, np.ndarray] = {}
        probs_9_by_run: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for run in self.runs:
                logits = self.models[run](x_norm).cpu().numpy()
                p14 = sigmoid_np(logits / self.temperatures[run])
                probs_14_by_run[run] = p14
                probs_9_by_run[run] = nih_probs_to_shared(p14)[0]

        target_names = list(SHARED_TARGETS.keys())
        ens_probs_9 = np.mean(np.stack([probs_9_by_run[r] for r in self.runs], axis=0), axis=0)

        col_alias = {
            "densenet121": "p_densenet",
            "swin_tiny": "p_swin",
            "efficientnet_b3": "p_effnet",
        }
        table_rows: list[dict[str, Any]] = []
        for idx, t in enumerate(target_names):
            ens_p = float(ens_probs_9[idx])
            thr = float(self.thresholds[t])
            row: dict[str, Any] = {
                "target": t,
                "ens_prob": round(ens_p, 4),
            }
            for run in self.runs:
                row[col_alias.get(run, f"p_{run}")] = round(float(probs_9_by_run[run][idx]), 4)
            row["threshold"] = round(thr, 4)
            row["flag"] = bool(ens_p >= thr)
            table_rows.append(row)
        preds_df = pd.DataFrame(table_rows)

        # Thoracic mask & live signals for the selected target using DenseNet-121.
        thoracic_mask = predict_thoracic_masks(img_u8[None, :, :], seg_model=self.seg_model)[0]
        signals_dict, gradcampp_map = compute_signals_for_single_target(
            model=self.models["densenet121"],
            image_uint8=img_u8,
            target=selected_target,
            thoracic_mask=thoracic_mask,
            probs_14=probs_14_by_run["densenet121"],
            row_seed_offset=0,
        )
        overlay_rgb = render_cam_overlay_rgb(img_u8, gradcampp_map)

        sel_idx = target_names.index(selected_target)
        sel_ens_p = float(ens_probs_9[sel_idx])
        sel_thr = float(self.thresholds[selected_target])
        sel_margin = abs(sel_ens_p - sel_thr)
        sel_disagreement = float(np.std([probs_9_by_run[r][sel_idx] for r in self.runs]))

        all_features = {
            "margin": sel_margin,
            "disagreement": sel_disagreement,
            **signals_dict,
        }
        risk_score, verdict = score_trust_model(
            self.trust_model, features_dict=all_features, target=selected_target
        )

        verdict_md = (
            f"### Trust Assessment ({selected_target})\n"
            f"- **Status:** **{verdict}**\n"
            f"- **Predicted Error-Risk Score:** `{risk_score:.4f}` "
            f"(80%-coverage cutoff from `{self.trust_model['model_name']}`: "
            f"`{float(self.trust_model['risk_threshold']):.4f}`)\n"
            f"- **Ensemble Probability / Threshold / Flag:** `{sel_ens_p:.4f}` / `{sel_thr:.4f}` / "
            f"`{bool(sel_ens_p >= sel_thr)}`"
        )
        signals_df = pd.DataFrame(
            [
                {"metric": "margin", "value": round(sel_margin, 4)},
                {"metric": "disagreement", "value": round(sel_disagreement, 4)},
                {"metric": "stability", "value": round(float(signals_dict["stability"]), 4)},
                {"metric": "agreement", "value": round(float(signals_dict["agreement"]), 4)},
                {"metric": "localisation", "value": round(float(signals_dict["localisation"]), 4)},
                {
                    "metric": "discriminativeness",
                    "value": round(float(signals_dict["discriminativeness"]), 4),
                },
            ]
        )
        return preds_df, overlay_rgb, verdict_md, signals_df


def build_gradio_blocks(engine: XRayTrustEngine) -> gr.Blocks:
    """Create the Gradio UI wrapping a loaded XRayTrustEngine."""
    target_choices = list(SHARED_TARGETS.keys())
    with gr.Blocks(title="Project 60 — Chest X-ray Ensemble & Trust Demo") as demo:
        gr.Markdown("# Chest X-ray Multi-Label Ensemble & Explanation Trust Demo")
        gr.Markdown(f"> {DISCLAIMER_TEXT}")

        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(type="pil", label="Upload Chest X-ray (PNG or JPG)")
                target_dropdown = gr.Dropdown(
                    choices=target_choices,
                    value=target_choices[0],
                    label="Select Target Finding to Explain",
                )
                run_btn = gr.Button("Analyze X-ray", variant="primary")
            with gr.Column(scale=1):
                overlay_out = gr.Image(type="numpy", label="DenseNet-121 Grad-CAM++ Overlay")

        verdict_out = gr.Markdown(label="Trust & Risk Score")
        with gr.Row():
            preds_table = gr.Dataframe(label="Calibrated Model & Ensemble Predictions (9 Targets)")
            signals_table = gr.Dataframe(label="Live Reliability Signals & Margin Features")

        gr.Markdown(f"---\n{DISCLAIMER_TEXT}")

        run_btn.click(
            fn=engine.predict_and_explain,
            inputs=[img_input, target_dropdown],
            outputs=[preds_table, overlay_out, verdict_out, signals_table],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Project 60 CPU Gradio demo.")
    parser.add_argument("--weights-dir", type=str, default=str(DEFAULT_WEIGHTS_DIR))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    engine = XRayTrustEngine.from_weights_dir(args.weights_dir)
    demo = build_gradio_blocks(engine)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
