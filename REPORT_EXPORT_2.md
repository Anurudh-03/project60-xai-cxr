# Project 60 — Report Export 2

Collected strictly from real files in the downloaded Kaggle run folders under `E:\mdpux\project60-xai-cxr\` (`signal/`, `lime and shap/`, `Swin/`, `analysis/`, `evalution/`). No values were estimated or invented.

> **Note on folder layout:** No directory literally named `kaggle_outputs/` exists; the downloaded Kaggle working outputs are stored under `signal/`, `lime and shap/`, `Swin/`, `analysis/`, and `evalution/` (each containing `results/` and a cloned `project60-xai-cxr/`).

---

## 1. FILE INVENTORY

Total files across `<folder>/results/` directories: **125**

| path | size_bytes | modified |
| --- | --- | --- |
| signal/results/checkpoints/densenet121/best.pt | 84542204 | 2026-12-09 03:34:48 |
| signal/results/checkpoints/efficientnet_b3/best.pt | 129448669 | 2026-12-09 03:35:00 |
| signal/results/checkpoints/swin_tiny/best.pt | 330574487 | 2026-12-09 03:35:18 |
| signal/results/figures/overlays.png | 678819 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_000.csv.gz | 19256 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_001.csv.gz | 19322 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_002.csv.gz | 19332 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_003.csv.gz | 19320 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_004.csv.gz | 19369 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_005.csv.gz | 19337 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_006.csv.gz | 19396 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_007.csv.gz | 19320 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_008.csv.gz | 19337 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_009.csv.gz | 19383 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_010.csv.gz | 19348 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_011.csv.gz | 19229 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_012.csv.gz | 19399 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_013.csv.gz | 19370 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_014.csv.gz | 19416 | 2026-12-09 03:36:04 |
| signal/results/signals/chunk_015.csv.gz | 19302 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_016.csv.gz | 19269 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_017.csv.gz | 19238 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_018.csv.gz | 19440 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_019.csv.gz | 19371 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_020.csv.gz | 19246 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_021.csv.gz | 19292 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_022.csv.gz | 19339 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_023.csv.gz | 19345 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_024.csv.gz | 19354 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_025.csv.gz | 19328 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_026.csv.gz | 19427 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_027.csv.gz | 19310 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_028.csv.gz | 19395 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_029.csv.gz | 19401 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_030.csv.gz | 19337 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_031.csv.gz | 19386 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_032.csv.gz | 19230 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_033.csv.gz | 19301 | 2026-12-09 03:36:06 |
| signal/results/signals/chunk_034.csv.gz | 19247 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_035.csv.gz | 19280 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_036.csv.gz | 19375 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_037.csv.gz | 19315 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_038.csv.gz | 19375 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_039.csv.gz | 19378 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_040.csv.gz | 19309 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_041.csv.gz | 19398 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_042.csv.gz | 19315 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_043.csv.gz | 19330 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_044.csv.gz | 19390 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_045.csv.gz | 19172 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_046.csv.gz | 19292 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_047.csv.gz | 19301 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_048.csv.gz | 19335 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_049.csv.gz | 19366 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_050.csv.gz | 19343 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_051.csv.gz | 19489 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_052.csv.gz | 19234 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_053.csv.gz | 19275 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_054.csv.gz | 19334 | 2026-12-09 03:36:08 |
| signal/results/signals/chunk_055.csv.gz | 19406 | 2026-12-09 03:36:10 |
| signal/results/signals/chunk_056.csv.gz | 19364 | 2026-12-09 03:36:10 |
| signal/results/signals/chunk_057.csv.gz | 19331 | 2026-12-09 03:36:10 |
| signal/results/signals/chunk_058.csv.gz | 19339 | 2026-12-09 03:36:10 |
| signal/results/signals/chunk_059.csv.gz | 19275 | 2026-12-09 03:36:10 |
| signal/results/signals/signals_A.csv.gz | 1089502 | 2026-12-09 03:36:10 |
| signal/results/subsets/A.csv | 99009 | 2026-12-09 03:36:10 |
| signal/results/subsets/B.csv | 9909 | 2026-12-09 03:36:10 |
| lime and shap/results/calibration.json | 5324 | 2026-12-09 03:33:46 |
| lime and shap/results/checkpoints/densenet121/best.pt | 84542204 | 2026-12-09 03:33:46 |
| lime and shap/results/preds/external_predictions.csv.gz | 3291578 | 2026-12-09 03:34:06 |
| lime and shap/results/signals/chunk_lime_shap_000.csv.gz | 2161 | 2026-12-09 03:34:06 |
| lime and shap/results/signals/chunk_lime_shap_001.csv.gz | 2191 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_002.csv.gz | 2191 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_003.csv.gz | 2202 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_004.csv.gz | 2186 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_005.csv.gz | 2176 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_006.csv.gz | 2185 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_007.csv.gz | 2190 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_008.csv.gz | 2201 | 2026-12-09 03:34:08 |
| lime and shap/results/signals/chunk_lime_shap_009.csv.gz | 2213 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/chunk_lime_shap_010.csv.gz | 2234 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/chunk_lime_shap_011.csv.gz | 2180 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/chunk_lime_shap_012.csv.gz | 2169 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/chunk_lime_shap_013.csv.gz | 2192 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/chunk_lime_shap_014.csv.gz | 2196 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/lime_shap_B.csv.gz | 28363 | 2026-12-09 03:34:10 |
| lime and shap/results/signals/lime_shap_B_maps20.npz | 7067908 | 2026-12-09 03:34:10 |
| lime and shap/results/subsets/A.csv | 99009 | 2026-12-09 03:34:12 |
| lime and shap/results/subsets/B.csv | 9909 | 2026-12-09 03:34:12 |
| Swin/results/calibration.json | 5324 | 2026-12-09 03:33:10 |
| Swin/results/checkpoints/densenet121/best.pt | 84542204 | 2026-12-09 03:33:10 |
| Swin/results/checkpoints/swin_tiny/best.pt | 330574487 | 2026-12-09 03:33:24 |
| Swin/results/preds/external_predictions.csv.gz | 3291578 | 2026-12-09 03:34:28 |
| Swin/results/signals/chunk_swin_000.csv.gz | 94501 | 2026-12-09 03:34:28 |
| Swin/results/signals/chunk_swin_001.csv.gz | 94182 | 2026-12-09 03:34:28 |
| Swin/results/signals/chunk_swin_002.csv.gz | 94301 | 2026-12-09 03:34:28 |
| Swin/results/signals/chunk_swin_003.csv.gz | 94176 | 2026-12-09 03:34:28 |
| Swin/results/signals/signals_A_swin.csv.gz | 370267 | 2026-12-09 03:34:28 |
| Swin/results/subsets/A.csv | 99009 | 2026-12-09 03:34:28 |
| Swin/results/subsets/B.csv | 9909 | 2026-12-09 03:34:28 |
| analysis/results/calibration.json | 5324 | 2026-12-09 03:31:48 |
| analysis/results/figures/risk_coverage.png | 134224 | 2026-12-09 03:31:48 |
| analysis/results/preds/external_predictions.csv.gz | 3291578 | 2026-12-09 03:31:48 |
| analysis/results/signals/signals_A.csv.gz | 1089502 | 2026-12-09 03:31:50 |
| analysis/results/subsets/A.csv | 99009 | 2026-12-09 03:31:50 |
| analysis/results/tables/error_detection_per_target.csv | 12531 | 2026-12-09 03:31:50 |
| analysis/results/tables/error_detection_pooled.csv | 1381 | 2026-12-09 03:31:50 |
| analysis/results/tables/risk_coverage.csv | 2978 | 2026-12-09 03:31:50 |
| evalution/results/calibration.json | 5324 | 2026-12-09 03:32:46 |
| evalution/results/checkpoints/densenet121/best.pt | 84542204 | 2026-12-09 03:32:46 |
| evalution/results/checkpoints/efficientnet_b3/best.pt | 129448669 | 2026-12-09 03:32:58 |
| evalution/results/checkpoints/swin_tiny/best.pt | 330574487 | 2026-12-09 03:33:16 |
| evalution/results/preds/densenet121_nih_test_logits.npy | 1433504 | 2026-12-09 03:34:22 |
| evalution/results/preds/densenet121_nih_val_logits.npy | 493208 | 2026-12-09 03:34:22 |
| evalution/results/preds/densenet121_vin_logits.npy | 840128 | 2026-12-09 03:34:22 |
| evalution/results/preds/efficientnet_b3_nih_test_logits.npy | 1433504 | 2026-12-09 03:34:22 |
| evalution/results/preds/efficientnet_b3_nih_val_logits.npy | 493208 | 2026-12-09 03:34:22 |
| evalution/results/preds/efficientnet_b3_vin_logits.npy | 840128 | 2026-12-09 03:34:22 |
| evalution/results/preds/external_predictions.csv.gz | 3291578 | 2026-12-09 03:34:22 |
| evalution/results/preds/nih_test_predictions.csv.gz | 5060476 | 2026-12-09 03:34:24 |
| evalution/results/preds/swin_tiny_nih_test_logits.npy | 1433504 | 2026-12-09 03:34:24 |
| evalution/results/preds/swin_tiny_nih_val_logits.npy | 493208 | 2026-12-09 03:34:24 |
| evalution/results/preds/swin_tiny_vin_logits.npy | 840128 | 2026-12-09 03:34:24 |
| evalution/results/tables/internal_vs_external_auroc.csv | 10390 | 2026-12-09 03:34:24 |
| evalution/results/tables/nih_test_14labels.csv | 7313 | 2026-12-09 03:34:24 |

---

## 2. SIGNALS (`signal/results/signals/signals_A.csv.gz`)

- **File:** `signal/results/signals/signals_A.csv.gz`
- **Rows:** `27000`
- **Unique `image_id`:** `3000`
- **Unique `target`:** `9`
- **NaN counts per column:** `image_id=0`, `target=0`, `stability=0`, `agreement=0`, `localisation=0`, `discriminativeness=0`

### Per-Target & `All` Summary (`mean +/- SD`, 3 decimals; saved to `signal_summary.csv`)

| target | n_rows | stability | stability_min..max | agreement | agreement_min..max | localisation | localisation_min..max | discriminativeness | discriminativeness_min..max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | 3000 | 0.989 +/- 0.007 | [0.888, 0.998] | 0.301 +/- 0.271 | [-0.139, 0.998] | 0.508 +/- 0.075 | [0.195, 0.744] | 0.056 +/- 0.025 | [0.012, 0.295] |
| Cardiomegaly | 3000 | 0.992 +/- 0.005 | [0.919, 0.999] | 0.177 +/- 0.264 | [-0.172, 0.995] | 0.599 +/- 0.085 | [0.223, 0.868] | 0.052 +/- 0.022 | [0.012, 0.185] |
| Consolidation | 3000 | 0.991 +/- 0.006 | [0.849, 0.998] | 0.205 +/- 0.279 | [-0.162, 0.998] | 0.486 +/- 0.068 | [0.239, 0.755] | 0.038 +/- 0.015 | [0.009, 0.170] |
| Infiltration | 3000 | 0.993 +/- 0.004 | [0.940, 0.999] | 0.284 +/- 0.172 | [-0.127, 0.997] | 0.486 +/- 0.062 | [0.231, 0.720] | 0.037 +/- 0.016 | [0.009, 0.215] |
| Nodule/Mass | 3000 | 0.990 +/- 0.007 | [0.781, 0.999] | 0.408 +/- 0.312 | [-0.102, 0.999] | 0.482 +/- 0.083 | [0.199, 0.784] | 0.043 +/- 0.017 | [0.011, 0.170] |
| Pleural effusion | 3000 | 0.990 +/- 0.006 | [0.921, 0.998] | 0.293 +/- 0.258 | [-0.094, 0.997] | 0.494 +/- 0.082 | [0.176, 0.782] | 0.047 +/- 0.021 | [0.010, 0.215] |
| Pleural thickening | 3000 | 0.990 +/- 0.007 | [0.884, 0.999] | 0.250 +/- 0.310 | [-0.167, 0.996] | 0.545 +/- 0.078 | [0.195, 0.779] | 0.045 +/- 0.017 | [0.011, 0.173] |
| Pneumothorax | 3000 | 0.988 +/- 0.009 | [0.891, 0.998] | 0.174 +/- 0.225 | [-0.165, 0.997] | 0.570 +/- 0.068 | [0.225, 0.794] | 0.044 +/- 0.019 | [0.009, 0.182] |
| Pulmonary fibrosis | 3000 | 0.992 +/- 0.005 | [0.888, 0.998] | 0.329 +/- 0.326 | [-0.066, 0.998] | 0.594 +/- 0.063 | [0.266, 0.795] | 0.047 +/- 0.022 | [0.011, 0.172] |
| All | 27000 | 0.991 +/- 0.007 | [0.781, 0.999] | 0.269 +/- 0.282 | [-0.172, 0.999] | 0.529 +/- 0.087 | [0.176, 0.868] | 0.045 +/- 0.020 | [0.009, 0.295] |

### Overall Min / Max per Signal (DenseNet-121, 27,000 rows)

| signal | min | max | mean | std | nan_count |
| --- | --- | --- | --- | --- | --- |
| stability | 0.780512 | 0.998958 | 0.990595 | 0.006510 | 0 |
| agreement | -0.172033 | 0.998563 | 0.269004 | 0.281775 | 0 |
| localisation | 0.175501 | 0.868363 | 0.529331 | 0.087178 | 0 |
| discriminativeness | 0.008854 | 0.295178 | 0.045217 | 0.020382 | 0 |

### Exported Figures (`export/figures/`)

- `overlays.png` — Copied from `signal/results/figures/overlays.png`: 6 sample Grad-CAM++ overlays with ensemble top target and probability.
- `risk_coverage.png` — Copied from `analysis/results/figures/risk_coverage.png`: selective-prediction risk-coverage curves for M0 vs M7.
- `lime_shap_overlays.png` — Rendered locally from `lime and shap/results/signals/lime_shap_B_maps20.npz` (first 6 Subset B images): side-by-side chest X-ray, Grad-CAM++, LIME, and SHAP overlays (no pre-rendered PNGs existed inside `lime and shap/results/`).

---

## 3. LIME AND SHAP (`lime and shap/results/`)

- **Files found:**
  - `lime and shap/results/signals/lime_shap_B.csv.gz` (`300` rows, `0` NaNs)
  - `lime and shap/results/signals/chunk_lime_shap_000.csv.gz` through `chunk_lime_shap_014.csv.gz` (`15` chunks x `20` rows)
  - `lime and shap/results/signals/lime_shap_B_maps20.npz` (`20` saved arrays of 224x224 `images_u8`, `gradcampp`, `lime`, `shap`)
  - `lime and shap/results/subsets/B.csv` (`300` image IDs)
  - `lime and shap/results/calibration.json` (identical to `evalution/results/calibration.json`)
  - `lime and shap/results/preds/external_predictions.csv.gz` (`135,000` rows)
  - No standalone `.log`, `.txt`, or pre-rendered `.png` image files existed inside `lime and shap/` (`MISSING FILE: lime and shap/results/figures/*.png`); visual preview `export/figures/lime_shap_overlays.png` was rendered from `lime_shap_B_maps20.npz`.

### Reported Parameters & Summary Metrics (from `lime_shap_B.csv.gz` & `src/xai/lime_shap.py`)

- **Number of images used:** `300` (first 300 images of Subset A = Subset B; `0` NaNs)
- **Model explained:** `DenseNet-121` (`densenet121/best.pt`), for each image's PRIMARY ensemble target (`argmax ens_prob`; for `Nodule/Mass`, whichever of `Mass`/`Nodule` has higher DenseNet-121 probability)
- **Findings distribution (8 of 9 targets appeared as primary target; `Consolidation` had 0):**

| target | n_images |
| --- | --- |
| Infiltration | 230 |
| Nodule/Mass | 19 |
| Cardiomegaly | 16 |
| Pleural effusion | 15 |
| Atelectasis | 12 |
| Pleural thickening | 4 |
| Pneumothorax | 2 |
| Pulmonary fibrosis | 2 |

- **Parameters (from code in `lime and shap/project60-xai-cxr/src/xai/`):**
  - **LIME:** `lime.lime_image.LimeImageExplainer`, `num_samples=1000`, `batch_size=100` on GPU, default quickshift segmentation (`kernel_size=4, max_dist=200, ratio=0.2`), `top_labels=None`, positive weights only scaled `[0, 1]`
  - **SHAP:** `shap.GradientExplainer`, background of `20` random NIH `train` images (`seed=42`), `nsamples=50`, `abs(shap_values)` summed across channels scaled `[0, 1]`
- **Measured Runtime & Agreement Metrics across 300 images:**

| metric | mean | std | median | min | max | nan_count |
| --- | --- | --- | --- | --- | --- | --- |
| spearman_lime_gc | 0.3153 | 0.1800 | 0.3289 | -0.2949 | 0.7297 | 0 |
| spearman_shap_gc | 0.4280 | 0.1128 | 0.4232 | -0.0459 | 0.6791 | 0 |
| spearman_lime_shap | 0.1552 | 0.1458 | 0.1653 | -0.3105 | 0.5281 | 0 |
| iou_lime_gc | 0.2759 | 0.1168 | 0.2660 | 0.0050 | 0.7303 | 0 |
| iou_shap_gc | 0.2202 | 0.0908 | 0.1953 | 0.0663 | 0.5391 | 0 |
| iou_lime_shap | 0.1789 | 0.0711 | 0.1706 | 0.0448 | 0.4158 | 0 |
| seconds_lime | 4.6537 | 0.1436 | 4.6354 | 4.4000 | 5.5456 | 0 |
| seconds_shap | 0.4943 | 0.0333 | 0.4752 | 0.4668 | 0.5864 | 0 |

### `lime_shap_B_maps20.npz` Contents (First 20 Images)

| array_key | shape | dtype |
| --- | --- | --- |
| image_ids | (20,) | <U32 |
| targets | (20,) | <U16 |
| class_indices | (20,) | int64 |
| images_u8 | (20, 224, 224) | uint8 |
| gradcampp | (20, 224, 224) | float32 |
| lime | (20, 224, 224) | float32 |
| shap | (20, 224, 224) | float32 |

**First 20 image IDs & targets saved in `lime_shap_B_maps20.npz`:**

| image_id | primary_target | nih_class_idx |
| --- | --- | --- |
| 0812e5efe41ac63eb29583269843d8e2 | Infiltration | 3 |
| 2da15b8fd2790ca092771940ce03071d | Infiltration | 3 |
| 88269fab0e6f26be07c3b6a8f566b845 | Infiltration | 3 |
| 19b1cd4c282515de8cc36d61c45e096d | Infiltration | 3 |
| 4e154f05114042c5216a7554989b8e9e | Infiltration | 3 |
| 7e20b83bce6da017ebe4ce49535232d3 | Infiltration | 3 |
| 7acf137fcd503834c79b7a151dd934f0 | Infiltration | 3 |
| 75e880206b3b895f5fee6f7641888079 | Infiltration | 3 |
| 589aec575887eee825f2a0691d30cc69 | Infiltration | 3 |
| b2c2fe47d60c98c9e3064bb0c569104b | Infiltration | 3 |
| 41a95ec8dafbc08bf62528825bff13c5 | Infiltration | 3 |
| a1c087e1351974f297bd948227483dd4 | Infiltration | 3 |
| 8cbbc48f4f7d217892a6caff8152dc6d | Infiltration | 3 |
| b40a6f0ea09c4d305ef296e0d8b73cde | Infiltration | 3 |
| 620664ee95e4f58879e35869ae08c12a | Infiltration | 3 |
| 67fbbda75755440dbea348c3fd5d1e2d | Infiltration | 3 |
| e3c9c54cbd1ca5e2dfec4d5f95c1fb65 | Cardiomegaly | 1 |
| 75bfa455b272abe5205fa73695322558 | Infiltration | 3 |
| 65dfd8ef3a4201185c6fd6e9135cb20d | Pleural effusion | 2 |
| b4eb5760719ce078b1c65c3592b43fd0 | Infiltration | 3 |

### LIME & SHAP Figure Copied/Rendered into `export/figures/`

- `export/figures/lime_shap_overlays.png` — Rendered from `lime_shap_B_maps20.npz` showing the original 224x224 X-ray alongside DenseNet-121 Grad-CAM++, LIME (positive weights), and SHAP (channel-summed abs) overlays for the first 6 Subset B images.

### Full Table: `lime and shap/results/signals/lime_shap_B.csv.gz` (300 rows)

| image_id | target | spearman_lime_gc | spearman_shap_gc | spearman_lime_shap | iou_lime_gc | iou_shap_gc | iou_lime_shap | seconds_lime | seconds_shap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0812e5efe41ac63eb29583269843d8e2 | Infiltration | 0.2300 | 0.4436 | 0.1650 | 0.3310 | 0.2082 | 0.2715 | 5.5456 | 0.5864 |
| 2da15b8fd2790ca092771940ce03071d | Infiltration | 0.2697 | 0.4669 | 0.0442 | 0.1787 | 0.1859 | 0.0742 | 4.6934 | 0.5408 |
| 88269fab0e6f26be07c3b6a8f566b845 | Infiltration | 0.4031 | 0.4828 | 0.2341 | 0.3782 | 0.2095 | 0.2449 | 4.8321 | 0.5365 |
| 19b1cd4c282515de8cc36d61c45e096d | Infiltration | 0.2207 | 0.3842 | 0.0494 | 0.1399 | 0.1874 | 0.1219 | 4.9368 | 0.5408 |
| 4e154f05114042c5216a7554989b8e9e | Infiltration | 0.3312 | 0.3481 | 0.1685 | 0.2238 | 0.1648 | 0.1967 | 4.8560 | 0.5431 |
| 7e20b83bce6da017ebe4ce49535232d3 | Infiltration | 0.2540 | 0.4178 | -0.0257 | 0.2445 | 0.1299 | 0.1545 | 4.9479 | 0.5367 |
| 7acf137fcd503834c79b7a151dd934f0 | Infiltration | 0.4378 | 0.4586 | 0.2510 | 0.3050 | 0.2037 | 0.1435 | 4.7980 | 0.5343 |
| 75e880206b3b895f5fee6f7641888079 | Infiltration | 0.1841 | 0.2336 | -0.0213 | 0.2465 | 0.1299 | 0.1265 | 4.8006 | 0.5455 |
| 589aec575887eee825f2a0691d30cc69 | Infiltration | 0.3209 | 0.3798 | 0.1997 | 0.3490 | 0.2170 | 0.1902 | 4.9254 | 0.5469 |
| b2c2fe47d60c98c9e3064bb0c569104b | Infiltration | 0.2919 | 0.3281 | -0.0027 | 0.1643 | 0.1752 | 0.0784 | 4.8666 | 0.5466 |
| 41a95ec8dafbc08bf62528825bff13c5 | Infiltration | 0.2561 | 0.3766 | 0.2035 | 0.1529 | 0.1322 | 0.1591 | 4.8931 | 0.5487 |
| a1c087e1351974f297bd948227483dd4 | Infiltration | 0.3577 | 0.3869 | 0.2009 | 0.3012 | 0.2172 | 0.1550 | 4.9179 | 0.5455 |
| 8cbbc48f4f7d217892a6caff8152dc6d | Infiltration | 0.4640 | 0.3666 | 0.1229 | 0.2071 | 0.1367 | 0.1410 | 4.8276 | 0.5490 |
| b40a6f0ea09c4d305ef296e0d8b73cde | Infiltration | 0.2231 | 0.3281 | 0.0380 | 0.1087 | 0.1807 | 0.0995 | 4.8616 | 0.5507 |
| 620664ee95e4f58879e35869ae08c12a | Infiltration | 0.0137 | 0.4009 | 0.1572 | 0.0941 | 0.1396 | 0.1454 | 4.9092 | 0.5522 |
| 67fbbda75755440dbea348c3fd5d1e2d | Infiltration | 0.3090 | 0.3405 | 0.0577 | 0.2551 | 0.1602 | 0.2004 | 4.9543 | 0.5494 |
| e3c9c54cbd1ca5e2dfec4d5f95c1fb65 | Cardiomegaly | 0.3705 | 0.5379 | 0.2278 | 0.4855 | 0.3753 | 0.3247 | 4.9582 | 0.5459 |
| 75bfa455b272abe5205fa73695322558 | Infiltration | 0.0479 | 0.4505 | 0.0291 | 0.2272 | 0.2212 | 0.1805 | 4.8117 | 0.5517 |
| 65dfd8ef3a4201185c6fd6e9135cb20d | Pleural effusion | 0.4690 | 0.4422 | 0.3519 | 0.2534 | 0.2986 | 0.1358 | 4.6465 | 0.5569 |
| b4eb5760719ce078b1c65c3592b43fd0 | Infiltration | 0.4212 | 0.2825 | 0.1878 | 0.2880 | 0.1161 | 0.1308 | 4.9100 | 0.5563 |
| 77fc5f5e64044d3a4549a5fc025a3339 | Infiltration | 0.4095 | 0.3925 | 0.1750 | 0.2740 | 0.2119 | 0.2133 | 4.6626 | 0.4700 |
| 3033cf4aadc4811b5e714fb3fe295a4e | Infiltration | 0.4905 | 0.5955 | 0.3839 | 0.5338 | 0.3235 | 0.3180 | 4.4823 | 0.4728 |
| 3776c22d10dcc44c0eb8bc6695d971c6 | Cardiomegaly | 0.2888 | 0.6476 | 0.2491 | 0.2425 | 0.4518 | 0.1971 | 4.5401 | 0.4718 |
| 730ee58d327ab8bcdf8167683c71f565 | Infiltration | 0.2486 | 0.3879 | 0.1030 | 0.2516 | 0.1379 | 0.2085 | 4.6611 | 0.4725 |
| ac577f85ee3ffcf7bce2fc694a158b91 | Infiltration | 0.1076 | 0.3612 | -0.0034 | 0.1184 | 0.2011 | 0.1375 | 4.6582 | 0.4751 |
| 541ae3d4d0b3cc6d4bd4d0bbcfe9ab1c | Infiltration | 0.2488 | 0.5019 | 0.1963 | 0.2371 | 0.2792 | 0.2006 | 4.6917 | 0.4724 |
| 0b5d222662dfa80d7ba8b101bb88e20c | Infiltration | 0.2292 | 0.4050 | 0.1739 | 0.2619 | 0.1961 | 0.2343 | 4.8302 | 0.4755 |
| ce2c5376b597eb067395da4c7f9960aa | Pleural effusion | 0.7297 | 0.4145 | 0.3815 | 0.4537 | 0.2637 | 0.3048 | 4.4689 | 0.4751 |
| 5938d1edca572c6168c83190a35b4504 | Pleural effusion | 0.6499 | 0.3586 | 0.3473 | 0.4656 | 0.2403 | 0.2459 | 4.6410 | 0.4729 |
| e1c0b0ced144d120031e7f60048bd3a0 | Infiltration | 0.2720 | 0.3776 | 0.0572 | 0.1327 | 0.1803 | 0.1229 | 4.6113 | 0.4759 |
| d6a23b22b844af6f330145bce09c23a5 | Infiltration | 0.1908 | 0.4154 | 0.1503 | 0.2852 | 0.2533 | 0.1837 | 4.7578 | 0.4781 |
| b1aca5f95239f094040863a9052cbb88 | Infiltration | 0.5410 | 0.4051 | 0.0996 | 0.3814 | 0.1885 | 0.1489 | 4.4990 | 0.4732 |
| d61017cc5171bace0d883ef6d9dd3f83 | Infiltration | 0.4553 | 0.4912 | 0.2288 | 0.2804 | 0.2017 | 0.2056 | 4.6190 | 0.4691 |
| cc98da13c817495f32b5ccab2b009cd3 | Infiltration | 0.5497 | 0.4009 | 0.1637 | 0.3753 | 0.1962 | 0.2079 | 4.5829 | 0.4800 |
| 1b69ddeb38c7c536d284bb854f86d00e | Infiltration | 0.1877 | 0.2568 | -0.0063 | 0.2414 | 0.1105 | 0.1187 | 4.6369 | 0.4825 |
| 320636f4d907fe2a72073b7b5fe33f86 | Pleural effusion | 0.3762 | 0.4572 | 0.1775 | 0.3546 | 0.3230 | 0.3089 | 4.6635 | 0.4819 |
| 2f8160d8dd8bf8ba153b96fa07d5ec73 | Infiltration | 0.2785 | 0.4959 | 0.1335 | 0.2321 | 0.2167 | 0.1572 | 4.7326 | 0.4848 |
| 3c4863368b0bf5c811a52e24fa2cd2d8 | Atelectasis | 0.4791 | 0.5831 | 0.3233 | 0.3055 | 0.3350 | 0.2308 | 4.4975 | 0.5339 |
| 39e1084eccfc3b7961eb19ea7ecaa8b7 | Nodule/Mass | 0.3783 | 0.6710 | 0.3257 | 0.3588 | 0.4979 | 0.3314 | 4.8444 | 0.5525 |
| 549ae7f057e9a4197918cfd25f13bfb6 | Infiltration | 0.4096 | 0.3282 | 0.0298 | 0.3230 | 0.1687 | 0.1117 | 4.9923 | 0.5633 |
| fb65f00dc9ea6fe17670ad9564e41db5 | Infiltration | 0.2672 | 0.3129 | 0.1120 | 0.3697 | 0.1659 | 0.1806 | 4.6679 | 0.4734 |
| f9a0f4bd4bb3553af6e939362bbba5d6 | Nodule/Mass | 0.3148 | 0.6554 | 0.2587 | 0.4514 | 0.5003 | 0.3834 | 4.6896 | 0.4774 |
| f89143595274fa6016f6eec550442af9 | Infiltration | 0.6351 | 0.5025 | 0.3435 | 0.2659 | 0.1687 | 0.1771 | 4.5900 | 0.4732 |
| 8fc79a203e64c849cd6b176be004534d | Infiltration | 0.4040 | 0.4239 | 0.0431 | 0.3060 | 0.1613 | 0.1107 | 4.6493 | 0.4756 |
| f928a51ea8caec18a6d4aa56672b32b5 | Infiltration | 0.2226 | 0.2840 | -0.0558 | 0.2581 | 0.1214 | 0.0743 | 4.5632 | 0.4740 |
| 06efcd37617307118fd48b3a493c133b | Atelectasis | 0.5137 | 0.4671 | 0.2911 | 0.2827 | 0.3241 | 0.2166 | 4.5897 | 0.4736 |
| 954ba15a1e8ab492c5b7ddfc2a48653e | Infiltration | 0.2265 | 0.5530 | 0.0722 | 0.0499 | 0.2694 | 0.1116 | 4.6527 | 0.4718 |
| 1990c7fbf357c2f77321b07c706d7c0d | Infiltration | 0.4536 | 0.5029 | 0.4185 | 0.1742 | 0.2825 | 0.1795 | 4.5811 | 0.4728 |
| 01f57c9a402a8b1ba7a654d7d13b55ce | Infiltration | 0.0483 | 0.3734 | 0.1245 | 0.1945 | 0.1684 | 0.1467 | 4.5965 | 0.4831 |
| fec3d23bab6ec6e296db2954b31c74c4 | Infiltration | 0.1186 | 0.3138 | 0.0493 | 0.1501 | 0.1832 | 0.0686 | 4.6180 | 0.4728 |
| 550d23f39934576f061807a954b7ae93 | Infiltration | 0.3530 | 0.3961 | 0.2567 | 0.3517 | 0.1936 | 0.2493 | 4.5039 | 0.4736 |
| b186fcb786b8272c0153458c2ffa4391 | Atelectasis | 0.5039 | 0.4655 | 0.3644 | 0.3912 | 0.3133 | 0.2556 | 4.5563 | 0.4730 |
| 5789e4266faeb45b6a483cff6b83c5d1 | Infiltration | 0.5050 | 0.5015 | 0.2660 | 0.2967 | 0.2169 | 0.1428 | 4.6532 | 0.4766 |
| 3283c0e38a77249f38ca0c949862726a | Pleural effusion | 0.6298 | 0.5249 | 0.3582 | 0.5587 | 0.3636 | 0.2321 | 4.5993 | 0.4752 |
| a5e10cc03b2e639ad9f6cc3c56eb801d | Infiltration | 0.6108 | 0.2485 | 0.1780 | 0.3390 | 0.1430 | 0.1744 | 4.6885 | 0.4735 |
| 58bfe68d45f17aae1f4ffb9b5db6d6f8 | Infiltration | 0.4808 | 0.3769 | 0.2944 | 0.3343 | 0.1685 | 0.2655 | 4.4618 | 0.4887 |
| 65b03bfabde9fb910eacbbcb9d75c900 | Infiltration | -0.1426 | 0.4501 | 0.0989 | 0.1512 | 0.1951 | 0.1575 | 4.5920 | 0.5527 |
| 4d01d09027d1d1e0513de4c8b4fc20e1 | Atelectasis | 0.4074 | 0.4766 | 0.1572 | 0.3926 | 0.2573 | 0.2418 | 4.7303 | 0.5553 |
| 80615519a6e4a619f88f76994b4a05ad | Pleural thickening | 0.3868 | 0.6096 | 0.2614 | 0.3340 | 0.3851 | 0.2526 | 4.7647 | 0.5498 |
| 73677ea9100c2fc6b88ba7442c90bcf9 | Pleural thickening | 0.6834 | 0.4964 | 0.2542 | 0.2905 | 0.3621 | 0.1849 | 4.8291 | 0.5490 |
| 0f8a78e1090c840b4455772fe92d7586 | Infiltration | 0.4731 | 0.4260 | 0.2744 | 0.3660 | 0.1900 | 0.1882 | 4.6229 | 0.4713 |
| 3d100048eee5507768634d2733c59b6a | Infiltration | 0.2964 | 0.4026 | 0.1916 | 0.3007 | 0.1461 | 0.2030 | 4.5484 | 0.4735 |
| 9a1781dd524b50ec31f94c184bbb6b4c | Infiltration | 0.3646 | 0.4533 | 0.3047 | 0.2322 | 0.2109 | 0.2401 | 4.5895 | 0.4687 |
| 29110d696fc497e051c2d2eacca67c44 | Infiltration | 0.4772 | 0.5143 | 0.2013 | 0.3674 | 0.2223 | 0.2221 | 4.4137 | 0.4688 |
| a849dd2c7a1826b6404e0018d6a5ca8e | Infiltration | 0.1745 | 0.3736 | 0.0918 | 0.1775 | 0.1477 | 0.0739 | 4.7164 | 0.4708 |
| fb929e0efd696fe0f54902da5e7ec57a | Pleural effusion | 0.5452 | 0.5022 | 0.2686 | 0.2889 | 0.2352 | 0.1633 | 4.6729 | 0.4730 |
| 1d2c0ac10d4b141cda8b549c34848b4f | Pleural thickening | 0.0028 | 0.5250 | 0.0884 | 0.0412 | 0.2612 | 0.1376 | 4.4617 | 0.4735 |
| 36fb4eaf5da9525924d1b4ff5bdbd52f | Infiltration | -0.0566 | 0.2986 | -0.0415 | 0.1957 | 0.1654 | 0.1320 | 4.5927 | 0.4744 |
| 2a3308874776a5824f84b6ec3fee10b1 | Cardiomegaly | 0.4599 | 0.6373 | 0.4321 | 0.4394 | 0.3959 | 0.2920 | 4.6062 | 0.4668 |
| ddc2e81bc04195f7f72109ee5873a2fb | Cardiomegaly | 0.5950 | 0.6725 | 0.3916 | 0.6592 | 0.3870 | 0.3197 | 4.6385 | 0.4715 |
| 8ce5061ba0f285cd7d2763473d94a2fc | Infiltration | 0.2770 | 0.4127 | 0.1642 | 0.2110 | 0.1816 | 0.2350 | 4.6279 | 0.4712 |
| 4113bf958daeb1b468c147801007dfc3 | Infiltration | -0.0811 | 0.4842 | -0.2418 | 0.0678 | 0.2594 | 0.0663 | 4.4351 | 0.4731 |
| 011eb641c20dc4eaa472382849a99dd4 | Cardiomegaly | 0.4430 | 0.4953 | 0.2075 | 0.4225 | 0.3556 | 0.2542 | 4.4276 | 0.4755 |
| 48e4dde9aae77154fe693f8d439a8a08 | Infiltration | 0.2152 | 0.1955 | 0.0241 | 0.1534 | 0.0849 | 0.1148 | 4.7038 | 0.4716 |
| 70118a32803d77ba3518b6a02e1041c9 | Infiltration | 0.3870 | 0.4335 | 0.2210 | 0.4049 | 0.1574 | 0.1094 | 4.5050 | 0.4745 |
| 24d1fa9978d295c3f3eaf263384b598f | Infiltration | 0.1463 | 0.4912 | 0.0682 | 0.0470 | 0.2409 | 0.0917 | 4.4951 | 0.4942 |
| d99ee7158fccfc6add49cd6b8389fb55 | Infiltration | 0.3724 | 0.3031 | 0.1271 | 0.3266 | 0.1554 | 0.1737 | 4.7240 | 0.5231 |
| cdee8199f2b74923889994f67789dae8 | Cardiomegaly | 0.3283 | 0.4933 | 0.3424 | 0.4060 | 0.3733 | 0.3151 | 4.9249 | 0.5450 |
| 39d6a539dff8b1238a7b76410f62dd80 | Infiltration | 0.4279 | 0.5315 | 0.3411 | 0.2951 | 0.2394 | 0.2395 | 4.7375 | 0.5402 |
| 872fcda56bcda425012eef3cbf6ebf95 | Nodule/Mass | 0.5946 | 0.6641 | 0.4199 | 0.5362 | 0.4625 | 0.3831 | 4.9063 | 0.5525 |
| a7b45302018421978a752e4d09f3b73d | Infiltration | 0.4397 | 0.3854 | 0.3091 | 0.3115 | 0.1354 | 0.1345 | 4.5323 | 0.4748 |
| 7fccbf8d7cf537f74586ca8f1ab56fc1 | Cardiomegaly | 0.4227 | 0.6531 | 0.4037 | 0.4277 | 0.4857 | 0.4158 | 4.5687 | 0.4771 |
| bab58da5c7d82e57bd63dfa1d6e698a4 | Infiltration | 0.4798 | 0.3889 | 0.2317 | 0.2101 | 0.1683 | 0.2142 | 4.5606 | 0.4721 |
| 78665ea4f51dca2d2cb02f2c45e95745 | Infiltration | 0.4656 | 0.5197 | 0.2392 | 0.1892 | 0.2187 | 0.1656 | 4.7124 | 0.4746 |
| 046f839448acd6994ce6bb518656258d | Infiltration | 0.1857 | 0.4439 | 0.1066 | 0.2162 | 0.2208 | 0.1613 | 4.5348 | 0.4687 |
| 43c1e275bc208f31cc3b1a6c8fda1ea7 | Cardiomegaly | 0.2185 | 0.6646 | 0.2458 | 0.2823 | 0.4867 | 0.1746 | 4.7599 | 0.4767 |
| 587528f7700a11f9cbeae13bc7c24bc8 | Infiltration | 0.3848 | 0.3835 | 0.0986 | 0.3086 | 0.1760 | 0.1853 | 4.7400 | 0.4739 |
| a4ad3a5adfa6a22174acffb59997e1ee | Infiltration | 0.3409 | 0.4334 | 0.0581 | 0.3432 | 0.2085 | 0.1467 | 4.7467 | 0.4734 |
| a5a2a3b02ccb9c3145d553d269e4b0b8 | Cardiomegaly | 0.5464 | 0.6791 | 0.3913 | 0.3898 | 0.4909 | 0.2333 | 4.6647 | 0.4716 |
| 38d7d44f0a3b6c7129851d7ec6d9c001 | Atelectasis | 0.2397 | 0.4233 | -0.0411 | 0.2660 | 0.1944 | 0.0944 | 4.4000 | 0.4701 |
| 61a153c76cdd06fc381288fe5ef546eb | Infiltration | 0.3859 | 0.4974 | 0.1887 | 0.2460 | 0.2260 | 0.1582 | 4.5797 | 0.4750 |
| 3d4cff7ec8b3e2fe5b3f606880b45e7c | Infiltration | 0.6244 | 0.4298 | 0.2956 | 0.4044 | 0.2326 | 0.2390 | 4.6679 | 0.4750 |
| 12ede510c82b53705e33fa758ff03131 | Infiltration | 0.3586 | 0.4926 | 0.2124 | 0.1870 | 0.2563 | 0.1957 | 4.5542 | 0.4771 |
| ea21c8aba30e5357ba8b7bd388651d56 | Infiltration | 0.5114 | 0.2668 | 0.1934 | 0.2800 | 0.1625 | 0.1705 | 4.6135 | 0.4740 |
| 204184f1fb8dcc77dc393e9628b76345 | Infiltration | 0.2415 | 0.6016 | 0.2000 | 0.3961 | 0.3183 | 0.2886 | 4.5830 | 0.4907 |
| db8d818bc4047e5c02af17c31bb78009 | Nodule/Mass | 0.4871 | 0.6411 | 0.5281 | 0.4970 | 0.5391 | 0.3326 | 4.6210 | 0.5571 |
| 78d5ff1cb48bc317bd20d7e3ddae34f5 | Infiltration | 0.0541 | 0.3823 | -0.0599 | 0.1919 | 0.1915 | 0.1272 | 4.9253 | 0.5536 |
| 0ed4c066492aaa2e6f1772b84417e20f | Nodule/Mass | 0.4743 | 0.5634 | 0.3878 | 0.4334 | 0.3846 | 0.3234 | 4.9640 | 0.5479 |
| 62863bee894cbb15f96074e8da760b40 | Pneumothorax | 0.3763 | 0.5811 | 0.1574 | 0.3023 | 0.3318 | 0.1953 | 4.9319 | 0.5464 |
| 77f37186853d232b9b2db7e4e150ced9 | Cardiomegaly | 0.3252 | 0.6280 | 0.2206 | 0.4131 | 0.4577 | 0.3095 | 4.8012 | 0.5447 |
| 179caec60f7bf3c620c28350354861a1 | Infiltration | 0.6667 | 0.3453 | 0.1494 | 0.4108 | 0.1729 | 0.1835 | 4.6064 | 0.4752 |
| 66933a35e5d688feb7c68a2e01e73e70 | Infiltration | 0.0400 | 0.0992 | 0.1208 | 0.2168 | 0.1486 | 0.1438 | 4.6198 | 0.4732 |
| 7f1d7f3172c881299c6055db6ae127c1 | Infiltration | -0.1059 | 0.1617 | -0.3105 | 0.1746 | 0.1182 | 0.0507 | 4.6115 | 0.4715 |
| 609eb619fc23177db779067b5cc816a7 | Infiltration | 0.2564 | 0.2725 | 0.3110 | 0.3021 | 0.1614 | 0.1765 | 4.6776 | 0.4738 |
| 2333d8915a42791bd09ab3fd2e47ab21 | Infiltration | 0.4582 | 0.2709 | 0.3313 | 0.1967 | 0.1445 | 0.2024 | 4.6707 | 0.4757 |
| 34533f58509d06a7f3e4fdc82d1cec47 | Infiltration | -0.0111 | 0.4619 | -0.0216 | 0.1381 | 0.1939 | 0.1123 | 4.5626 | 0.4745 |
| 9c6749b3ef7e2726c71c7ba5035b3c07 | Atelectasis | 0.3251 | 0.4909 | 0.2397 | 0.2534 | 0.2938 | 0.2172 | 4.6793 | 0.4727 |
| cf51bd106d3022978750e35b4ff0e075 | Infiltration | 0.3181 | 0.4758 | 0.0225 | 0.4362 | 0.2310 | 0.1548 | 4.7402 | 0.4770 |
| e3c5ff1eb0d55039f3bbc3c4875543c3 | Pneumothorax | 0.4596 | 0.6669 | 0.3562 | 0.2703 | 0.3183 | 0.2384 | 4.6385 | 0.4750 |
| 0d31c772dcf5e2c8394099c0bcc20011 | Infiltration | 0.3201 | 0.3102 | 0.0189 | 0.3502 | 0.1038 | 0.0916 | 4.5192 | 0.4696 |
| 95b5b6f29ba51deea4fe7a8848a1b250 | Infiltration | 0.3646 | 0.4775 | 0.2925 | 0.2390 | 0.2774 | 0.1646 | 4.4827 | 0.4713 |
| c2209aca8dc71cfeba0ac0f9ad5f0f45 | Infiltration | 0.4284 | 0.4213 | 0.2552 | 0.3106 | 0.1717 | 0.2053 | 4.4187 | 0.4743 |
| e9a65bda8bb5f0e934088431ce9e44a5 | Infiltration | 0.1803 | 0.3883 | 0.1483 | 0.2505 | 0.1959 | 0.1768 | 4.5861 | 0.4753 |
| 76efe4fb7983661f924e25eb3d65f4f8 | Infiltration | 0.0580 | 0.3561 | -0.0710 | 0.1720 | 0.1900 | 0.1146 | 4.5726 | 0.4719 |
| 51c6734c151658e86413813899a155f2 | Infiltration | 0.3107 | 0.4731 | 0.2189 | 0.1620 | 0.2230 | 0.1598 | 4.5762 | 0.4886 |
| afaff30239cccb77267d94841bbd4280 | Infiltration | 0.3458 | 0.2712 | 0.1324 | 0.2780 | 0.1604 | 0.2026 | 4.7838 | 0.5579 |
| 6ae1f2a68752f912d24269a34302dd5c | Infiltration | 0.4320 | 0.4570 | 0.2671 | 0.4058 | 0.2118 | 0.1723 | 4.9574 | 0.5545 |
| 1932e3ca2084c4ef9ee98c747cd21f16 | Infiltration | 0.5905 | 0.5112 | 0.3714 | 0.3833 | 0.2674 | 0.2805 | 4.7955 | 0.5602 |
| 92e5d2d36ee724738906a15a54647d0e | Infiltration | 0.4967 | 0.4994 | 0.3803 | 0.2505 | 0.2518 | 0.2236 | 4.8134 | 0.5539 |
| 7dbccd763c4ffbfd0d6b841fb5e4337a | Infiltration | 0.1094 | 0.5067 | 0.1533 | 0.2882 | 0.2826 | 0.2195 | 4.8379 | 0.5588 |
| 22e7c92282658cc02aece27a97346814 | Infiltration | -0.0572 | 0.3941 | 0.1600 | 0.1584 | 0.1974 | 0.2033 | 4.4812 | 0.4782 |
| 3a2afe680c468e809c808a8c456412f9 | Infiltration | 0.4684 | 0.4123 | 0.0877 | 0.2341 | 0.2125 | 0.1600 | 4.4624 | 0.4765 |
| ddcd8866dd04a1b1e87bbcf3ab9c6760 | Infiltration | 0.4291 | 0.4722 | 0.2648 | 0.2897 | 0.2165 | 0.1923 | 4.4078 | 0.4739 |
| 5e808e9cbcb8cb66f3c798e9e5ea4e03 | Infiltration | 0.0961 | 0.3699 | -0.1169 | 0.1546 | 0.1899 | 0.1148 | 4.4269 | 0.4713 |
| 682b61023d547b7b92f47dfdea263775 | Infiltration | 0.3249 | 0.4038 | 0.2068 | 0.2488 | 0.2066 | 0.1712 | 4.6804 | 0.4743 |
| fa9cd1a78a6d2d8d6e918a8c4125faf4 | Nodule/Mass | 0.5242 | 0.6511 | 0.4687 | 0.3321 | 0.4741 | 0.2385 | 4.5668 | 0.4740 |
| 78057413f8f7e8a3b1decc815e1f509e | Infiltration | 0.2658 | 0.4255 | 0.2268 | 0.1647 | 0.1781 | 0.1616 | 4.5343 | 0.4715 |
| 30174f91133f986dd4f8f95d2b2d92b2 | Infiltration | 0.3293 | 0.2704 | 0.0582 | 0.0944 | 0.1160 | 0.1254 | 4.6910 | 0.4715 |
| c699f16ba0b86f474390da9515bcad7a | Nodule/Mass | 0.4859 | 0.5131 | 0.3316 | 0.3785 | 0.2079 | 0.2320 | 4.6325 | 0.4770 |
| 0a380c45055b031c116507bdc5acff33 | Infiltration | 0.1011 | 0.4839 | 0.1952 | 0.0637 | 0.2056 | 0.1209 | 4.6670 | 0.4775 |
| a340f6b48cac7f561fd07809cb4bed96 | Nodule/Mass | 0.2170 | 0.4338 | 0.0747 | 0.3447 | 0.2566 | 0.1780 | 4.6762 | 0.4733 |
| 8acbe4fb1e5a886042029febc6700af2 | Nodule/Mass | 0.1903 | 0.6559 | 0.2260 | 0.4371 | 0.5060 | 0.3115 | 4.5326 | 0.4757 |
| 86e9cd395b754516f0dcf8a317e30517 | Infiltration | 0.4980 | 0.4010 | 0.1446 | 0.2158 | 0.2050 | 0.1597 | 4.4811 | 0.4704 |
| d7c148eb16f56462447f7f9c78ce390d | Nodule/Mass | 0.5461 | 0.6052 | 0.2918 | 0.5579 | 0.3679 | 0.2810 | 4.5125 | 0.4712 |
| 5bd0a4fb48956b4c2a8262d8be988b32 | Infiltration | 0.5033 | 0.4590 | 0.1656 | 0.3377 | 0.1981 | 0.1993 | 4.6456 | 0.4857 |
| 1d0b8741c4689494aed1c1859eb891dc | Infiltration | 0.1598 | 0.4707 | 0.0526 | 0.1580 | 0.1822 | 0.1933 | 4.7093 | 0.5499 |
| 5c236bd87dff8c15d259c70b842620aa | Pleural effusion | 0.5001 | 0.4630 | 0.4137 | 0.4751 | 0.3250 | 0.2698 | 4.7631 | 0.5496 |
| 365dd4b12d6577d57e3320387c9ce858 | Infiltration | 0.4003 | 0.4805 | 0.1509 | 0.2480 | 0.2022 | 0.1367 | 5.0191 | 0.5487 |
| ba4a00ea7764b5ee772792a50531e9e7 | Infiltration | 0.3907 | 0.4662 | 0.2040 | 0.1329 | 0.2053 | 0.1569 | 4.7080 | 0.5450 |
| 369dc4f999b9cb4d88490888f80d627f | Infiltration | 0.2804 | 0.3951 | 0.2101 | 0.3745 | 0.2071 | 0.2259 | 4.8911 | 0.5556 |
| 87b373cd66e008bb0f99800b7e209dda | Infiltration | -0.0003 | -0.0459 | -0.0981 | 0.1260 | 0.1049 | 0.1161 | 4.7815 | 0.4727 |
| d8320524c2cce187d2d2bb4ef6afe524 | Infiltration | 0.1793 | 0.4579 | 0.2105 | 0.1640 | 0.1705 | 0.2055 | 4.5818 | 0.4714 |
| e05927c0210f5294f42c0c5b7cd578a6 | Infiltration | 0.3068 | 0.3405 | -0.0492 | 0.2852 | 0.1763 | 0.1462 | 4.5332 | 0.4723 |
| 8a654a0fc53909fa09b27597e3c1d069 | Infiltration | 0.2501 | 0.4199 | 0.1306 | 0.1144 | 0.1527 | 0.0838 | 4.7671 | 0.4725 |
| ae7b53264e15eb70be99f742a591e705 | Infiltration | 0.2549 | 0.4777 | -0.0139 | 0.1989 | 0.1395 | 0.1360 | 4.5548 | 0.4763 |
| 0211f9fe31142ba1e25fb6a2ea3fea38 | Infiltration | 0.3319 | 0.3598 | 0.1027 | 0.2654 | 0.1412 | 0.1383 | 4.6675 | 0.4754 |
| 56a6d57292da3fb9cd59b65a7a01009a | Infiltration | 0.4018 | 0.4134 | 0.1575 | 0.2951 | 0.1982 | 0.1467 | 4.7365 | 0.4753 |
| 018ea9aab6d856c9f9f299b11504de4e | Infiltration | 0.2224 | 0.4569 | 0.1988 | 0.2424 | 0.1998 | 0.1197 | 4.6141 | 0.4762 |
| 91e4d6c6f6b7527f7963c2ed2f947a4a | Cardiomegaly | 0.1842 | 0.6058 | 0.2891 | 0.3484 | 0.3258 | 0.2948 | 4.5906 | 0.4727 |
| 47ef2a8348be7693bf8c85b4d8b0e7bc | Infiltration | 0.3852 | 0.4049 | 0.3225 | 0.1230 | 0.1863 | 0.1769 | 4.6891 | 0.4719 |
| e295e1f2ce1695b80db68a73c6042d99 | Nodule/Mass | 0.0437 | 0.3760 | 0.0511 | 0.2464 | 0.2475 | 0.1760 | 4.5856 | 0.4721 |
| d44deb5774617d3e89893bae3994489f | Infiltration | 0.2718 | 0.2898 | 0.0792 | 0.2481 | 0.1344 | 0.1904 | 4.5405 | 0.4741 |
| 814f827e7a880b60b0ab01a9a9335b15 | Infiltration | 0.1139 | 0.4162 | 0.0572 | 0.1684 | 0.2082 | 0.1294 | 4.4203 | 0.4706 |
| 0a8d69d1c45bece901929db269a5e6cf | Infiltration | 0.2579 | 0.3462 | 0.1442 | 0.3440 | 0.1454 | 0.0955 | 4.4916 | 0.4670 |
| 04aed38b30c4de9461c8a9940e99d811 | Infiltration | 0.2246 | 0.2679 | -0.1075 | 0.0971 | 0.1486 | 0.0799 | 4.4749 | 0.4866 |
| ac74ec4ce879ddfe2cb00be038821457 | Infiltration | 0.1574 | 0.4188 | 0.0408 | 0.1406 | 0.1674 | 0.1220 | 4.7268 | 0.5529 |
| e2084ce46863db6a9f019c5cf0256706 | Infiltration | 0.5608 | 0.4739 | 0.2226 | 0.2923 | 0.1895 | 0.0771 | 4.8720 | 0.5446 |
| b73a869bb8f8397e10c6910a0bd8072f | Infiltration | 0.1652 | 0.3260 | 0.2262 | 0.3721 | 0.2072 | 0.2360 | 4.7406 | 0.5484 |
| afde6a807c7baaf25e823bd9865f4891 | Infiltration | 0.1895 | 0.2987 | 0.1205 | 0.0999 | 0.1515 | 0.1342 | 4.8652 | 0.5505 |
| b33a4f3c2dfffd395d40bfefacf9cd3f | Infiltration | 0.2982 | 0.5234 | -0.1444 | 0.3150 | 0.1527 | 0.0604 | 4.9177 | 0.5562 |
| 6ffe65340f826e792152fead8ba577d4 | Infiltration | 0.2496 | 0.4306 | 0.2309 | 0.1321 | 0.1891 | 0.1831 | 4.5039 | 0.4748 |
| 8fd72a5ede4e6f75961080e5cfaa1b5e | Infiltration | 0.1688 | 0.4524 | 0.0163 | 0.1806 | 0.2201 | 0.2119 | 4.6639 | 0.4752 |
| 0e1db1a49e1775df6b9e971869600d9f | Infiltration | 0.5392 | 0.2760 | 0.2422 | 0.3907 | 0.2116 | 0.2272 | 4.7992 | 0.4737 |
| e8acde7bd3c521671dae97d0a75cdde0 | Infiltration | 0.3036 | 0.3545 | 0.0789 | 0.1623 | 0.1804 | 0.1562 | 4.5121 | 0.4714 |
| 302b0d070d5150b91bafc935e94a847b | Infiltration | 0.1815 | 0.1864 | -0.0134 | 0.1637 | 0.1378 | 0.0973 | 4.7988 | 0.4705 |
| 1d9c6b2d965a1eb5bacb24df247005df | Infiltration | 0.4916 | 0.2976 | 0.1257 | 0.3095 | 0.1617 | 0.1673 | 4.6551 | 0.4710 |
| e563c35ddd67c5124a6787e474dfa319 | Infiltration | 0.1313 | 0.4246 | 0.0420 | 0.1946 | 0.1258 | 0.1531 | 4.4869 | 0.4683 |
| d6b38dc0d4cb99ead6ff30cc999f17ca | Infiltration | 0.3681 | 0.3529 | 0.1025 | 0.2911 | 0.1344 | 0.0981 | 4.4203 | 0.4726 |
| 89068be45da02828aa9841f9901c845f | Infiltration | 0.5539 | 0.3397 | 0.1833 | 0.1598 | 0.1795 | 0.1594 | 4.6643 | 0.4758 |
| 9ef084b09e407e4f8f00932602d1a88d | Pleural effusion | 0.4821 | 0.4820 | 0.3676 | 0.4700 | 0.3591 | 0.3598 | 4.6256 | 0.4740 |
| f54020dccd3bbf5de3e728dd3e84cf94 | Infiltration | 0.2738 | 0.2124 | 0.1760 | 0.2145 | 0.1444 | 0.1829 | 4.6242 | 0.4739 |
| 0e34e49f693b5582914ab0a971a9e575 | Infiltration | 0.3272 | 0.4513 | 0.2316 | 0.2349 | 0.1657 | 0.1340 | 4.5871 | 0.4742 |
| efa671428db52bd396b81f921d3f20d8 | Infiltration | -0.0305 | 0.3632 | -0.1765 | 0.1486 | 0.1594 | 0.0833 | 4.6839 | 0.4729 |
| bf92628270ef3ecdac680a0f18db39b7 | Infiltration | 0.2054 | 0.3560 | 0.0487 | 0.2495 | 0.1467 | 0.1644 | 4.4805 | 0.4698 |
| d2eba3b4a06d7b0df1e0490bb9091743 | Infiltration | 0.3520 | 0.3788 | 0.1709 | 0.2477 | 0.1760 | 0.1230 | 4.6060 | 0.4969 |
| c341b3f8a0353bab2ec49147b97ce9d0 | Infiltration | 0.3308 | 0.4578 | 0.2447 | 0.1741 | 0.1736 | 0.1709 | 4.7019 | 0.5319 |
| c47bf1efb40dc9e8eb8975abcb539ab8 | Pulmonary fibrosis | 0.5326 | 0.5871 | 0.4392 | 0.3174 | 0.3325 | 0.2043 | 4.6677 | 0.5449 |
| 4c45e0b9cd4114eecc4510fdd5a5f15a | Infiltration | 0.4189 | 0.4420 | 0.0490 | 0.4295 | 0.1647 | 0.1139 | 4.7538 | 0.5500 |
| 20e27597c972c6e7fdb4d1e7638e227e | Nodule/Mass | 0.2154 | 0.5991 | 0.2072 | 0.4274 | 0.4245 | 0.2914 | 4.6382 | 0.5477 |
| 2f4573aa154b6ee5f4ba4dc90626f5ec | Infiltration | 0.2189 | 0.2931 | -0.0051 | 0.1396 | 0.1760 | 0.1150 | 4.7722 | 0.5625 |
| e04ec49ca9110f5e30e46394a2f1c894 | Infiltration | 0.5060 | 0.3776 | 0.2328 | 0.3282 | 0.2222 | 0.2234 | 4.4554 | 0.4751 |
| d5bc8c8b9de12a46268a83bff148bdf6 | Infiltration | 0.1805 | 0.3498 | 0.2081 | 0.1374 | 0.1761 | 0.1477 | 4.6799 | 0.4746 |
| 2b6b881ebefa187a82a2a51ea677298c | Cardiomegaly | 0.4216 | 0.5700 | 0.2282 | 0.6119 | 0.3712 | 0.3438 | 4.5210 | 0.4697 |
| c87d5f5e300b2c1b30b635750f60bc4b | Infiltration | 0.0082 | 0.2431 | -0.0107 | 0.1991 | 0.1403 | 0.1439 | 4.6732 | 0.4775 |
| bc0d2cb257b23eb0397b97c09935c371 | Infiltration | 0.1389 | 0.3524 | 0.1332 | 0.2624 | 0.1800 | 0.2011 | 4.6027 | 0.4790 |
| a04c2fea8970e28401d507e5db0c915f | Infiltration | 0.5074 | 0.4221 | 0.3167 | 0.2514 | 0.1956 | 0.1595 | 4.7216 | 0.4739 |
| 25a73bf0f701b9275c74fc23aa30e681 | Nodule/Mass | 0.2161 | 0.6135 | 0.1282 | 0.2429 | 0.3764 | 0.2382 | 4.6338 | 0.4726 |
| 78ac03ab2cd9f2e9c7b081761f44f665 | Infiltration | 0.0214 | 0.4695 | 0.1480 | 0.0732 | 0.2212 | 0.1280 | 4.5099 | 0.4716 |
| 54d7d530808ec64ea19e9d4ab37cf579 | Infiltration | 0.1305 | 0.3270 | 0.0560 | 0.1554 | 0.1205 | 0.0601 | 4.6947 | 0.4734 |
| 68eb45dbf790f2f829d8c6a8690b0d25 | Nodule/Mass | 0.2054 | 0.6076 | 0.0871 | 0.3618 | 0.4255 | 0.2565 | 4.7839 | 0.4756 |
| 8404aad413fbd10d223b7f267ac84e00 | Cardiomegaly | 0.3687 | 0.6330 | 0.3558 | 0.4030 | 0.4665 | 0.3050 | 4.5222 | 0.4748 |
| 9255e7154b30dcddd72f1f5ae6e46470 | Nodule/Mass | 0.5631 | 0.5602 | 0.4807 | 0.3414 | 0.4094 | 0.2783 | 4.6396 | 0.4743 |
| 16287c653a2cfb8ad6f5c9e822913e11 | Infiltration | 0.3473 | 0.2906 | -0.1338 | 0.3409 | 0.0882 | 0.0676 | 4.5333 | 0.4714 |
| ac023841616ad1f665c0ce60ba5ed7b5 | Infiltration | 0.3205 | 0.3126 | 0.1757 | 0.2103 | 0.1789 | 0.1590 | 4.7463 | 0.4724 |
| d09d12dab1ee691049e51dfd69722a09 | Infiltration | 0.1911 | 0.3487 | 0.0970 | 0.1083 | 0.2175 | 0.1066 | 4.4802 | 0.4709 |
| 54e6184c63c75a9695d7effc17969ad0 | Pleural effusion | 0.3234 | 0.1433 | 0.1699 | 0.1303 | 0.1437 | 0.2134 | 4.6225 | 0.4913 |
| ea56b3455c844f324b8c9323ebf2ddb2 | Infiltration | 0.2930 | 0.4775 | 0.0610 | 0.0925 | 0.1816 | 0.0927 | 4.5978 | 0.5367 |
| b108458c4649e4bc6c85d773f45728ae | Atelectasis | 0.6615 | 0.5194 | 0.2837 | 0.4618 | 0.2550 | 0.1709 | 4.8837 | 0.5458 |
| 898fa1a6cd5528a57b55465f0389aa96 | Infiltration | 0.4197 | 0.4074 | 0.2855 | 0.2495 | 0.1284 | 0.1644 | 4.8435 | 0.5418 |
| 469bd3f41e12a8f03a8ef0ce191743ce | Infiltration | 0.4023 | 0.3133 | 0.2653 | 0.3427 | 0.1842 | 0.2155 | 4.9372 | 0.5546 |
| 683ec9af11ca7fe33686ddce989d3768 | Atelectasis | 0.4247 | 0.4784 | 0.2685 | 0.4662 | 0.2615 | 0.1971 | 4.5676 | 0.4704 |
| 5ffa2d8c4717aa06a6cdec9f74e775c9 | Pleural effusion | 0.6517 | 0.3604 | 0.1811 | 0.5060 | 0.2327 | 0.2137 | 4.5752 | 0.4724 |
| aa17d5312a0fb4a2939436abca7f9579 | Infiltration | 0.0659 | 0.3940 | -0.0166 | 0.2554 | 0.1696 | 0.1497 | 4.4448 | 0.4711 |
| c3abe21f7e07452e6760cdc2cab95296 | Nodule/Mass | 0.5349 | 0.4102 | 0.1517 | 0.7303 | 0.3072 | 0.2541 | 4.5524 | 0.4724 |
| 495fcdab0b3ae4e0856700741d4ff17b | Infiltration | 0.3988 | 0.4327 | 0.2051 | 0.3961 | 0.1905 | 0.1382 | 4.6211 | 0.4776 |
| e436d21e957755c5a52edcdbd3d700b0 | Cardiomegaly | 0.3318 | 0.6222 | 0.2654 | 0.3007 | 0.3975 | 0.2436 | 4.5637 | 0.4713 |
| 1725098bb451c350b0e24243744f699e | Infiltration | 0.2389 | 0.4413 | 0.0834 | 0.3276 | 0.1542 | 0.1869 | 4.6340 | 0.4685 |
| ddf4747474d11e725cc3f74a395595f6 | Infiltration | 0.1754 | 0.4617 | 0.1010 | 0.2580 | 0.2593 | 0.2305 | 4.4795 | 0.4721 |
| 6145c49011a33ec5d61866a3a7085f33 | Infiltration | 0.4387 | 0.4108 | 0.1977 | 0.3511 | 0.1251 | 0.0815 | 4.6197 | 0.4680 |
| 5ff1e6bd7cb14179a70db035d3aa6ba6 | Pulmonary fibrosis | 0.5196 | 0.5492 | 0.3065 | 0.2327 | 0.2381 | 0.1834 | 4.6495 | 0.4695 |
| e5d63ef8a922c6775c51ce9b511235b9 | Infiltration | -0.0953 | 0.4223 | 0.0495 | 0.0700 | 0.1629 | 0.1596 | 4.5094 | 0.4744 |
| fe712042bd989a581a931a300fee1203 | Infiltration | 0.0761 | 0.4175 | 0.0232 | 0.1816 | 0.1798 | 0.1208 | 4.5850 | 0.4738 |
| bbac60d6c7695f5eeccb56cb56336f6d | Nodule/Mass | 0.3712 | 0.5682 | 0.4285 | 0.4726 | 0.4455 | 0.4028 | 4.5063 | 0.4765 |
| ca32c24a3ad627f8e98d7791a09b4da7 | Infiltration | 0.6443 | 0.3984 | 0.2454 | 0.3595 | 0.1769 | 0.1718 | 4.6021 | 0.4765 |
| 24bf0f138643ee4141ebefba54fb6843 | Infiltration | 0.2237 | 0.3194 | -0.1865 | 0.1941 | 0.1704 | 0.0698 | 4.4579 | 0.4745 |
| 305e4add9c72c91e9984305bf4e85aee | Pleural effusion | 0.6144 | 0.5699 | 0.3414 | 0.4165 | 0.3962 | 0.3010 | 4.4437 | 0.4715 |
| dc7d6c6fa1fdde25e0aa64a1f6fd594a | Pleural thickening | 0.3284 | 0.5891 | 0.2776 | 0.3522 | 0.4065 | 0.2015 | 4.6243 | 0.4761 |
| b1c50f14b8ed2fe9d3478b115600eee3 | Infiltration | -0.1522 | 0.1067 | -0.0726 | 0.0050 | 0.1051 | 0.0912 | 4.5962 | 0.4950 |
| b81df56c7e6fe56fee56bf9468f07a95 | Infiltration | -0.1372 | 0.3844 | -0.1156 | 0.1570 | 0.1440 | 0.1535 | 4.4689 | 0.5240 |
| 7d57de3c3c7f81da4daab6094e01e9e8 | Infiltration | 0.3640 | 0.4365 | 0.2185 | 0.1978 | 0.1841 | 0.1777 | 4.7920 | 0.5431 |
| 158d958d238a3c7c70f22e27d1677ada | Infiltration | 0.4214 | 0.3900 | 0.3682 | 0.2963 | 0.1782 | 0.3900 | 4.5610 | 0.4725 |
| 0dad6433acdce99fe4c8542181dc4d03 | Infiltration | 0.3251 | 0.5014 | 0.2015 | 0.2031 | 0.1853 | 0.1353 | 4.5625 | 0.4709 |
| 6ec9f6dfb3ea8a1615fd24b3dc072b20 | Infiltration | 0.0836 | 0.4760 | -0.0180 | 0.2067 | 0.1549 | 0.1130 | 4.4927 | 0.4717 |
| d571f85ab9434bcb8bc11bd175453c96 | Infiltration | 0.0228 | 0.4424 | -0.1519 | 0.1732 | 0.1984 | 0.1035 | 4.5073 | 0.4730 |
| 614b0af08224c7163278ff78abc8bad7 | Infiltration | 0.1011 | 0.4146 | 0.0359 | 0.0468 | 0.1688 | 0.1590 | 4.5461 | 0.4741 |
| ebd5fa572171c87d828315e0aa9ceb91 | Infiltration | 0.1756 | 0.4005 | -0.0578 | 0.3033 | 0.2024 | 0.1665 | 4.7180 | 0.4758 |
| c5a2d304e873eac4bb492a767b357f40 | Infiltration | -0.0663 | 0.4926 | 0.0158 | 0.1924 | 0.1765 | 0.1669 | 4.5211 | 0.4716 |
| f7975e0d3f833ad7f395b1c895db6189 | Infiltration | 0.2216 | 0.3078 | 0.1598 | 0.1709 | 0.1161 | 0.1206 | 4.7478 | 0.4712 |
| eef3fe7c5ff44ffe54fc80c27365343e | Infiltration | 0.3988 | 0.3257 | 0.0363 | 0.3705 | 0.1971 | 0.1707 | 4.5537 | 0.4751 |
| 604340ab6423f81a91ac72182163e9a4 | Nodule/Mass | 0.3507 | 0.6724 | 0.2053 | 0.3560 | 0.4001 | 0.2836 | 4.6847 | 0.4751 |
| d29e710527ad79b62590045f7a7dbc9a | Infiltration | 0.0172 | 0.4339 | 0.1629 | 0.0711 | 0.2077 | 0.1177 | 4.5329 | 0.4712 |
| cc625b64cd45864eb85bdf4446e813a4 | Infiltration | 0.1917 | 0.4198 | 0.1311 | 0.2152 | 0.2164 | 0.2042 | 4.6570 | 0.4697 |
| 66e47c15c146fd0f6fb29adf167532ee | Atelectasis | 0.4830 | 0.4950 | 0.3680 | 0.3065 | 0.2465 | 0.2380 | 4.6496 | 0.4703 |
| e29dc4f1ecbaa67bc029b120375837ac | Infiltration | 0.0380 | 0.3808 | -0.0527 | 0.1692 | 0.1541 | 0.0791 | 4.6404 | 0.4704 |
| 60fd026332a3ca45a2c97815e242855a | Infiltration | 0.4030 | 0.3862 | 0.0369 | 0.4380 | 0.1883 | 0.1197 | 4.6672 | 0.4743 |
| 61b870f53ee51305fca5b584ffaf4a8d | Infiltration | 0.4359 | 0.3021 | 0.2215 | 0.3920 | 0.2077 | 0.1874 | 4.5280 | 0.4717 |
| e9af0316eb1e082f0b2fac36ecf9a6c6 | Pleural effusion | 0.4856 | 0.4234 | 0.2451 | 0.3361 | 0.2501 | 0.2210 | 4.4688 | 0.4728 |
| 501c79328584289b6d8f95c90398e265 | Infiltration | 0.5905 | 0.3556 | 0.1220 | 0.3958 | 0.1427 | 0.1381 | 4.5609 | 0.4843 |
| 768f286b65425e98e6d03fa3bd1c5ded | Infiltration | 0.4758 | 0.4721 | 0.1197 | 0.4634 | 0.2010 | 0.2143 | 4.4825 | 0.5248 |
| 497a208d6060186f0bf3d7ebcf57fc02 | Infiltration | 0.2249 | 0.5460 | 0.1558 | 0.2114 | 0.1988 | 0.0905 | 4.8087 | 0.5423 |
| 8c9946f1106496dc13bc64cd0532c370 | Atelectasis | 0.2573 | 0.4663 | 0.0522 | 0.1975 | 0.2870 | 0.2022 | 4.6791 | 0.4832 |
| 644ce5af82ecc76391728df8cd2bfb3d | Infiltration | 0.1181 | 0.3096 | -0.0377 | 0.2004 | 0.1749 | 0.1330 | 4.6171 | 0.4756 |
| 5045cda9aba2d22df0b9a26dfafa73ef | Infiltration | 0.3319 | 0.4764 | 0.1834 | 0.2749 | 0.1878 | 0.1994 | 4.4916 | 0.4737 |
| 7b49c7eb3eff83290826dc9b4eb8ea2f | Infiltration | 0.0358 | 0.4395 | 0.0611 | 0.3043 | 0.1731 | 0.1348 | 4.4579 | 0.4752 |
| 46f3ff375571079569284a232627d27c | Infiltration | 0.4243 | 0.4511 | 0.1359 | 0.3363 | 0.1959 | 0.1690 | 4.6058 | 0.4752 |
| 12bd4c85000b33c532fb9d57b5f2a08e | Infiltration | 0.4345 | 0.5416 | 0.2021 | 0.4359 | 0.2490 | 0.1299 | 4.5550 | 0.4733 |
| 824920c963d82a8c0a2a593177ad5b93 | Infiltration | 0.0661 | 0.3257 | -0.0264 | 0.1372 | 0.1618 | 0.1222 | 4.5657 | 0.4732 |
| 4d6640e989d988dba6e0a23a0578ea89 | Atelectasis | 0.4069 | 0.3841 | 0.1664 | 0.3705 | 0.1916 | 0.2150 | 4.6102 | 0.4747 |
| 4efd7c1cdcbb8f3fcd12cbc09e2ca847 | Infiltration | 0.4515 | 0.4094 | 0.1981 | 0.3043 | 0.1757 | 0.1425 | 4.6813 | 0.4742 |
| 0235435d2b28a3dcdfd96752a6357780 | Infiltration | 0.2436 | 0.4232 | 0.0431 | 0.1944 | 0.1422 | 0.1324 | 4.6046 | 0.4766 |
| 19d8506a09f4f2ebd9827498ee04d2cc | Infiltration | 0.0069 | 0.5770 | -0.1119 | 0.2038 | 0.2393 | 0.1035 | 4.4130 | 0.4709 |
| d8b16ea0320a52d536fef0e076eeddd6 | Infiltration | 0.3744 | 0.4129 | 0.2954 | 0.1147 | 0.1176 | 0.1989 | 4.5670 | 0.4681 |
| 9d2c6d2e55ac8c64f264087ccc48187a | Infiltration | 0.4350 | 0.4085 | 0.2312 | 0.3585 | 0.1657 | 0.1967 | 4.5424 | 0.4752 |
| 875ffffa457e0a0aeb8a76872e3fc6d6 | Infiltration | 0.4760 | 0.5061 | 0.3917 | 0.3038 | 0.2450 | 0.2000 | 4.6954 | 0.4708 |
| 1f9d093a5760dd389a6a22e41f89263e | Infiltration | 0.4322 | 0.6577 | 0.2304 | 0.2792 | 0.2688 | 0.1523 | 4.6262 | 0.4838 |
| 64f085326690cc9c79ba64fb315d2dff | Infiltration | 0.0113 | 0.1248 | -0.0678 | 0.2007 | 0.1404 | 0.0865 | 4.6885 | 0.5181 |
| 28c8730ff1714318eeabad15e3ae5c51 | Infiltration | 0.3551 | 0.3914 | -0.2216 | 0.2881 | 0.1531 | 0.0451 | 4.6834 | 0.5558 |
| 955f258cc29153f996ee6716218c1196 | Infiltration | 0.2367 | 0.4555 | 0.0971 | 0.2309 | 0.1741 | 0.1396 | 4.7922 | 0.5527 |
| 09b3f58371e614ff88790458a010bb22 | Infiltration | 0.3428 | 0.2239 | -0.0113 | 0.2290 | 0.0663 | 0.1054 | 4.9363 | 0.5551 |
| a302f45dd2d8b7b698c3ce3121cb7cfc | Cardiomegaly | 0.2771 | 0.5711 | 0.3011 | 0.5804 | 0.3350 | 0.3398 | 4.8684 | 0.5585 |
| c4a330dbf5845a6f53f102eb3cd771e0 | Atelectasis | 0.2191 | 0.5019 | 0.2073 | 0.2011 | 0.2917 | 0.2472 | 4.5620 | 0.4766 |
| 6cd5449d3147de8240098a7dd6c6dd9d | Infiltration | 0.1458 | 0.4187 | -0.0946 | 0.2061 | 0.1426 | 0.1329 | 4.6320 | 0.4910 |
| 51422a086cffde581d437b25a71f2b20 | Infiltration | 0.1467 | 0.3926 | -0.1577 | 0.2573 | 0.1801 | 0.0740 | 4.5602 | 0.4726 |
| 55e76d25542c80eb46184eb9e62a26f5 | Infiltration | 0.3704 | 0.5423 | 0.2918 | 0.2290 | 0.2792 | 0.2363 | 4.6736 | 0.4744 |
| d07557904cbe57fc1bdebac1e8aeefa1 | Infiltration | 0.3633 | 0.4179 | 0.2982 | 0.3709 | 0.2144 | 0.2238 | 4.5824 | 0.4737 |
| e6ecf584058257774d306dc9156c570e | Infiltration | 0.3402 | 0.4561 | 0.1646 | 0.3291 | 0.1826 | 0.1619 | 4.7473 | 0.4724 |
| f971080317357202f0a1cfb173cfde37 | Infiltration | 0.3632 | 0.3848 | 0.1710 | 0.1981 | 0.1890 | 0.1783 | 4.6388 | 0.4757 |
| 7d610aae49bf4f979e16c2d8859f5f87 | Pleural effusion | 0.5433 | 0.4690 | 0.4045 | 0.2817 | 0.3301 | 0.3121 | 4.5769 | 0.4757 |
| e0821fd23cebcb9caa45b2038cfe33c3 | Infiltration | 0.3203 | 0.4146 | 0.1205 | 0.2325 | 0.1773 | 0.1715 | 4.5255 | 0.4811 |
| 40b9a833fd7bc494e9803286d9349ca6 | Infiltration | 0.3939 | 0.4333 | 0.2297 | 0.2373 | 0.2106 | 0.2193 | 4.5534 | 0.4812 |
| 9c17e04426811c66677c1a9b480d1a51 | Infiltration | 0.3200 | 0.3899 | -0.0011 | 0.1074 | 0.1547 | 0.1189 | 4.5309 | 0.4802 |
| b28fd25f7568686dcc5efc3c34fded3f | Infiltration | 0.5075 | 0.3167 | 0.0582 | 0.3144 | 0.1609 | 0.1306 | 4.5611 | 0.4812 |
| a76703a9a5a6459ca0c4ba8407403bc0 | Infiltration | 0.5084 | 0.3344 | 0.2646 | 0.1893 | 0.1413 | 0.1244 | 4.6615 | 0.4782 |
| d552f9d13cfb671793ac74e81b7cb20d | Infiltration | 0.3155 | 0.4032 | 0.1812 | 0.2117 | 0.1630 | 0.0746 | 4.7067 | 0.4869 |
| 256506ed7f2d47b1fca0d52a863e7b2b | Infiltration | 0.4248 | 0.3680 | 0.0468 | 0.3422 | 0.1008 | 0.1027 | 4.7507 | 0.4862 |
| 6f322939176779d7af4f7c76701fa91d | Cardiomegaly | 0.2990 | 0.6115 | 0.3158 | 0.4152 | 0.4348 | 0.2920 | 4.6153 | 0.5308 |
| 10fa1e4bf25d6d057c88210c3a1fc645 | Infiltration | 0.4246 | 0.3983 | 0.0674 | 0.3372 | 0.1971 | 0.1833 | 4.8272 | 0.5695 |
| a8ca5feabfe90a8e8e0362edce19cab6 | Infiltration | 0.1229 | 0.4711 | 0.1347 | 0.1727 | 0.2497 | 0.1862 | 4.8595 | 0.5548 |
| 942df4c44fdc6ffe0111740028a25581 | Pleural effusion | 0.3925 | 0.5234 | 0.2440 | 0.4003 | 0.3416 | 0.2703 | 4.7685 | 0.5614 |
| 1118706aafb9e28236dda9943e3bb924 | Infiltration | 0.0413 | 0.4601 | -0.0028 | 0.2828 | 0.2087 | 0.1313 | 4.8290 | 0.5515 |
| a070224b023a32b21d85b0b101dca7fd | Infiltration | 0.5182 | 0.5380 | 0.2722 | 0.3078 | 0.2624 | 0.1711 | 4.6627 | 0.4742 |
| 90014bdac9592e29646c4c358275fdfc | Infiltration | -0.1008 | 0.3200 | -0.1739 | 0.0982 | 0.1489 | 0.0686 | 4.5154 | 0.4804 |
| 6c76007d5cbd818dbc179bedde11d593 | Infiltration | 0.1811 | 0.1527 | 0.0096 | 0.1821 | 0.1351 | 0.1517 | 4.5836 | 0.4710 |
| cf08d47db64605ede9e0946893ab1f09 | Infiltration | 0.2255 | 0.4390 | 0.1154 | 0.1486 | 0.2204 | 0.1560 | 4.5523 | 0.4760 |
| 13df80547c48fd7d14d22e9322f4a17d | Infiltration | 0.3789 | 0.2994 | 0.0638 | 0.1934 | 0.0975 | 0.1287 | 4.5435 | 0.4727 |
| dad083d8150288db33157fde49ab35f9 | Infiltration | 0.3573 | 0.4629 | 0.1717 | 0.2635 | 0.1642 | 0.1731 | 4.7143 | 0.4724 |
| c2ad72ed71e63a3b7441cc58fe9bfb0e | Infiltration | 0.1329 | 0.5314 | -0.0499 | 0.3214 | 0.1583 | 0.1037 | 4.6401 | 0.4751 |
| bb39350ab564d44de74b77ad863a8ae6 | Infiltration | 0.1553 | 0.3711 | 0.1812 | 0.2123 | 0.1447 | 0.1923 | 4.6334 | 0.4768 |
| 13ceff5f3d113919c224c8b42d3c2411 | Pleural effusion | 0.6188 | 0.3038 | 0.3597 | 0.5547 | 0.2204 | 0.2896 | 4.4465 | 0.4730 |
| 6fcc5e62569530a999718c9a47bbfcdc | Nodule/Mass | 0.4958 | 0.5799 | 0.3584 | 0.4941 | 0.3238 | 0.3192 | 4.7108 | 0.4760 |
| 042319fe9b28cf4dd1598a1881362d34 | Infiltration | 0.4601 | 0.4696 | 0.2793 | 0.2634 | 0.2098 | 0.2786 | 4.6109 | 0.4697 |
| 931998523559e8e97d548cfff09454a6 | Infiltration | 0.3037 | 0.4842 | 0.1626 | 0.2125 | 0.2275 | 0.1649 | 4.8325 | 0.4759 |
| d10e71da7a99bfb313c8c2826eb90b9d | Infiltration | 0.2777 | 0.4031 | 0.1123 | 0.3019 | 0.1734 | 0.1441 | 4.7910 | 0.4801 |
| 50fa8bc151bba3639fe91add42b8a106 | Infiltration | 0.4750 | 0.3933 | 0.2709 | 0.2715 | 0.1848 | 0.1386 | 4.6644 | 0.4812 |
| c68fcaf24e125985f44e60be858f5654 | Infiltration | 0.2211 | 0.2910 | -0.0419 | 0.3016 | 0.0764 | 0.0448 | 4.7631 | 0.4905 |
| b06682799382cfff3e10529b11f93490 | Infiltration | 0.6296 | 0.2696 | 0.1646 | 0.4228 | 0.1088 | 0.1055 | 4.5644 | 0.5290 |
| 0d420cb872c8f385c119071c1302264d | Infiltration | 0.2224 | 0.2528 | -0.0222 | 0.2932 | 0.1395 | 0.1304 | 4.8552 | 0.5609 |
| 64ac407fc8af08298942eeaa1d8ff28c | Infiltration | -0.2949 | 0.4354 | -0.1639 | 0.1638 | 0.2158 | 0.1053 | 4.6474 | 0.5555 |
| f62614f577dbbb24a07af49df9bb3173 | Infiltration | 0.1170 | 0.4046 | -0.0904 | 0.1106 | 0.1896 | 0.0812 | 4.6373 | 0.5564 |
| 7bc0249e227b1e988e72ef79018dfd68 | Infiltration | 0.4898 | 0.3740 | 0.0872 | 0.3072 | 0.1377 | 0.1127 | 4.8300 | 0.5663 |

### Code Used (`lime and shap/project60-xai-cxr/src/xai/`)

#### `src/xai/lime_shap.py`
```python
"""LIME, SHAP (GradientExplainer), and map-comparison metrics for Project 60.

Computes for a target class index on DenseNet-121:
- LIME map (``lime.lime_image.LimeImageExplainer``, ``num_samples=1000``,
  default quickshift segmentation, batched GPU inference ``batch_size=100``,
  positive weights only, min-max scaled to [0, 1]).
- SHAP map (``shap.GradientExplainer`` with 20-image background and
  ``nsamples=50``, absolute SHAP values summed across color channels,
  min-max scaled to [0, 1]).
- Pairwise Spearman correlations and top-20% pixel IoU between LIME, SHAP,
  and Grad-CAM++.

How to run:
    python -m src.xai.lime_shap --num-samples 50 --nsamples 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

from lime.lime_image import LimeImageExplainer
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import NIH_LABELS  # noqa: E402
from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.signals.signals import normalize_uint8_batch, spearman_torch  # noqa: E402
from src.train.trainer import _autocast_ctx  # noqa: E402
from src.xai.cam import CamExplainer  # noqa: E402

LIME_SHAP_COLUMNS: tuple[str, ...] = (
    "image_id",
    "target",
    "spearman_lime_gc",
    "spearman_shap_gc",
    "spearman_lime_shap",
    "iou_lime_gc",
    "iou_shap_gc",
    "iou_lime_shap",
    "seconds_lime",
    "seconds_shap",
)


def minmax_scale_2d(heat_map: np.ndarray) -> np.ndarray:
    """Min-max scale a 2D map to [0, 1] float32 (all zeros if constant)."""
    m = np.asarray(heat_map, dtype=np.float32)
    m_min = float(np.min(m))
    m_max = float(np.max(m))
    denom = m_max - m_min
    if denom <= 1e-12:
        return np.zeros_like(m, dtype=np.float32)
    return ((m - m_min) / denom).astype(np.float32, copy=False)


def top_fraction_mask(heat_map: np.ndarray, top_fraction: float = 0.20) -> np.ndarray:
    """Return boolean mask selecting up to the top ``top_fraction`` pixels.

    Pixels at the map's minimum value are excluded when the map is sparse so
    that zero-weight background regions (e.g. from positive-only LIME maps) do
    not get arbitrarily selected up to 20%. Constant maps return an all-False mask.
    """
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}.")
    m = np.asarray(heat_map, dtype=np.float32)
    flat = m.reshape(-1)
    m_min = float(np.min(flat))
    m_max = float(np.max(flat))
    if m_max - m_min <= 1e-12:
        return np.zeros(m.shape, dtype=bool)

    n_pixels = flat.size
    k = max(1, int(round(top_fraction * n_pixels)))
    k = min(k, n_pixels)

    active = flat > (m_min + 1e-12)
    n_active = int(np.count_nonzero(active))
    mask_flat = np.zeros(n_pixels, dtype=bool)
    if n_active <= k:
        mask_flat[active] = True
    else:
        # Argsort descending with stable tie-breaking, restricted to > min pixels.
        order = np.argsort(-flat, kind="stable")[:k]
        mask_flat[order] = True
    return mask_flat.reshape(m.shape)


def top_fraction_iou(
    map_a: np.ndarray,
    map_b: np.ndarray,
    top_fraction: float = 0.20,
) -> float:
    """Compute IoU between the top-k pixel sets of two 2D attribution maps."""
    mask_a = top_fraction_mask(map_a, top_fraction=top_fraction)
    mask_b = top_fraction_mask(map_b, top_fraction=top_fraction)
    union = int(np.count_nonzero(np.logical_or(mask_a, mask_b)))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(np.logical_and(mask_a, mask_b)))
    return float(inter / union)


def spearman_map_pair(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 2D maps via ``spearman_torch``."""
    a = torch.as_tensor(np.asarray(map_a, dtype=np.float32).reshape(1, -1))
    b = torch.as_tensor(np.asarray(map_b, dtype=np.float32).reshape(1, -1))
    return float(spearman_torch(a, b)[0].item())


def lime_explanation_to_map(explanation: Any, class_idx: int) -> np.ndarray:
    """Convert a LIME ImageExplanation for ``class_idx`` into a positive-only [0, 1] map."""
    segments = np.asarray(explanation.segments)
    raw = np.zeros(segments.shape, dtype=np.float32)
    weights = explanation.local_exp.get(int(class_idx), [])
    for seg_id, weight in weights:
        if float(weight) > 0.0:
            raw[segments == int(seg_id)] = float(weight)
    return minmax_scale_2d(raw)


@torch.no_grad()
def predict_densenet_probs_from_rgb(
    images_rgb: np.ndarray,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 100,
) -> np.ndarray:
    """Run ImageNet-normalised DenseNet sigmoid inference on RGB batches from LIME."""
    arr = np.asarray(images_rgb, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB batch shape (N, H, W, 3), got {arr.shape}.")
    if arr.max() > 1.5:
        arr = arr / 255.0

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    amp_enabled = device.type == "cuda"

    probs_chunks: list[np.ndarray] = []
    for start in range(0, len(arr), batch_size):
        chunk = torch.from_numpy(arr[start : start + batch_size]).permute(0, 3, 1, 2).to(device)
        chunk = (chunk - mean) / std
        with _autocast_ctx(amp_enabled):
            logits = model(chunk)
        probs_chunks.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs_chunks, axis=0)


def explain_lime_image(
    explainer: LimeImageExplainer,
    img_u8: np.ndarray,
    model: nn.Module,
    class_idx: int,
    device: torch.device,
    num_samples: int = 1000,
    batch_size: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Generate a positive-only [0, 1] LIME attribution map and elapsed seconds."""
    if img_u8.ndim == 2:
        img_rgb = np.repeat(img_u8[:, :, None], 3, axis=2)
    elif img_u8.ndim == 3 and img_u8.shape[-1] == 3:
        img_rgb = img_u8
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3) image, got {img_u8.shape}.")

    def _classifier_fn(batch_rgb: np.ndarray) -> np.ndarray:
        return predict_densenet_probs_from_rgb(
            batch_rgb, model=model, device=device, batch_size=batch_size
        )

    t0 = time.perf_counter()
    explanation = explainer.explain_instance(
        img_rgb,
        classifier_fn=_classifier_fn,
        labels=(int(class_idx),),
        top_labels=None,
        num_samples=int(num_samples),
        batch_size=int(batch_size),
        segmentation_fn=None,
        random_seed=int(seed),
    )
    heat_map = lime_explanation_to_map(explanation, class_idx=int(class_idx))
    elapsed = time.perf_counter() - t0
    return heat_map, float(elapsed)


class _TargetLogitWrapper(nn.Module):
    """Wrap a multi-label classifier to expose a single selected logit index for SHAP."""

    def __init__(self, base_model: nn.Module, target_idx: int) -> None:
        super().__init__()
        self.base_model = base_model
        self.target_idx = int(target_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base_model(x)
        return logits[:, self.target_idx : self.target_idx + 1]


def build_shap_background_from_nih(
    nih_npy_path: str | Path,
    nih_index_csv: str | Path,
    n_bg: int = 20,
    seed: int = 42,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample ``n_bg`` random NIH training images and normalise them for GradientExplainer."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nih_df = pd.read_csv(nih_index_csv)
    train_df = nih_df[nih_df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError(f"No rows with split='train' found in {nih_index_csv}.")

    n_pick = min(int(n_bg), len(train_df))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(train_df), size=n_pick, replace=False))
    rows = train_df.iloc[chosen]["npy_row"].astype(int).to_numpy()

    nih_arr = np.load(nih_npy_path, mmap_mode="r")
    bg_u8 = np.array(nih_arr[rows], copy=True)
    return normalize_uint8_batch(bg_u8, device=device)


def explain_shap_image(
    model: nn.Module,
    img_u8: np.ndarray,
    background_norm: torch.Tensor,
    class_idx: int,
    nsamples: int = 50,
    seed: int = 42,
    explainer_cache: dict[int, shap.GradientExplainer] | None = None,
) -> tuple[np.ndarray, float]:
    """Compute a [0, 1] GradientExplainer map (abs SHAP summed over channels) and seconds."""
    device = background_norm.device
    cls_key = int(class_idx)

    if explainer_cache is not None and cls_key in explainer_cache:
        ge = explainer_cache[cls_key]
    else:
        wrapped = _TargetLogitWrapper(model, target_idx=cls_key).to(device)
        wrapped.eval()
        ge = shap.GradientExplainer(wrapped, background_norm)
        if explainer_cache is not None:
            explainer_cache[cls_key] = ge

    x_one = normalize_uint8_batch(img_u8[None, :, :], device=device)
    t0 = time.perf_counter()
    sv = ge.shap_values(x_one, nsamples=int(nsamples), rseed=int(seed))
    elapsed = time.perf_counter() - t0

    if isinstance(sv, tuple):
        sv = sv[0]
    if isinstance(sv, list):
        sv = sv[0]
    sv_np = np.asarray(sv, dtype=np.float32)

    # Expected shapes: (1, C, H, W, 1) or (1, C, H, W).
    if sv_np.ndim == 5:
        sv_np = sv_np[0, :, :, :, 0]
    elif sv_np.ndim == 4:
        sv_np = sv_np[0]
    else:
        raise ValueError(f"Unexpected SHAP output shape {sv_np.shape}.")

    abs_sum = np.abs(sv_np).sum(axis=0)
    heat_map = minmax_scale_2d(abs_sum)
    return heat_map, float(elapsed)


def compute_lime_shap_for_batch(
    model: nn.Module,
    images_uint8: np.ndarray,
    image_ids: list[str],
    npy_rows: list[int],
    primary_targets: list[str],
    class_indices: list[int],
    background_norm: torch.Tensor,
    num_samples: int = 1000,
    lime_batch_size: int = 100,
    shap_nsamples: int = 50,
    seed: int = 42,
    explainer_cache: dict[int, shap.GradientExplainer] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute LIME, SHAP, Grad-CAM++, Spearman, and top-20% IoU for a batch."""
    device = next(model.parameters()).device
    model.eval()
    n_imgs = len(images_uint8)
    if not (
        len(image_ids) == len(npy_rows) == len(primary_targets) == len(class_indices) == n_imgs
    ):
        raise ValueError("All batch sequences must match images_uint8 length.")

    x_norm = normalize_uint8_batch(images_uint8, device=device)
    cam_explainer = CamExplainer(model, method="gradcampp")
    gc_maps = cam_explainer(x_norm, class_indices)

    lime_explainer = LimeImageExplainer(random_state=seed)
    cache = explainer_cache if explainer_cache is not None else {}

    h, w = images_uint8.shape[1], images_uint8.shape[2]
    lime_maps = np.zeros((n_imgs, h, w), dtype=np.float32)
    shap_maps = np.zeros((n_imgs, h, w), dtype=np.float32)
    rows: list[dict[str, Any]] = []

    for i in range(n_imgs):
        cls_idx = int(class_indices[i])
        img_seed = int(seed) + int(npy_rows[i])
        gc_map = gc_maps[i]

        lime_map, sec_lime = explain_lime_image(
            explainer=lime_explainer,
            img_u8=images_uint8[i],
            model=model,
            class_idx=cls_idx,
            device=device,
            num_samples=num_samples,
            batch_size=lime_batch_size,
            seed=img_seed,
        )
        shap_map, sec_shap = explain_shap_image(
            model=model,
            img_u8=images_uint8[i],
            background_norm=background_norm,
            class_idx=cls_idx,
            nsamples=shap_nsamples,
            seed=img_seed,
            explainer_cache=cache,
        )

        lime_maps[i] = lime_map
        shap_maps[i] = shap_map

        rows.append(
            {
                "image_id": str(image_ids[i]),
                "target": str(primary_targets[i]),
                "spearman_lime_gc": spearman_map_pair(lime_map, gc_map),
                "spearman_shap_gc": spearman_map_pair(shap_map, gc_map),
                "spearman_lime_shap": spearman_map_pair(lime_map, shap_map),
                "iou_lime_gc": top_fraction_iou(lime_map, gc_map, top_fraction=0.20),
                "iou_shap_gc": top_fraction_iou(shap_map, gc_map, top_fraction=0.20),
                "iou_lime_shap": top_fraction_iou(lime_map, shap_map, top_fraction=0.20),
                "seconds_lime": sec_lime,
                "seconds_shap": sec_shap,
            }
        )

    df = pd.DataFrame(rows, columns=list(LIME_SHAP_COLUMNS))
    maps = {
        "gradcampp": gc_maps.astype(np.float32, copy=False),
        "lime": lime_maps,
        "shap": shap_maps,
    }
    return df, maps


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a quick CPU/GPU smoke test of LIME and SHAP explanations."
    )
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--lime-batch-size", type=int, default=20)
    parser.add_argument("--nsamples", type=int, default=5)
    args = parser.parse_args()

    from src.models.factory import create_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model("densenet121", num_classes=len(NIH_LABELS), pretrained=False).to(device)
    model.eval()

    rng = np.random.default_rng(42)
    imgs_u8 = rng.integers(0, 256, size=(1, 224, 224), dtype=np.uint8)
    bg_u8 = rng.integers(0, 256, size=(4, 224, 224), dtype=np.uint8)
    bg_norm = normalize_uint8_batch(bg_u8, device=device)

    df, maps = compute_lime_shap_for_batch(
        model=model,
        images_uint8=imgs_u8,
        image_ids=["smoke_0"],
        npy_rows=[0],
        primary_targets=["Cardiomegaly"],
        class_indices=[NIH_LABELS.index("Cardiomegaly")],
        background_norm=bg_norm,
        num_samples=args.num_samples,
        lime_batch_size=args.lime_batch_size,
        shap_nsamples=args.nsamples,
    )
    print(df.to_string(index=False))
    print({k: v.shape for k, v in maps.items()})


if __name__ == "__main__":
    main()
```

#### `src/xai/run_lime_shap.py`
```python
"""CLI to compute LIME and SHAP maps and Grad-CAM++ comparisons on subset B.

For each image in ``results/subsets/B.csv`` and only its PRIMARY target (the
SHARED_TARGET with highest ensemble probability), computes DenseNet-121 LIME
(``num_samples=1000``, quickshift, GPU batch inference size 100) and SHAP
(``GradientExplainer``, 20 random NIH training background images,
``nsamples=50``), compares both against Grad-CAM++ (Spearman correlation and
top-20% pixel IoU), saves results in resumable chunks to
``results/signals/lime_shap_B.csv.gz``, and saves maps for the first 20 images
to ``results/signals/lime_shap_B_maps20.npz``.

How to run:
    python -m src.xai.run_lime_shap
    python -m src.xai.run_lime_shap --limit 20
    P60_PROFILE=kaggle python -m src.xai.run_lime_shap
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.data.dataset import resolve_nih_data_paths  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, resolve_vin_data_paths  # noqa: E402
from src.signals.signals import normalize_uint8_batch, resolve_shared_target_cam_indices  # noqa: E402
from src.xai.lime_shap import (  # noqa: E402
    LIME_SHAP_COLUMNS,
    build_shap_background_from_nih,
    compute_lime_shap_for_batch,
)


def resolve_primary_targets_from_preds(
    image_ids: list[str],
    results_dir: Path,
) -> dict[str, str]:
    """Read PRIMARY target (highest ``ens_prob``) per image from external_predictions.csv.gz."""
    ext_preds_path = results_dir / "preds" / "external_predictions.csv.gz"
    if not ext_preds_path.is_file():
        raise FileNotFoundError(
            f"Missing {ext_preds_path}. Run `python -m src.eval.evaluate_all` first "
            "to compute ensemble probabilities."
        )
    preds_df = pd.read_csv(ext_preds_path, usecols=["image_id", "target", "ens_prob"])
    preds_df["image_id"] = preds_df["image_id"].astype(str)
    sub = preds_df[preds_df["image_id"].isin(set(image_ids))]
    if sub.empty:
        raise ValueError(f"None of the {len(image_ids)} subset B image_ids exist in {ext_preds_path}.")

    idx_max = sub.groupby("image_id", sort=False)["ens_prob"].idxmax()
    top_df = sub.loc[idx_max]
    mapping = {str(r.image_id): str(r.target) for r in top_df.itertuples(index=False)}
    missing = [img_id for img_id in image_ids if img_id not in mapping]
    if missing:
        raise ValueError(f"Subset B image_ids missing from {ext_preds_path}: {missing[:5]}")
    return mapping


def _valid_saved_maps_npz(npz_path: Path, expected_ids: list[str]) -> bool:
    """Return True if ``npz_path`` exists and contains matching first-N image_ids."""
    if not npz_path.is_file():
        return False
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "image_ids" not in data or "lime" not in data or "shap" not in data or "gradcampp" not in data:
                return False
            saved_ids = [str(x) for x in data["image_ids"].tolist()]
            return saved_ids == expected_ids
    except Exception:
        return False


def _save_npz_atomic(npz_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = npz_path.with_name(f"{npz_path.stem}.tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(npz_path)


def run_lime_shap_pipeline(
    limit: int | None = None,
    chunk_size: int = 20,
    batch_size: int = 32,
    num_samples: int = 1000,
    lime_batch_size: int = 100,
    shap_nsamples: int = 50,
    n_bg: int = 20,
    n_save_maps: int = 20,
    seed: int = 42,
    profile: str | None = None,
) -> Path:
    """Execute LIME + SHAP computation on subset B with chunked resume support."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    subset_b_path = results_dir / "subsets" / "B.csv"
    if not subset_b_path.is_file():
        raise FileNotFoundError(
            f"Missing {subset_b_path}. Run `python -m src.analysis.make_subsets` first."
        )

    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    nih_npy_path, nih_idx_path = resolve_nih_data_paths(paths)

    sub_b_df = pd.read_csv(subset_b_path)
    vin_df = pd.read_csv(vin_idx_path)
    merged = sub_b_df[["image_id"]].merge(
        vin_df[["image_id", "npy_row"]], on="image_id", how="left", validate="one_to_one"
    )
    if merged["npy_row"].isna().any():
        missing = merged.loc[merged["npy_row"].isna(), "image_id"].head(5).tolist()
        raise ValueError(f"Subset B image_ids missing from {vin_idx_path}: {missing}")

    if limit is not None and limit < len(merged):
        merged = merged.iloc[:limit].reset_index(drop=True)

    image_ids_all = merged["image_id"].astype(str).tolist()
    primary_map = resolve_primary_targets_from_preds(image_ids_all, results_dir=results_dir)
    merged["primary_target"] = [primary_map[img_id] for img_id in image_ids_all]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint("densenet121", results_dir=results_dir, device=device)

    vin_arr = np.load(vin_npy_path, mmap_mode="r")
    background_norm = build_shap_background_from_nih(
        nih_npy_path=nih_npy_path,
        nih_index_csv=nih_idx_path,
        n_bg=n_bg,
        seed=seed,
        device=device,
    )

    signals_dir = results_dir / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    maps_npz_path = signals_dir / "lime_shap_B_maps20.npz"

    n_total = len(merged)
    n_maps_target = min(int(n_save_maps), n_total)
    first_n_ids = image_ids_all[:n_maps_target]
    maps_already_saved = n_maps_target == 0 or _valid_saved_maps_npz(maps_npz_path, first_n_ids)

    saved_maps_buffers: dict[str, list[np.ndarray]] = {
        "images_u8": [],
        "gradcampp": [],
        "lime": [],
        "shap": [],
    }
    saved_meta_ids: list[str] = []
    saved_meta_targets: list[str] = []
    saved_meta_classes: list[int] = []

    explainer_cache: dict[int, shap.GradientExplainer] = {}
    chunk_paths: list[Path] = []

    for chunk_idx, start in enumerate(range(0, n_total, chunk_size)):
        sub = merged.iloc[start : start + chunk_size].reset_index(drop=True)
        end = start + len(sub)
        chunk_file = signals_dir / f"chunk_lime_shap_{chunk_idx:03d}.csv.gz"
        chunk_ids = sub["image_id"].astype(str).tolist()
        needs_maps_from_chunk = (not maps_already_saved) and (start < n_maps_target)

        if chunk_file.is_file() and not needs_maps_from_chunk:
            existing = pd.read_csv(chunk_file)
            if (
                list(existing.columns) == list(LIME_SHAP_COLUMNS)
                and len(existing) == len(sub)
                and existing["image_id"].astype(str).tolist() == chunk_ids
            ):
                print(f"Skipping existing complete chunk {chunk_file.name} ({len(sub)} images)")
                chunk_paths.append(chunk_file)
                continue

        rows_np = sub["npy_row"].astype(int).to_numpy()
        imgs_u8 = np.array(vin_arr[rows_np], copy=True)

        # Resolve DenseNet NIH logit index per image (handles Nodule vs Mass tie-break).
        probs_chunks: list[np.ndarray] = []
        x_norm = normalize_uint8_batch(imgs_u8, device=device)
        with torch.no_grad():
            for s in range(0, len(imgs_u8), batch_size):
                probs_chunks.append(torch.sigmoid(model(x_norm[s : s + batch_size])).cpu().numpy())
        probs_14 = np.concatenate(probs_chunks, axis=0)
        cam_idx_map = resolve_shared_target_cam_indices(probs_14)

        chunk_targets = sub["primary_target"].astype(str).tolist()
        for t in chunk_targets:
            if t not in SHARED_TARGETS:
                raise ValueError(f"Unknown primary target '{t}' (expected one of {list(SHARED_TARGETS)}).")
        chunk_cls = [cam_idx_map[t][i] for i, t in enumerate(chunk_targets)]

        chunk_df, chunk_maps = compute_lime_shap_for_batch(
            model=model,
            images_uint8=imgs_u8,
            image_ids=chunk_ids,
            npy_rows=rows_np.tolist(),
            primary_targets=chunk_targets,
            class_indices=chunk_cls,
            background_norm=background_norm,
            num_samples=num_samples,
            lime_batch_size=lime_batch_size,
            shap_nsamples=shap_nsamples,
            seed=seed,
            explainer_cache=explainer_cache,
        )

        tmp_csv = chunk_file.with_suffix(".csv.gz.tmp")
        chunk_df.to_csv(tmp_csv, index=False, compression="gzip")
        tmp_csv.replace(chunk_file)
        chunk_paths.append(chunk_file)
        print(f"Saved {chunk_file.name} ({len(chunk_df)} rows)")

        if needs_maps_from_chunk:
            keep = min(len(sub), n_maps_target - len(saved_meta_ids))
            if keep > 0:
                saved_meta_ids.extend(chunk_ids[:keep])
                saved_meta_targets.extend(chunk_targets[:keep])
                saved_meta_classes.extend(chunk_cls[:keep])
                saved_maps_buffers["images_u8"].append(imgs_u8[:keep])
                saved_maps_buffers["gradcampp"].append(chunk_maps["gradcampp"][:keep])
                saved_maps_buffers["lime"].append(chunk_maps["lime"][:keep])
                saved_maps_buffers["shap"].append(chunk_maps["shap"][:keep])
            if len(saved_meta_ids) == n_maps_target and end >= n_maps_target:
                _save_npz_atomic(
                    maps_npz_path,
                    {
                        "image_ids": np.asarray(saved_meta_ids),
                        "targets": np.asarray(saved_meta_targets),
                        "class_indices": np.asarray(saved_meta_classes, dtype=np.int64),
                        "images_u8": np.concatenate(saved_maps_buffers["images_u8"], axis=0),
                        "gradcampp": np.concatenate(saved_maps_buffers["gradcampp"], axis=0),
                        "lime": np.concatenate(saved_maps_buffers["lime"], axis=0),
                        "shap": np.concatenate(saved_maps_buffers["shap"], axis=0),
                    },
                )
                maps_already_saved = True
                print(f"Saved first {n_maps_target} explanation maps to {maps_npz_path}")

    merged_df = pd.concat([pd.read_csv(p) for p in chunk_paths], ignore_index=True)
    out_path = signals_dir / "lime_shap_B.csv.gz"
    tmp_out = out_path.with_suffix(".csv.gz.tmp")
    merged_df.to_csv(tmp_out, index=False, compression="gzip")
    tmp_out.replace(out_path)
    print(f"Merged {len(merged_df)} rows into {out_path}")

    for col in (
        "spearman_lime_gc",
        "spearman_shap_gc",
        "spearman_lime_shap",
        "iou_lime_gc",
        "iou_shap_gc",
        "iou_lime_shap",
        "seconds_lime",
        "seconds_shap",
    ):
        print(f"  {col}: mean={merged_df[col].mean():.4f}, median={merged_df[col].median():.4f}")

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute LIME and SHAP maps for DenseNet-121 on subset B."
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only first N images of subset B.")
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=1000, help="LIME num_samples per image.")
    parser.add_argument("--lime-batch-size", type=int, default=100, help="LIME inference batch size.")
    parser.add_argument("--nsamples", type=int, default=50, help="SHAP GradientExplainer nsamples.")
    parser.add_argument("--n-bg", type=int, default=20, help="Number of NIH training background images.")
    parser.add_argument("--n-save-maps", type=int, default=20, help="Save .npz maps for first N images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_lime_shap_pipeline(
        limit=args.limit,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        lime_batch_size=args.lime_batch_size,
        shap_nsamples=args.nsamples,
        n_bg=args.n_bg,
        n_save_maps=args.n_save_maps,
        seed=args.seed,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
```

---

## 4. SWIN (`Swin/results/`)

- **Log text (`*.log` / training epoch metrics `metrics.csv`):** `MISSING FILE: no .log, .txt, or metrics.csv file exists inside Swin/`.
- **Output files present under `Swin/results/`:**
  - `Swin/results/signals/signals_A_swin.csv.gz` (`9,000` rows = `1,000` images x `9` targets)
  - `Swin/results/signals/chunk_swin_000.csv.gz` .. `chunk_swin_003.csv.gz` (`4` chunks of `250` images)
  - `Swin/results/calibration.json`
  - `Swin/results/checkpoints/densenet121/best.pt`, `checkpoints/swin_tiny/best.pt`
  - `Swin/results/preds/external_predictions.csv.gz`, `subsets/A.csv`, `subsets/B.csv`

### Swin-T Signal Diagnostics (`Swin/results/signals/signals_A_swin.csv.gz`, Post-Fix `layers.3.blocks.1.norm1`)

- **Rows:** `9000` (`1000` unique images x `9` targets)
- **`localisation == 0` count:** `284` / `9000` (`3.16%`)

| column | nan_count | nan_pct | zero_count |
| --- | --- | --- | --- |
| image_id | 0 | 0.00% | 0 |
| target | 0 | 0.00% | 0 |
| stability | 183 | 2.03% | 0 |
| agreement | 0 | 0.00% | 0 |
| localisation | 0 | 0.00% | 284 |
| discriminativeness | 180 | 2.00% | 31 |

### Swin-T Signal Summary Table (Per-Target & `All`, NaN-aware `mean +/- SD`)

| target | n_rows | stability | stability_min..max | agreement | agreement_min..max | localisation | localisation_min..max | discriminativeness | discriminativeness_min..max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | 1000 | 0.857 +/- 0.216 | [-0.457, 1.000] | 0.570 +/- 0.176 | [-0.060, 0.939] | 0.712 +/- 0.208 | [0.000, 1.000] | 0.204 +/- 0.210 | [0.000, 1.374] |
| Cardiomegaly | 1000 | 0.837 +/- 0.232 | [-0.421, 1.000] | 0.544 +/- 0.195 | [-0.058, 0.953] | 0.732 +/- 0.246 | [0.000, 0.999] | 0.276 +/- 0.255 | [0.000, 1.317] |
| Consolidation | 1000 | 0.862 +/- 0.206 | [-0.447, 1.000] | 0.606 +/- 0.183 | [-0.036, 0.960] | 0.715 +/- 0.207 | [0.000, 0.998] | 0.174 +/- 0.159 | [0.000, 1.384] |
| Infiltration | 1000 | 0.871 +/- 0.151 | [-0.379, 1.000] | 0.453 +/- 0.172 | [-0.102, 0.953] | 0.669 +/- 0.236 | [0.000, 1.000] | 0.259 +/- 0.193 | [0.000, 1.278] |
| Nodule/Mass | 1000 | 0.849 +/- 0.215 | [-0.541, 1.000] | 0.490 +/- 0.183 | [-0.078, 0.946] | 0.736 +/- 0.223 | [0.000, 0.998] | 0.208 +/- 0.227 | [0.000, 1.430] |
| Pleural effusion | 1000 | 0.852 +/- 0.198 | [-0.445, 1.000] | 0.512 +/- 0.184 | [-0.018, 0.968] | 0.658 +/- 0.239 | [0.000, 0.996] | 0.235 +/- 0.181 | [0.000, 1.425] |
| Pleural thickening | 1000 | 0.859 +/- 0.176 | [-0.296, 1.000] | 0.563 +/- 0.177 | [-0.039, 0.945] | 0.723 +/- 0.195 | [0.000, 0.997] | 0.177 +/- 0.149 | [0.000, 1.168] |
| Pneumothorax | 1000 | 0.846 +/- 0.217 | [-0.555, 1.000] | 0.576 +/- 0.182 | [-0.084, 0.931] | 0.728 +/- 0.205 | [0.000, 0.999] | 0.196 +/- 0.181 | [0.000, 1.355] |
| Pulmonary fibrosis | 1000 | 0.840 +/- 0.211 | [-0.364, 1.000] | 0.565 +/- 0.181 | [-0.037, 0.978] | 0.756 +/- 0.247 | [0.000, 0.998] | 0.188 +/- 0.168 | [0.000, 1.282] |
| All | 9000 | 0.853 +/- 0.204 | [-0.555, 1.000] | 0.542 +/- 0.187 | [-0.102, 0.978] | 0.714 +/- 0.225 | [0.000, 1.000] | 0.213 +/- 0.197 | [0.000, 1.430] |

### Architecture Comparison on Shared 1,000 Images (DenseNet-121 vs. Swin-T)

| model | n_images | n_rows | stability_mean | agreement_mean | localisation_mean | discriminativeness_mean |
| --- | --- | --- | --- | --- | --- | --- |
| DenseNet-121 (shared 1000) | 1000 | 9000 | 0.9907 | 0.2663 | 0.5283 | 0.0446 |
| Swin-T (shared 1000) | 1000 | 9000 | 0.8525 | 0.5422 | 0.7143 | 0.2129 |

### Swin-T Test/Validation AUROC & Calibration ECE (from `evalution/results/`)

- **Temperature `T`:** `0.7937` | **Val ECE before -> after:** `0.02400 -> 0.00927`
- **Swin-T Mean NIH Test 14-label AUROC:** `0.7968`

| target | model | dataset | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | swin_tiny | nih_test | 0.7734 | 0.7651 | 0.7808 | 0.3525 | 0.0219 | 3279 | 25596 |
| Cardiomegaly | swin_tiny | nih_test | 0.8787 | 0.8682 | 0.8889 | 0.3371 | 0.0138 | 1069 | 25596 |
| Consolidation | swin_tiny | nih_test | 0.7567 | 0.7467 | 0.7667 | 0.1733 | 0.0152 | 1815 | 25596 |
| Infiltration | swin_tiny | nih_test | 0.7015 | 0.6939 | 0.7085 | 0.4032 | 0.0336 | 6112 | 25596 |
| Nodule/Mass | swin_tiny | nih_test | 0.7704 | 0.7613 | 0.7799 | 0.3780 | 0.0402 | 3052 | 25596 |
| Pleural effusion | swin_tiny | nih_test | 0.8292 | 0.8231 | 0.8350 | 0.5148 | 0.0325 | 4658 | 25596 |
| Pleural thickening | swin_tiny | nih_test | 0.7665 | 0.7529 | 0.7799 | 0.1370 | 0.0077 | 1143 | 25596 |
| Pneumothorax | swin_tiny | nih_test | 0.8584 | 0.8509 | 0.8657 | 0.4231 | 0.0479 | 2665 | 25596 |
| Pulmonary fibrosis | swin_tiny | nih_test | 0.8129 | 0.7916 | 0.8329 | 0.0965 | 0.0012 | 435 | 25596 |
| Atelectasis | swin_tiny | vinbigdata | 0.7595 | 0.7176 | 0.7983 | 0.0112 | 0.0354 | 62 | 15000 |
| Cardiomegaly | swin_tiny | vinbigdata | 0.8794 | 0.8718 | 0.8875 | 0.5468 | 0.0879 | 1817 | 15000 |
| Consolidation | swin_tiny | vinbigdata | 0.9601 | 0.9468 | 0.9705 | 0.1767 | 0.0137 | 121 | 15000 |
| Infiltration | swin_tiny | vinbigdata | 0.8729 | 0.8465 | 0.8972 | 0.2794 | 0.1001 | 245 | 15000 |
| Nodule/Mass | swin_tiny | vinbigdata | 0.8684 | 0.8485 | 0.8874 | 0.3401 | 0.0298 | 405 | 15000 |
| Pleural effusion | swin_tiny | vinbigdata | 0.9570 | 0.9481 | 0.9655 | 0.7297 | 0.0223 | 634 | 15000 |
| Pleural thickening | swin_tiny | vinbigdata | 0.8720 | 0.8601 | 0.8837 | 0.3787 | 0.0318 | 882 | 15000 |
| Pneumothorax | swin_tiny | vinbigdata | 0.8890 | 0.8374 | 0.9340 | 0.0838 | 0.0133 | 58 | 15000 |
| Pulmonary fibrosis | swin_tiny | vinbigdata | 0.8071 | 0.7929 | 0.8224 | 0.3781 | 0.0446 | 1017 | 15000 |

---

## 5. RESULTS FILES FOR ERROR DETECTION, LOCALISATION, RUNTIME

Search across `signal/`, `lime and shap/`, `Swin/`, `analysis/`, `evalution/`, and `results/`: 
- `error_detection_pooled.csv`: FOUND (`analysis/results/tables/error_detection_pooled.csv`)
- `error_detection_per_target.csv`: FOUND (`analysis/results/tables/error_detection_per_target.csv`)
- `risk_coverage.csv`: FOUND (`analysis/results/tables/risk_coverage.csv`)
- `internal_vs_external_auroc.csv` & `nih_test_14labels.csv` & `calibration.json`: FOUND under `evalution/results/`
- `localisation*`: **MISSING FILE** (`results/tables/localisation.csv` not yet generated; requires `vin_boxes_224.json`)
- `runtime*` / `benchmark*`: **MISSING FILE** (`results/tables/runtime.csv` not yet generated)
- `agreement_summary*` / `arch_comparison*`: **MISSING FILE** in downloaded folders (`src/analysis/summaries.py` not yet run on Kaggle; `signal_summary.csv` & Section 4 comparison table built directly above)

### `analysis/results/tables/error_detection_pooled.csv`

| model | features | auroc | ci_low | ci_high | diff_vs_m0 | diff_ci_low | diff_ci_high | n_rows | n_errors | n_images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | margin | 0.6913 | 0.6845 | 0.6987 | 0.0000 | 0.0000 | 0.0000 | 27000 | 6305 | 3000 |
| M1 | margin+disagreement | 0.8441 | 0.8386 | 0.8503 | 0.1528 | 0.1462 | 0.1593 | 27000 | 6305 | 3000 |
| M2 | margin+stability | 0.6922 | 0.6851 | 0.6996 | 0.0009 | -0.0002 | 0.0019 | 27000 | 6305 | 3000 |
| M3 | margin+agreement | 0.7081 | 0.7017 | 0.7152 | 0.0168 | 0.0138 | 0.0201 | 27000 | 6305 | 3000 |
| M4 | margin+localisation | 0.7554 | 0.7479 | 0.7638 | 0.0641 | 0.0567 | 0.0719 | 27000 | 6305 | 3000 |
| M5 | margin+discriminativeness | 0.6965 | 0.6893 | 0.7035 | 0.0051 | 0.0029 | 0.0073 | 27000 | 6305 | 3000 |
| M6 | margin+stability+agreement+localisation+discriminativeness | 0.7633 | 0.7564 | 0.7713 | 0.0720 | 0.0645 | 0.0796 | 27000 | 6305 | 3000 |
| M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8532 | 0.8476 | 0.8590 | 0.1618 | 0.1545 | 0.1690 | 27000 | 6305 | 3000 |

### `analysis/results/tables/error_detection_per_target.csv`

| target | model | features | auroc | ci_low | ci_high | diff_vs_m0 | diff_ci_low | diff_ci_high | n_rows | n_errors | n_images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | M0 | margin | 0.4285 | 0.3861 | 0.4726 | 0.0000 | 0.0000 | 0.0000 | 3000 | 354 | 3000 |
| Atelectasis | M1 | margin+disagreement | 0.9107 | 0.8938 | 0.9268 | 0.4822 | 0.4360 | 0.5278 | 3000 | 354 | 3000 |
| Atelectasis | M2 | margin+stability | 0.4678 | 0.4277 | 0.5112 | 0.0393 | 0.0267 | 0.0512 | 3000 | 354 | 3000 |
| Atelectasis | M3 | margin+agreement | 0.7119 | 0.6833 | 0.7395 | 0.2834 | 0.2411 | 0.3248 | 3000 | 354 | 3000 |
| Atelectasis | M4 | margin+localisation | 0.7776 | 0.7532 | 0.8019 | 0.3490 | 0.3020 | 0.3950 | 3000 | 354 | 3000 |
| Atelectasis | M5 | margin+discriminativeness | 0.6157 | 0.5789 | 0.6513 | 0.1872 | 0.1551 | 0.2201 | 3000 | 354 | 3000 |
| Atelectasis | M6 | margin+stability+agreement+localisation+discriminativeness | 0.8135 | 0.7933 | 0.8360 | 0.3850 | 0.3386 | 0.4288 | 3000 | 354 | 3000 |
| Atelectasis | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9247 | 0.9100 | 0.9382 | 0.4962 | 0.4497 | 0.5411 | 3000 | 354 | 3000 |
| Cardiomegaly | M0 | margin | 0.5429 | 0.5169 | 0.5706 | 0.0000 | 0.0000 | 0.0000 | 3000 | 647 | 3000 |
| Cardiomegaly | M1 | margin+disagreement | 0.8174 | 0.8006 | 0.8358 | 0.2745 | 0.2469 | 0.3007 | 3000 | 647 | 3000 |
| Cardiomegaly | M2 | margin+stability | 0.5630 | 0.5353 | 0.5902 | 0.0200 | 0.0007 | 0.0380 | 3000 | 647 | 3000 |
| Cardiomegaly | M3 | margin+agreement | 0.6660 | 0.6425 | 0.6900 | 0.1230 | 0.0960 | 0.1508 | 3000 | 647 | 3000 |
| Cardiomegaly | M4 | margin+localisation | 0.6678 | 0.6427 | 0.6919 | 0.1249 | 0.0946 | 0.1525 | 3000 | 647 | 3000 |
| Cardiomegaly | M5 | margin+discriminativeness | 0.3915 | 0.3665 | 0.4175 | -0.1515 | -0.1865 | -0.1198 | 3000 | 647 | 3000 |
| Cardiomegaly | M6 | margin+stability+agreement+localisation+discriminativeness | 0.6587 | 0.6342 | 0.6821 | 0.1157 | 0.0849 | 0.1452 | 3000 | 647 | 3000 |
| Cardiomegaly | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.7490 | 0.7274 | 0.7706 | 0.2060 | 0.1787 | 0.2315 | 3000 | 647 | 3000 |
| Consolidation | M0 | margin | 0.5106 | 0.4654 | 0.5551 | 0.0000 | 0.0000 | 0.0000 | 3000 | 323 | 3000 |
| Consolidation | M1 | margin+disagreement | 0.9296 | 0.9124 | 0.9438 | 0.4190 | 0.3710 | 0.4673 | 3000 | 323 | 3000 |
| Consolidation | M2 | margin+stability | 0.5637 | 0.5238 | 0.6051 | 0.0531 | 0.0300 | 0.0751 | 3000 | 323 | 3000 |
| Consolidation | M3 | margin+agreement | 0.6427 | 0.6122 | 0.6749 | 0.1321 | 0.0849 | 0.1785 | 3000 | 323 | 3000 |
| Consolidation | M4 | margin+localisation | 0.7710 | 0.7419 | 0.8007 | 0.2603 | 0.2101 | 0.3098 | 3000 | 323 | 3000 |
| Consolidation | M5 | margin+discriminativeness | 0.7136 | 0.6791 | 0.7466 | 0.2029 | 0.1625 | 0.2414 | 3000 | 323 | 3000 |
| Consolidation | M6 | margin+stability+agreement+localisation+discriminativeness | 0.7743 | 0.7464 | 0.8023 | 0.2636 | 0.2155 | 0.3127 | 3000 | 323 | 3000 |
| Consolidation | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9215 | 0.9048 | 0.9365 | 0.4109 | 0.3637 | 0.4595 | 3000 | 323 | 3000 |
| Infiltration | M0 | margin | 0.4780 | 0.4556 | 0.5003 | 0.0000 | 0.0000 | 0.0000 | 3000 | 1005 | 3000 |
| Infiltration | M1 | margin+disagreement | 0.8024 | 0.7864 | 0.8181 | 0.3244 | 0.2949 | 0.3552 | 3000 | 1005 | 3000 |
| Infiltration | M2 | margin+stability | 0.4802 | 0.4573 | 0.5024 | 0.0022 | -0.0058 | 0.0104 | 3000 | 1005 | 3000 |
| Infiltration | M3 | margin+agreement | 0.7301 | 0.7114 | 0.7501 | 0.2521 | 0.2299 | 0.2767 | 3000 | 1005 | 3000 |
| Infiltration | M4 | margin+localisation | 0.6435 | 0.6233 | 0.6641 | 0.1656 | 0.1366 | 0.1934 | 3000 | 1005 | 3000 |
| Infiltration | M5 | margin+discriminativeness | 0.5092 | 0.4869 | 0.5319 | 0.0312 | 0.0106 | 0.0506 | 3000 | 1005 | 3000 |
| Infiltration | M6 | margin+stability+agreement+localisation+discriminativeness | 0.6859 | 0.6671 | 0.7068 | 0.2079 | 0.1802 | 0.2357 | 3000 | 1005 | 3000 |
| Infiltration | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8090 | 0.7930 | 0.8245 | 0.3310 | 0.3007 | 0.3607 | 3000 | 1005 | 3000 |
| Nodule/Mass | M0 | margin | 0.6336 | 0.6120 | 0.6549 | 0.0000 | 0.0000 | 0.0000 | 3000 | 1209 | 3000 |
| Nodule/Mass | M1 | margin+disagreement | 0.8404 | 0.8251 | 0.8568 | 0.2068 | 0.1827 | 0.2322 | 3000 | 1209 | 3000 |
| Nodule/Mass | M2 | margin+stability | 0.6317 | 0.6106 | 0.6520 | -0.0019 | -0.0159 | 0.0122 | 3000 | 1209 | 3000 |
| Nodule/Mass | M3 | margin+agreement | 0.5592 | 0.5386 | 0.5773 | -0.0744 | -0.0976 | -0.0506 | 3000 | 1209 | 3000 |
| Nodule/Mass | M4 | margin+localisation | 0.7579 | 0.7414 | 0.7760 | 0.1243 | 0.1026 | 0.1478 | 3000 | 1209 | 3000 |
| Nodule/Mass | M5 | margin+discriminativeness | 0.6068 | 0.5864 | 0.6282 | -0.0268 | -0.0490 | -0.0064 | 3000 | 1209 | 3000 |
| Nodule/Mass | M6 | margin+stability+agreement+localisation+discriminativeness | 0.7269 | 0.7095 | 0.7458 | 0.0932 | 0.0714 | 0.1187 | 3000 | 1209 | 3000 |
| Nodule/Mass | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8502 | 0.8364 | 0.8656 | 0.2166 | 0.1939 | 0.2396 | 3000 | 1209 | 3000 |
| Pleural effusion | M0 | margin | 0.3956 | 0.3446 | 0.4465 | 0.0000 | 0.0000 | 0.0000 | 3000 | 256 | 3000 |
| Pleural effusion | M1 | margin+disagreement | 0.9297 | 0.9132 | 0.9439 | 0.5341 | 0.4831 | 0.5882 | 3000 | 256 | 3000 |
| Pleural effusion | M2 | margin+stability | 0.4458 | 0.3980 | 0.4928 | 0.0503 | 0.0318 | 0.0699 | 3000 | 256 | 3000 |
| Pleural effusion | M3 | margin+agreement | 0.7110 | 0.6783 | 0.7407 | 0.3154 | 0.2712 | 0.3610 | 3000 | 256 | 3000 |
| Pleural effusion | M4 | margin+localisation | 0.8236 | 0.7979 | 0.8474 | 0.4281 | 0.3797 | 0.4787 | 3000 | 256 | 3000 |
| Pleural effusion | M5 | margin+discriminativeness | 0.5540 | 0.5132 | 0.5917 | 0.1585 | 0.1234 | 0.1966 | 3000 | 256 | 3000 |
| Pleural effusion | M6 | margin+stability+agreement+localisation+discriminativeness | 0.8443 | 0.8217 | 0.8665 | 0.4488 | 0.4004 | 0.4992 | 3000 | 256 | 3000 |
| Pleural effusion | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9369 | 0.9220 | 0.9501 | 0.5413 | 0.4888 | 0.5937 | 3000 | 256 | 3000 |
| Pleural thickening | M0 | margin | 0.5726 | 0.5452 | 0.5998 | 0.0000 | 0.0000 | 0.0000 | 3000 | 735 | 3000 |
| Pleural thickening | M1 | margin+disagreement | 0.8536 | 0.8373 | 0.8700 | 0.2810 | 0.2515 | 0.3103 | 3000 | 735 | 3000 |
| Pleural thickening | M2 | margin+stability | 0.5800 | 0.5543 | 0.6066 | 0.0074 | -0.0131 | 0.0270 | 3000 | 735 | 3000 |
| Pleural thickening | M3 | margin+agreement | 0.6356 | 0.6145 | 0.6609 | 0.0630 | 0.0351 | 0.0928 | 3000 | 735 | 3000 |
| Pleural thickening | M4 | margin+localisation | 0.7409 | 0.7195 | 0.7621 | 0.1683 | 0.1374 | 0.2004 | 3000 | 735 | 3000 |
| Pleural thickening | M5 | margin+discriminativeness | 0.6578 | 0.6343 | 0.6812 | 0.0852 | 0.0572 | 0.1143 | 3000 | 735 | 3000 |
| Pleural thickening | M6 | margin+stability+agreement+localisation+discriminativeness | 0.7641 | 0.7429 | 0.7838 | 0.1915 | 0.1608 | 0.2245 | 3000 | 735 | 3000 |
| Pleural thickening | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8582 | 0.8436 | 0.8725 | 0.2856 | 0.2585 | 0.3150 | 3000 | 735 | 3000 |
| Pneumothorax | M0 | margin | 0.5538 | 0.5221 | 0.5850 | 0.0000 | 0.0000 | 0.0000 | 3000 | 568 | 3000 |
| Pneumothorax | M1 | margin+disagreement | 0.9185 | 0.9054 | 0.9311 | 0.3647 | 0.3322 | 0.3970 | 3000 | 568 | 3000 |
| Pneumothorax | M2 | margin+stability | 0.5493 | 0.5201 | 0.5787 | -0.0045 | -0.0326 | 0.0221 | 3000 | 568 | 3000 |
| Pneumothorax | M3 | margin+agreement | 0.6306 | 0.6035 | 0.6590 | 0.0767 | 0.0426 | 0.1116 | 3000 | 568 | 3000 |
| Pneumothorax | M4 | margin+localisation | 0.6022 | 0.5738 | 0.6295 | 0.0484 | 0.0081 | 0.0888 | 3000 | 568 | 3000 |
| Pneumothorax | M5 | margin+discriminativeness | 0.5574 | 0.5277 | 0.5850 | 0.0036 | -0.0338 | 0.0375 | 3000 | 568 | 3000 |
| Pneumothorax | M6 | margin+stability+agreement+localisation+discriminativeness | 0.6168 | 0.5891 | 0.6438 | 0.0630 | 0.0222 | 0.1035 | 3000 | 568 | 3000 |
| Pneumothorax | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8449 | 0.8267 | 0.8622 | 0.2911 | 0.2568 | 0.3242 | 3000 | 568 | 3000 |
| Pulmonary fibrosis | M0 | margin | 0.5894 | 0.5677 | 0.6089 | 0.0000 | 0.0000 | 0.0000 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M1 | margin+disagreement | 0.7240 | 0.7059 | 0.7418 | 0.1346 | 0.1108 | 0.1602 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M2 | margin+stability | 0.5541 | 0.5326 | 0.5735 | -0.0353 | -0.0545 | -0.0165 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M3 | margin+agreement | 0.5001 | 0.4803 | 0.5213 | -0.0893 | -0.1151 | -0.0635 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M4 | margin+localisation | 0.5773 | 0.5573 | 0.5978 | -0.0120 | -0.0386 | 0.0148 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M5 | margin+discriminativeness | 0.6222 | 0.6014 | 0.6420 | 0.0328 | 0.0092 | 0.0567 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M6 | margin+stability+agreement+localisation+discriminativeness | 0.5820 | 0.5608 | 0.6029 | -0.0074 | -0.0325 | 0.0196 | 3000 | 1208 | 3000 |
| Pulmonary fibrosis | M7 | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.6625 | 0.6421 | 0.6807 | 0.0731 | 0.0488 | 0.0973 | 3000 | 1208 | 3000 |

### `analysis/results/tables/risk_coverage.csv`

| model | model_role | features | coverage | n_kept | n_total | error_rate |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | baseline | margin | 1.0000 | 27000 | 27000 | 0.2335 |
| M0 | baseline | margin | 0.9500 | 25650 | 27000 | 0.2130 |
| M0 | baseline | margin | 0.9000 | 24300 | 27000 | 0.2043 |
| M0 | baseline | margin | 0.8500 | 22950 | 27000 | 0.1938 |
| M0 | baseline | margin | 0.8000 | 21600 | 27000 | 0.1892 |
| M0 | baseline | margin | 0.7500 | 20250 | 27000 | 0.1782 |
| M0 | baseline | margin | 0.7000 | 18900 | 27000 | 0.1729 |
| M0 | baseline | margin | 0.6500 | 17550 | 27000 | 0.1548 |
| M0 | baseline | margin | 0.6000 | 16200 | 27000 | 0.1472 |
| M0 | baseline | margin | 0.5500 | 14850 | 27000 | 0.1438 |
| M0 | baseline | margin | 0.5000 | 13500 | 27000 | 0.1312 |
| M0 | baseline | margin | 0.4500 | 12150 | 27000 | 0.1234 |
| M0 | baseline | margin | 0.4000 | 10800 | 27000 | 0.1152 |
| M0 | baseline | margin | 0.3500 | 9450 | 27000 | 0.1058 |
| M0 | baseline | margin | 0.3000 | 8100 | 27000 | 0.0952 |
| M0 | baseline | margin | 0.2500 | 6750 | 27000 | 0.0999 |
| M0 | baseline | margin | 0.2000 | 5400 | 27000 | 0.0993 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 1.0000 | 27000 | 27000 | 0.2335 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9500 | 25650 | 27000 | 0.2099 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.9000 | 24300 | 27000 | 0.1826 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8500 | 22950 | 27000 | 0.1583 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.8000 | 21600 | 27000 | 0.1359 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.7500 | 20250 | 27000 | 0.1156 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.7000 | 18900 | 27000 | 0.0954 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.6500 | 17550 | 27000 | 0.0787 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.6000 | 16200 | 27000 | 0.0660 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.5500 | 14850 | 27000 | 0.0541 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.5000 | 13500 | 27000 | 0.0453 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.4500 | 12150 | 27000 | 0.0377 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.4000 | 10800 | 27000 | 0.0314 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.3500 | 9450 | 27000 | 0.0262 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.3000 | 8100 | 27000 | 0.0201 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.2500 | 6750 | 27000 | 0.0156 |
| M7 | best | margin+disagreement+stability+agreement+localisation+discriminativeness | 0.2000 | 5400 | 27000 | 0.0120 |

### `evalution/results/tables/nih_test_14labels.csv`

| label | model | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | 0.7618 | 0.7534 | 0.7697 | 0.3265 | 0.0331 | 3279 | 25596 |
| Atelectasis | swin_tiny | 0.7734 | 0.7651 | 0.7808 | 0.3525 | 0.0219 | 3279 | 25596 |
| Atelectasis | efficientnet_b3 | 0.7643 | 0.7562 | 0.7719 | 0.3415 | 0.0179 | 3279 | 25596 |
| Atelectasis | ensemble | 0.7779 | 0.7698 | 0.7853 | 0.3581 | 0.0114 | 3279 | 25596 |
| Cardiomegaly | densenet121 | 0.8766 | 0.8661 | 0.8870 | 0.3272 | 0.0086 | 1069 | 25596 |
| Cardiomegaly | swin_tiny | 0.8787 | 0.8682 | 0.8889 | 0.3371 | 0.0138 | 1069 | 25596 |
| Cardiomegaly | efficientnet_b3 | 0.8675 | 0.8559 | 0.8790 | 0.3272 | 0.0153 | 1069 | 25596 |
| Cardiomegaly | ensemble | 0.8945 | 0.8856 | 0.9035 | 0.3553 | 0.0111 | 1069 | 25596 |
| Effusion | densenet121 | 0.8233 | 0.8172 | 0.8293 | 0.5103 | 0.0377 | 4658 | 25596 |
| Effusion | swin_tiny | 0.8292 | 0.8231 | 0.8350 | 0.5148 | 0.0325 | 4658 | 25596 |
| Effusion | efficientnet_b3 | 0.8232 | 0.8172 | 0.8293 | 0.5145 | 0.0195 | 4658 | 25596 |
| Effusion | ensemble | 0.8352 | 0.8296 | 0.8411 | 0.5319 | 0.0180 | 4658 | 25596 |
| Infiltration | densenet121 | 0.6876 | 0.6801 | 0.6950 | 0.3886 | 0.0524 | 6112 | 25596 |
| Infiltration | swin_tiny | 0.7015 | 0.6939 | 0.7085 | 0.4032 | 0.0336 | 6112 | 25596 |
| Infiltration | efficientnet_b3 | 0.6977 | 0.6904 | 0.7044 | 0.3946 | 0.0500 | 6112 | 25596 |
| Infiltration | ensemble | 0.7047 | 0.6972 | 0.7118 | 0.4034 | 0.0338 | 6112 | 25596 |
| Mass | densenet121 | 0.8048 | 0.7940 | 0.8151 | 0.2982 | 0.0206 | 1748 | 25596 |
| Mass | swin_tiny | 0.8214 | 0.8115 | 0.8306 | 0.3257 | 0.0159 | 1748 | 25596 |
| Mass | efficientnet_b3 | 0.7927 | 0.7809 | 0.8039 | 0.2923 | 0.0176 | 1748 | 25596 |
| Mass | ensemble | 0.8279 | 0.8179 | 0.8370 | 0.3306 | 0.0111 | 1748 | 25596 |
| Nodule | densenet121 | 0.7187 | 0.7054 | 0.7328 | 0.2113 | 0.0077 | 1623 | 25596 |
| Nodule | swin_tiny | 0.7479 | 0.7356 | 0.7610 | 0.2344 | 0.0159 | 1623 | 25596 |
| Nodule | efficientnet_b3 | 0.7279 | 0.7151 | 0.7418 | 0.2008 | 0.0164 | 1623 | 25596 |
| Nodule | ensemble | 0.7510 | 0.7387 | 0.7642 | 0.2356 | 0.0121 | 1623 | 25596 |
| Pneumonia | densenet121 | 0.6918 | 0.6695 | 0.7126 | 0.0479 | 0.0011 | 555 | 25596 |
| Pneumonia | swin_tiny | 0.7206 | 0.6992 | 0.7410 | 0.0532 | 0.0024 | 555 | 25596 |
| Pneumonia | efficientnet_b3 | 0.7060 | 0.6856 | 0.7265 | 0.0481 | 0.0034 | 555 | 25596 |
| Pneumonia | ensemble | 0.7238 | 0.7024 | 0.7445 | 0.0539 | 0.0023 | 555 | 25596 |
| Pneumothorax | densenet121 | 0.8443 | 0.8363 | 0.8524 | 0.4065 | 0.0420 | 2665 | 25596 |
| Pneumothorax | swin_tiny | 0.8584 | 0.8509 | 0.8657 | 0.4231 | 0.0479 | 2665 | 25596 |
| Pneumothorax | efficientnet_b3 | 0.8522 | 0.8442 | 0.8601 | 0.4072 | 0.0519 | 2665 | 25596 |
| Pneumothorax | ensemble | 0.8700 | 0.8632 | 0.8769 | 0.4356 | 0.0446 | 2665 | 25596 |
| Consolidation | densenet121 | 0.7411 | 0.7304 | 0.7517 | 0.1616 | 0.0192 | 1815 | 25596 |
| Consolidation | swin_tiny | 0.7567 | 0.7467 | 0.7667 | 0.1733 | 0.0152 | 1815 | 25596 |
| Consolidation | efficientnet_b3 | 0.7365 | 0.7264 | 0.7464 | 0.1568 | 0.0103 | 1815 | 25596 |
| Consolidation | ensemble | 0.7576 | 0.7477 | 0.7676 | 0.1739 | 0.0103 | 1815 | 25596 |
| Edema | densenet121 | 0.8331 | 0.8209 | 0.8449 | 0.1571 | 0.0083 | 925 | 25596 |
| Edema | swin_tiny | 0.8457 | 0.8343 | 0.8565 | 0.1650 | 0.0114 | 925 | 25596 |
| Edema | efficientnet_b3 | 0.8348 | 0.8227 | 0.8465 | 0.1650 | 0.0054 | 925 | 25596 |
| Edema | ensemble | 0.8511 | 0.8403 | 0.8616 | 0.1735 | 0.0065 | 925 | 25596 |
| Emphysema | densenet121 | 0.8876 | 0.8758 | 0.8984 | 0.3820 | 0.0084 | 1093 | 25596 |
| Emphysema | swin_tiny | 0.8994 | 0.8888 | 0.9091 | 0.3909 | 0.0110 | 1093 | 25596 |
| Emphysema | efficientnet_b3 | 0.8901 | 0.8794 | 0.9005 | 0.3595 | 0.0100 | 1093 | 25596 |
| Emphysema | ensemble | 0.9123 | 0.9031 | 0.9210 | 0.4051 | 0.0077 | 1093 | 25596 |
| Fibrosis | densenet121 | 0.7850 | 0.7630 | 0.8065 | 0.0835 | 0.0015 | 435 | 25596 |
| Fibrosis | swin_tiny | 0.8129 | 0.7916 | 0.8329 | 0.0965 | 0.0012 | 435 | 25596 |
| Fibrosis | efficientnet_b3 | 0.7971 | 0.7758 | 0.8181 | 0.0852 | 0.0013 | 435 | 25596 |
| Fibrosis | ensemble | 0.8220 | 0.8025 | 0.8419 | 0.0999 | 0.0019 | 435 | 25596 |
| Pleural_Thickening | densenet121 | 0.7550 | 0.7405 | 0.7675 | 0.1247 | 0.0123 | 1143 | 25596 |
| Pleural_Thickening | swin_tiny | 0.7665 | 0.7529 | 0.7799 | 0.1370 | 0.0077 | 1143 | 25596 |
| Pleural_Thickening | efficientnet_b3 | 0.7428 | 0.7277 | 0.7562 | 0.1209 | 0.0074 | 1143 | 25596 |
| Pleural_Thickening | ensemble | 0.7699 | 0.7558 | 0.7827 | 0.1356 | 0.0072 | 1143 | 25596 |
| Hernia | densenet121 | 0.7723 | 0.7119 | 0.8301 | 0.1522 | 0.0091 | 86 | 25596 |
| Hernia | swin_tiny | 0.7429 | 0.6843 | 0.7988 | 0.0131 | 0.0067 | 86 | 25596 |
| Hernia | efficientnet_b3 | 0.8124 | 0.7673 | 0.8542 | 0.0555 | 0.0089 | 86 | 25596 |
| Hernia | ensemble | 0.8401 | 0.7855 | 0.8865 | 0.1425 | 0.0082 | 86 | 25596 |

### `evalution/results/tables/internal_vs_external_auroc.csv`

| target | model | dataset | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | nih_test | 0.7618 | 0.7534 | 0.7697 | 0.3265 | 0.0331 | 3279 | 25596 |
| Atelectasis | swin_tiny | nih_test | 0.7734 | 0.7651 | 0.7808 | 0.3525 | 0.0219 | 3279 | 25596 |
| Atelectasis | efficientnet_b3 | nih_test | 0.7643 | 0.7562 | 0.7719 | 0.3415 | 0.0179 | 3279 | 25596 |
| Atelectasis | ensemble | nih_test | 0.7779 | 0.7698 | 0.7853 | 0.3581 | 0.0114 | 3279 | 25596 |
| Cardiomegaly | densenet121 | nih_test | 0.8766 | 0.8661 | 0.8870 | 0.3272 | 0.0086 | 1069 | 25596 |
| Cardiomegaly | swin_tiny | nih_test | 0.8787 | 0.8682 | 0.8889 | 0.3371 | 0.0138 | 1069 | 25596 |
| Cardiomegaly | efficientnet_b3 | nih_test | 0.8675 | 0.8559 | 0.8790 | 0.3272 | 0.0153 | 1069 | 25596 |
| Cardiomegaly | ensemble | nih_test | 0.8945 | 0.8856 | 0.9035 | 0.3553 | 0.0111 | 1069 | 25596 |
| Consolidation | densenet121 | nih_test | 0.7411 | 0.7304 | 0.7517 | 0.1616 | 0.0192 | 1815 | 25596 |
| Consolidation | swin_tiny | nih_test | 0.7567 | 0.7467 | 0.7667 | 0.1733 | 0.0152 | 1815 | 25596 |
| Consolidation | efficientnet_b3 | nih_test | 0.7365 | 0.7264 | 0.7464 | 0.1568 | 0.0103 | 1815 | 25596 |
| Consolidation | ensemble | nih_test | 0.7576 | 0.7477 | 0.7676 | 0.1739 | 0.0103 | 1815 | 25596 |
| Infiltration | densenet121 | nih_test | 0.6876 | 0.6801 | 0.6950 | 0.3886 | 0.0524 | 6112 | 25596 |
| Infiltration | swin_tiny | nih_test | 0.7015 | 0.6939 | 0.7085 | 0.4032 | 0.0336 | 6112 | 25596 |
| Infiltration | efficientnet_b3 | nih_test | 0.6977 | 0.6904 | 0.7044 | 0.3946 | 0.0500 | 6112 | 25596 |
| Infiltration | ensemble | nih_test | 0.7047 | 0.6972 | 0.7118 | 0.4034 | 0.0338 | 6112 | 25596 |
| Nodule/Mass | densenet121 | nih_test | 0.7504 | 0.7407 | 0.7600 | 0.3492 | 0.0365 | 3052 | 25596 |
| Nodule/Mass | swin_tiny | nih_test | 0.7704 | 0.7613 | 0.7799 | 0.3780 | 0.0402 | 3052 | 25596 |
| Nodule/Mass | efficientnet_b3 | nih_test | 0.7449 | 0.7351 | 0.7548 | 0.3455 | 0.0479 | 3052 | 25596 |
| Nodule/Mass | ensemble | nih_test | 0.7753 | 0.7663 | 0.7849 | 0.3840 | 0.0380 | 3052 | 25596 |
| Pleural effusion | densenet121 | nih_test | 0.8233 | 0.8172 | 0.8293 | 0.5103 | 0.0377 | 4658 | 25596 |
| Pleural effusion | swin_tiny | nih_test | 0.8292 | 0.8231 | 0.8350 | 0.5148 | 0.0325 | 4658 | 25596 |
| Pleural effusion | efficientnet_b3 | nih_test | 0.8232 | 0.8172 | 0.8293 | 0.5145 | 0.0195 | 4658 | 25596 |
| Pleural effusion | ensemble | nih_test | 0.8352 | 0.8296 | 0.8411 | 0.5319 | 0.0180 | 4658 | 25596 |
| Pleural thickening | densenet121 | nih_test | 0.7550 | 0.7405 | 0.7675 | 0.1247 | 0.0123 | 1143 | 25596 |
| Pleural thickening | swin_tiny | nih_test | 0.7665 | 0.7529 | 0.7799 | 0.1370 | 0.0077 | 1143 | 25596 |
| Pleural thickening | efficientnet_b3 | nih_test | 0.7428 | 0.7277 | 0.7562 | 0.1209 | 0.0074 | 1143 | 25596 |
| Pleural thickening | ensemble | nih_test | 0.7699 | 0.7558 | 0.7827 | 0.1356 | 0.0072 | 1143 | 25596 |
| Pneumothorax | densenet121 | nih_test | 0.8443 | 0.8363 | 0.8524 | 0.4065 | 0.0420 | 2665 | 25596 |
| Pneumothorax | swin_tiny | nih_test | 0.8584 | 0.8509 | 0.8657 | 0.4231 | 0.0479 | 2665 | 25596 |
| Pneumothorax | efficientnet_b3 | nih_test | 0.8522 | 0.8442 | 0.8601 | 0.4072 | 0.0519 | 2665 | 25596 |
| Pneumothorax | ensemble | nih_test | 0.8700 | 0.8632 | 0.8769 | 0.4356 | 0.0446 | 2665 | 25596 |
| Pulmonary fibrosis | densenet121 | nih_test | 0.7850 | 0.7630 | 0.8065 | 0.0835 | 0.0015 | 435 | 25596 |
| Pulmonary fibrosis | swin_tiny | nih_test | 0.8129 | 0.7916 | 0.8329 | 0.0965 | 0.0012 | 435 | 25596 |
| Pulmonary fibrosis | efficientnet_b3 | nih_test | 0.7971 | 0.7758 | 0.8181 | 0.0852 | 0.0013 | 435 | 25596 |
| Pulmonary fibrosis | ensemble | nih_test | 0.8220 | 0.8025 | 0.8419 | 0.0999 | 0.0019 | 435 | 25596 |
| Atelectasis | densenet121 | vinbigdata | 0.7906 | 0.7428 | 0.8367 | 0.0118 | 0.0330 | 62 | 15000 |
| Atelectasis | swin_tiny | vinbigdata | 0.7595 | 0.7176 | 0.7983 | 0.0112 | 0.0354 | 62 | 15000 |
| Atelectasis | efficientnet_b3 | vinbigdata | 0.7261 | 0.6801 | 0.7672 | 0.0080 | 0.0483 | 62 | 15000 |
| Atelectasis | ensemble | vinbigdata | 0.7721 | 0.7341 | 0.8104 | 0.0098 | 0.0389 | 62 | 15000 |
| Cardiomegaly | densenet121 | vinbigdata | 0.9060 | 0.8991 | 0.9134 | 0.6408 | 0.0848 | 1817 | 15000 |
| Cardiomegaly | swin_tiny | vinbigdata | 0.8794 | 0.8718 | 0.8875 | 0.5468 | 0.0879 | 1817 | 15000 |
| Cardiomegaly | efficientnet_b3 | vinbigdata | 0.8901 | 0.8815 | 0.8987 | 0.5871 | 0.0947 | 1817 | 15000 |
| Cardiomegaly | ensemble | vinbigdata | 0.9151 | 0.9090 | 0.9211 | 0.6335 | 0.0892 | 1817 | 15000 |
| Consolidation | densenet121 | vinbigdata | 0.9191 | 0.8883 | 0.9453 | 0.1291 | 0.0172 | 121 | 15000 |
| Consolidation | swin_tiny | vinbigdata | 0.9601 | 0.9468 | 0.9705 | 0.1767 | 0.0137 | 121 | 15000 |
| Consolidation | efficientnet_b3 | vinbigdata | 0.9626 | 0.9521 | 0.9718 | 0.1960 | 0.0195 | 121 | 15000 |
| Consolidation | ensemble | vinbigdata | 0.9670 | 0.9565 | 0.9757 | 0.2047 | 0.0181 | 121 | 15000 |
| Infiltration | densenet121 | vinbigdata | 0.7491 | 0.7149 | 0.7798 | 0.1355 | 0.1288 | 245 | 15000 |
| Infiltration | swin_tiny | vinbigdata | 0.8729 | 0.8465 | 0.8972 | 0.2794 | 0.1001 | 245 | 15000 |
| Infiltration | efficientnet_b3 | vinbigdata | 0.8313 | 0.7986 | 0.8603 | 0.2254 | 0.0801 | 245 | 15000 |
| Infiltration | ensemble | vinbigdata | 0.8474 | 0.8180 | 0.8727 | 0.2413 | 0.1039 | 245 | 15000 |
| Nodule/Mass | densenet121 | vinbigdata | 0.8434 | 0.8203 | 0.8655 | 0.3120 | 0.0303 | 405 | 15000 |
| Nodule/Mass | swin_tiny | vinbigdata | 0.8684 | 0.8485 | 0.8874 | 0.3401 | 0.0298 | 405 | 15000 |
| Nodule/Mass | efficientnet_b3 | vinbigdata | 0.8383 | 0.8159 | 0.8602 | 0.3251 | 0.0244 | 405 | 15000 |
| Nodule/Mass | ensemble | vinbigdata | 0.8749 | 0.8556 | 0.8927 | 0.3686 | 0.0284 | 405 | 15000 |
| Pleural effusion | densenet121 | vinbigdata | 0.9472 | 0.9360 | 0.9559 | 0.6760 | 0.0210 | 634 | 15000 |
| Pleural effusion | swin_tiny | vinbigdata | 0.9570 | 0.9481 | 0.9655 | 0.7297 | 0.0223 | 634 | 15000 |
| Pleural effusion | efficientnet_b3 | vinbigdata | 0.9389 | 0.9265 | 0.9498 | 0.7031 | 0.0231 | 634 | 15000 |
| Pleural effusion | ensemble | vinbigdata | 0.9581 | 0.9487 | 0.9661 | 0.7385 | 0.0251 | 634 | 15000 |
| Pleural thickening | densenet121 | vinbigdata | 0.8196 | 0.8055 | 0.8348 | 0.3021 | 0.0353 | 882 | 15000 |
| Pleural thickening | swin_tiny | vinbigdata | 0.8720 | 0.8601 | 0.8837 | 0.3787 | 0.0318 | 882 | 15000 |
| Pleural thickening | efficientnet_b3 | vinbigdata | 0.8743 | 0.8619 | 0.8853 | 0.3879 | 0.0292 | 882 | 15000 |
| Pleural thickening | ensemble | vinbigdata | 0.8822 | 0.8713 | 0.8937 | 0.3991 | 0.0321 | 882 | 15000 |
| Pneumothorax | densenet121 | vinbigdata | 0.8164 | 0.7453 | 0.8824 | 0.0574 | 0.0151 | 58 | 15000 |
| Pneumothorax | swin_tiny | vinbigdata | 0.8890 | 0.8374 | 0.9340 | 0.0838 | 0.0133 | 58 | 15000 |
| Pneumothorax | efficientnet_b3 | vinbigdata | 0.8715 | 0.8223 | 0.9170 | 0.0806 | 0.0156 | 58 | 15000 |
| Pneumothorax | ensemble | vinbigdata | 0.9079 | 0.8694 | 0.9419 | 0.0945 | 0.0147 | 58 | 15000 |
| Pulmonary fibrosis | densenet121 | vinbigdata | 0.7561 | 0.7401 | 0.7717 | 0.2638 | 0.0447 | 1017 | 15000 |
| Pulmonary fibrosis | swin_tiny | vinbigdata | 0.8071 | 0.7929 | 0.8224 | 0.3781 | 0.0446 | 1017 | 15000 |
| Pulmonary fibrosis | efficientnet_b3 | vinbigdata | 0.8094 | 0.7959 | 0.8234 | 0.3433 | 0.0473 | 1017 | 15000 |
| Pulmonary fibrosis | ensemble | vinbigdata | 0.8183 | 0.8053 | 0.8323 | 0.3799 | 0.0456 | 1017 | 15000 |

### `evalution/results/calibration.json`

```json
{
  "runs": [
    "densenet121",
    "swin_tiny",
    "efficientnet_b3"
  ],
  "temperatures": {
    "densenet121": 0.8192194700241089,
    "swin_tiny": 0.7936571836471558,
    "efficientnet_b3": 0.8001461625099182
  },
  "thresholds": {
    "Atelectasis": 0.097139872610569,
    "Cardiomegaly": 0.018559517338871956,
    "Consolidation": 0.040447477251291275,
    "Infiltration": 0.12936066091060638,
    "Nodule/Mass": 0.04003715142607689,
    "Pleural effusion": 0.0748709961771965,
    "Pleural thickening": 0.027030540630221367,
    "Pneumothorax": 0.02362927794456482,
    "Pulmonary fibrosis": 0.01897352933883667
  },
  "val_ece": {
    "densenet121": {
      "before": 0.0217202252628442,
      "after": 0.010691382578378672,
      "per_label_before": {
        "Atelectasis": 0.015344993181607048,
        "Cardiomegaly": 0.021177112040348445,
        "Effusion": 0.019026875776682453,
        "Infiltration": 0.028649728081608473,
        "Mass": 0.021101287447237646,
        "Nodule": 0.01798700415040115,
        "Pneumonia": 0.022180799589360693,
        "Pneumothorax": 0.01924170508672955,
        "Consolidation": 0.023439499102152084,
        "Edema": 0.03003332566931074,
        "Emphysema": 0.019939672041309957,
        "Fibrosis": 0.02104813693284836,
        "Pleural_Thickening": 0.0181658725483234,
        "Hernia": 0.026747142031898825
      },
      "per_label_after": {
        "Atelectasis": 0.022156394606647603,
        "Cardiomegaly": 0.0070292212103146064,
        "Effusion": 0.017325742791387242,
        "Infiltration": 0.02570773290278795,
        "Mass": 0.009750628946951927,
        "Nodule": 0.01514475151128572,
        "Pneumonia": 0.00494173078600493,
        "Pneumothorax": 0.004276538995919088,
        "Consolidation": 0.004990109415700545,
        "Edema": 0.011964033190679272,
        "Emphysema": 0.006208502065389293,
        "Fibrosis": 0.005004081689641048,
        "Pleural_Thickening": 0.003826538699640468,
        "Hernia": 0.011353349284951674
      }
    },
    "swin_tiny": {
      "before": 0.024000321821945537,
      "after": 0.009270051985374216,
      "per_label_before": {
        "Atelectasis": 0.0187013965931418,
        "Cardiomegaly": 0.022635406222298093,
        "Effusion": 0.02063349344466709,
        "Infiltration": 0.037865138293361876,
        "Mass": 0.028546821738210916,
        "Nodule": 0.017229120843302862,
        "Pneumonia": 0.022155284547352234,
        "Pneumothorax": 0.018408094114142168,
        "Consolidation": 0.02461936223462926,
        "Edema": 0.03204107180085458,
        "Emphysema": 0.02210793045826979,
        "Fibrosis": 0.02342432845428307,
        "Pleural_Thickening": 0.023449101035040526,
        "Hernia": 0.02418795572768332
      },
      "per_label_after": {
        "Atelectasis": 0.024336657550742276,
        "Cardiomegaly": 0.007132174790303251,
        "Effusion": 0.014364246868759535,
        "Infiltration": 0.012968294904448311,
        "Mass": 0.005713900951018121,
        "Nodule": 0.017975952053703857,
        "Pneumonia": 0.0031513892173923638,
        "Pneumothorax": 0.005426863819828243,
        "Consolidation": 0.004881034702197994,
        "Edema": 0.011589044479395155,
        "Emphysema": 0.005590919255263666,
        "Fibrosis": 0.005091570412173173,
        "Pleural_Thickening": 0.002925631302011702,
        "Hernia": 0.008633047488001363
      }
    },
    "efficientnet_b3": {
      "before": 0.023497582617864575,
      "after": 0.01022875436056664,
      "per_label_before": {
        "Atelectasis": 0.03314816867292756,
        "Cardiomegaly": 0.020977211926261487,
        "Effusion": 0.028003911193817736,
        "Infiltration": 0.014135702654363954,
        "Mass": 0.019872322302969567,
        "Nodule": 0.015743965057953384,
        "Pneumonia": 0.02082283523712203,
        "Pneumothorax": 0.018393461165916915,
        "Consolidation": 0.034819277346954974,
        "Edema": 0.025839492810011116,
        "Emphysema": 0.02186184237081259,
        "Fibrosis": 0.022840742038087978,
        "Pleural_Thickening": 0.025721803759920156,
        "Hernia": 0.02678542011298455
      },
      "per_label_after": {
        "Atelectasis": 0.012077528587502804,
        "Cardiomegaly": 0.004680665455386252,
        "Effusion": 0.01110102573498525,
        "Infiltration": 0.03414029948199712,
        "Mass": 0.005573484889553697,
        "Nodule": 0.022165460050611638,
        "Pneumonia": 0.0027508456821086417,
        "Pneumothorax": 0.006764500167999314,
        "Consolidation": 0.011784898856213694,
        "Edema": 0.00788423538928315,
        "Emphysema": 0.006038777820114416,
        "Fibrosis": 0.004461354432624386,
        "Pleural_Thickening": 0.003379931197433499,
        "Hernia": 0.010399553302119125
      }
    },
    "ensemble_shared": {
      "mean_ece": 0.010857434756660143,
      "per_target": {
        "Atelectasis": 0.011779602509508123,
        "Cardiomegaly": 0.006454099342597183,
        "Consolidation": 0.0035585615506807137,
        "Infiltration": 0.01876645170031607,
        "Nodule/Mass": 0.03432074546801272,
        "Pleural effusion": 0.00920134453020444,
        "Pleural thickening": 0.003768433539502531,
        "Pneumothorax": 0.004894227222452225,
        "Pulmonary fibrosis": 0.004973446946667296
      }
    }
  }
}
```

---

## 6. PROBLEMS

1. **Missing stdout logs and Phase 5 downstream tables:** No `.log`/`.txt` training or evaluation console logs and no `metrics.csv` epoch histories were saved inside the 5 downloaded folders (`evalution/`, `signal/`, `Swin/`, `lime and shap/`, `analysis/`). Files `localisation.csv`, `runtime.csv`, `agreement_summary.csv`, and `arch_comparison.csv` do not exist on disk.
2. **Swin-T OOM and `model.norm` collapse resolved, minor residual NaNs remain:** Prior `signals_A_swin.csv.gz` suffered a CUDA OOM at `maps_p2` (`13.9 GB` due to leaked `pytorch-grad-cam` hooks and retained autograd graphs) and `77-80%` NaN signals (`model.norm` post-block LayerNorm with zero spatial gradient variance). After fixing `cam.py` (`layers.3.blocks.1.norm1`, `--batch-size 16`, hook/graph cleanup), the real downloaded `Swin/results/signals/signals_A_swin.csv.gz` (`9,000` rows) dropped NaNs to **`2.03%` (`183/9000` in `stability`, `180/9000` in `discriminativeness`, `0` in `agreement` & `localisation`)** and `localisation == 0` to **`3.16%` (`284/9000`)**.
3. **Subset B target imbalance:** Among the `300` images in Subset B (`lime_shap_B.csv.gz`), `Infiltration` accounted for `230` (`76.7%`) of primary targets while `Consolidation` had `0`.
4. **No pre-rendered PNGs for LIME/SHAP:** `lime and shap/results/` stored heatmaps in `lime_shap_B_maps20.npz` rather than `.png` files; `export/figures/lime_shap_overlays.png` was rendered directly from those saved `.npz` arrays.
