# Project 60 — Report Export

## 1. ENVIRONMENT

- **Local Python:** `3.11.14 | packaged by Anaconda, Inc. | (main, Oct 21 2025, 18:30:03) [MSC v.1929 64 bit (AMD64)]`
- **Local CUDA available:** `False` (CPU-only PyTorch on laptop; Kaggle GPU type: `NOT RUN / not recorded in local repo`)

**Filtered `pip list` (local `.venv`):**
```text
captum                 0.9.0
grad-cam               1.5.7
gradio                 6.33.0
lime                   0.2.0.1
matplotlib             3.11.2
numpy                  2.4.6
opencv-python-headless 5.1.0.95
pandas                 3.1.2
pillow                 13.0.0
pytest                 9.2.0
PyYAML                 6.0.4
scikit-learn           1.9.1
scipy                  1.17.1
shap                   0.51.0
timm                   1.0.31
torch                  2.15.0+cpu
torchvision            0.29.2+cpu
torchxrayvision        1.5.7
tqdm                   4.70.1
```

**Dataset paths (`configs/paths.yaml`):**
```yaml
# Path profiles for Project 60.
# Select profile via P60_PROFILE environment variable ("local" or "kaggle").
# Note: Kaggle input folders below are placeholders; update them after Step 1.1.

local:
  nih_raw: data/raw/nih
  vin_raw: data/raw/vinbigdata
  nih_224: data/processed/nih_224
  vin_224: data/processed/vin_224
  work_dir: work
  results_dir: results

kaggle:
  nih_raw: /kaggle/input/datasets/nih-chest-xrays/data
  vin_raw: /kaggle/input/datasets/xhlulu/vinbigdata-chest-xray-resized-png-256x256
  nih_224: /kaggle/input/datasets/anurudhshrestha/p60-nih-224/p60-nih-224/nih_224.npy
  nih_index: /kaggle/input/datasets/anurudhshrestha/p60-nih-224/p60-nih-224/nih_index.csv
  vin_224: /kaggle/input/datasets/anurudhshrestha/p60-nih-224/p60-vin-224/vin_224.npy
  vin_index: /kaggle/input/datasets/anurudhshrestha/p60-nih-224/p60-vin-224/vin_index.csv
  vin_boxes: /kaggle/input/datasets/anurudhshrestha/p60-nih-224/p60-vin-224/vin_boxes_224.json
  work_dir: /kaggle/working
  results_dir: /kaggle/working/results
```

## 2. DATA

- **NIH ChestX-ray14:**
  - Test split (`nih_test`, observed in `tables/nih_test_14labels.txt` & `tables/internal_vs_external_auroc.txt`): `25,596` images (`n_total = 25596`).
  - Train and validation image/patient counts and test patient count: `NOT RUN` (`nih_index.csv` is not present locally; `src/data/build_nih_index.py` defines official `test_list.txt` = `test`, and `train_val_list.txt` split 90/10 by `patient_id` with seed `42` into `train` and `val`).
- **External dataset (VinBigData):**
  - External evaluation set (`vinbigdata`, observed in `tables/internal_vs_external_auroc.txt`): `15,000` images (`n_total = 15000`).
  - Train/val/test split: N/A (full `15,000`-image set used as external test set; `vin_index.csv` is not present locally, patient IDs not part of `vin_index.csv`).
- **`train_fraction` used:** `1.0` (configured in `configs/densenet121.yaml`, `configs/swin_tiny.yaml`, `configs/efficientnet_b3.yaml`).
- **Image size:** `224` (`224 x 224` grayscale repeated to 3 channels with ImageNet normalisation; NO horizontal flip).

**14 NIH findings (`NIH_LABELS`, in order) & 9 `SHARED_TARGETS` mapping (`src/constants.py`):**
```python
"""Dataset labels and cross-dataset target mappings for Project 60.

How to run:
    python -m src.constants
"""

from __future__ import annotations

import argparse
import json

NIH_LABELS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)

# 9 shared targets mapping NIH ChestX-ray14 label(s) to VinBigData class names.
# Note: For 'Nodule/Mass', the NIH score is max(Nodule, Mass) per SPEC.md.
SHARED_TARGETS: dict[str, dict[str, object]] = {
    "Atelectasis": {
        "nih_labels": ("Atelectasis",),
        "vin_class": "Atelectasis",
    },
    "Cardiomegaly": {
        "nih_labels": ("Cardiomegaly",),
        "vin_class": "Cardiomegaly",
    },
    "Consolidation": {
        "nih_labels": ("Consolidation",),
        "vin_class": "Consolidation",
    },
    "Infiltration": {
        "nih_labels": ("Infiltration",),
        "vin_class": "Infiltration",
    },
    "Nodule/Mass": {
        "nih_labels": ("Nodule", "Mass"),
        "vin_class": "Nodule/Mass",
    },
    "Pleural effusion": {
        "nih_labels": ("Effusion",),
        "vin_class": "Pleural effusion",
    },
    "Pleural thickening": {
        "nih_labels": ("Pleural_Thickening",),
        "vin_class": "Pleural thickening",
    },
    "Pneumothorax": {
        "nih_labels": ("Pneumothorax",),
        "vin_class": "Pneumothorax",
    },
    "Pulmonary fibrosis": {
        "nih_labels": ("Fibrosis",),
        "vin_class": "Pulmonary fibrosis",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print NIH_LABELS (14) and SHARED_TARGETS (9)."
    )
    parser.parse_args()
    payload = {
        "nih_labels": list(NIH_LABELS),
        "shared_targets": {
            k: {"nih_labels": list(v["nih_labels"]), "vin_class": v["vin_class"]}
            for k, v in SHARED_TARGETS.items()
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
```

## 3. TRAINING CONFIG

| Model | `timm_name` | LR | Weight Decay | Batch Size | Configured Epochs | Epochs Actually Run | Optimizer | Scheduler | Loss | Augmentation (Train) | Mixed Precision | Seed | Training Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenseNet-121 | `densenet121` | `1e-4` | `1e-4` | `64` | `8` | NOT RUN (metrics.csv not present locally) | `AdamW` | 300-step linear warmup + cosine decay to `1e-6` | `BCEWithLogitsLoss` (label smoothing `0.05`) | `RandomResizedCrop(224, scale=(0.8,1.0), ratio=(0.95,1.05))`, `RandomRotation(10)`, `ColorJitter(brightness=0.1, contrast=0.1)` (no h-flip) | `torch.cuda.amp` (enabled on CUDA) | `42` | NOT RUN (metrics.csv not present locally) |
| Swin-T | `swin_tiny_patch4_window7_224` | `5e-5` | `0.05` | `48` | `6` | NOT RUN (metrics.csv not present locally) | `AdamW` | 300-step linear warmup + cosine decay to `1e-6` | `BCEWithLogitsLoss` (label smoothing `0.05`) | Same as above | `torch.cuda.amp` (enabled on CUDA) | `42` | NOT RUN (metrics.csv not present locally) |
| EfficientNet-B3 | `efficientnet_b3` | `2e-4` | `1e-4` | `64` | `8` | NOT RUN (metrics.csv not present locally) | `AdamW` | 300-step linear warmup + cosine decay to `1e-6` | `BCEWithLogitsLoss` (label smoothing `0.05`) | Same as above | `torch.cuda.amp` (enabled on CUDA) | `42` | NOT RUN (metrics.csv not present locally) |

**`configs/densenet121.yaml`:**
```yaml
run_name: densenet121
timm_name: densenet121
lr: 1.0e-4
weight_decay: 1.0e-4
batch_size: 64
epochs: 8
train_fraction: 1.0
img_size: 224
seed: 42
label_smoothing: 0.05
warmup_steps: 300
patience: 2
```

**`configs/swin_tiny.yaml`:**
```yaml
run_name: swin_tiny
timm_name: swin_tiny_patch4_window7_224
lr: 5.0e-5
weight_decay: 0.05
batch_size: 48
epochs: 6
train_fraction: 1.0
img_size: 224
seed: 42
label_smoothing: 0.05
warmup_steps: 300
patience: 2
```

**`configs/efficientnet_b3.yaml`:**
```yaml
run_name: efficientnet_b3
timm_name: efficientnet_b3
lr: 2.0e-4
weight_decay: 1.0e-4
batch_size: 64
epochs: 8
train_fraction: 1.0
img_size: 224
seed: 42
label_smoothing: 0.05
warmup_steps: 300
patience: 2
```

## 4. RESULTS

### 4a) Per-finding AUROC and AUPRC on NIH test set (`tables/nih_test_14labels.txt`)

| label | model | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | 0.761849 | 0.753423 | 0.769666 | 0.326515 | 0.033131 | 3279 | 25596 |
| Atelectasis | swin_tiny | 0.773383 | 0.765138 | 0.780839 | 0.352453 | 0.021883 | 3279 | 25596 |
| Atelectasis | efficientnet_b3 | 0.764296 | 0.756159 | 0.771910 | 0.341509 | 0.017874 | 3279 | 25596 |
| Atelectasis | ensemble | 0.777938 | 0.769797 | 0.785279 | 0.358142 | 0.011387 | 3279 | 25596 |
| Cardiomegaly | densenet121 | 0.876587 | 0.866147 | 0.887001 | 0.327217 | 0.008634 | 1069 | 25596 |
| Cardiomegaly | swin_tiny | 0.878665 | 0.868218 | 0.888862 | 0.337100 | 0.013847 | 1069 | 25596 |
| Cardiomegaly | efficientnet_b3 | 0.867529 | 0.855915 | 0.879033 | 0.327194 | 0.015312 | 1069 | 25596 |
| Cardiomegaly | ensemble | 0.894502 | 0.885586 | 0.903548 | 0.355339 | 0.011109 | 1069 | 25596 |
| Effusion | densenet121 | 0.823288 | 0.817164 | 0.829326 | 0.510339 | 0.037681 | 4658 | 25596 |
| Effusion | swin_tiny | 0.829174 | 0.823112 | 0.835043 | 0.514786 | 0.032497 | 4658 | 25596 |
| Effusion | efficientnet_b3 | 0.823176 | 0.817196 | 0.829324 | 0.514537 | 0.019468 | 4658 | 25596 |
| Effusion | ensemble | 0.835159 | 0.829583 | 0.841117 | 0.531858 | 0.017978 | 4658 | 25596 |
| Infiltration | densenet121 | 0.687616 | 0.680146 | 0.695047 | 0.388626 | 0.052413 | 6112 | 25596 |
| Infiltration | swin_tiny | 0.701533 | 0.693936 | 0.708543 | 0.403179 | 0.033630 | 6112 | 25596 |
| Infiltration | efficientnet_b3 | 0.697694 | 0.690433 | 0.704352 | 0.394630 | 0.050009 | 6112 | 25596 |
| Infiltration | ensemble | 0.704680 | 0.697225 | 0.711786 | 0.403450 | 0.033804 | 6112 | 25596 |
| Mass | densenet121 | 0.804835 | 0.793981 | 0.815062 | 0.298199 | 0.020588 | 1748 | 25596 |
| Mass | swin_tiny | 0.821405 | 0.811539 | 0.830594 | 0.325744 | 0.015917 | 1748 | 25596 |
| Mass | efficientnet_b3 | 0.792691 | 0.780923 | 0.803896 | 0.292311 | 0.017633 | 1748 | 25596 |
| Mass | ensemble | 0.827915 | 0.817933 | 0.836998 | 0.330563 | 0.011098 | 1748 | 25596 |
| Nodule | densenet121 | 0.718700 | 0.705424 | 0.732820 | 0.211270 | 0.007741 | 1623 | 25596 |
| Nodule | swin_tiny | 0.747897 | 0.735583 | 0.761002 | 0.234436 | 0.015863 | 1623 | 25596 |
| Nodule | efficientnet_b3 | 0.727912 | 0.715139 | 0.741824 | 0.200771 | 0.016359 | 1623 | 25596 |
| Nodule | ensemble | 0.751048 | 0.738732 | 0.764247 | 0.235558 | 0.012062 | 1623 | 25596 |
| Pneumonia | densenet121 | 0.691821 | 0.669512 | 0.712599 | 0.047851 | 0.001078 | 555 | 25596 |
| Pneumonia | swin_tiny | 0.720649 | 0.699175 | 0.741016 | 0.053243 | 0.002423 | 555 | 25596 |
| Pneumonia | efficientnet_b3 | 0.706029 | 0.685634 | 0.726496 | 0.048127 | 0.003404 | 555 | 25596 |
| Pneumonia | ensemble | 0.723831 | 0.702404 | 0.744473 | 0.053940 | 0.002270 | 555 | 25596 |
| Pneumothorax | densenet121 | 0.844275 | 0.836307 | 0.852438 | 0.406543 | 0.041976 | 2665 | 25596 |
| Pneumothorax | swin_tiny | 0.858396 | 0.850918 | 0.865744 | 0.423075 | 0.047947 | 2665 | 25596 |
| Pneumothorax | efficientnet_b3 | 0.852191 | 0.844232 | 0.860066 | 0.407214 | 0.051877 | 2665 | 25596 |
| Pneumothorax | ensemble | 0.869970 | 0.863152 | 0.876855 | 0.435640 | 0.044621 | 2665 | 25596 |
| Consolidation | densenet121 | 0.741080 | 0.730432 | 0.751658 | 0.161634 | 0.019205 | 1815 | 25596 |
| Consolidation | swin_tiny | 0.756655 | 0.746692 | 0.766732 | 0.173336 | 0.015233 | 1815 | 25596 |
| Consolidation | efficientnet_b3 | 0.736546 | 0.726381 | 0.746449 | 0.156824 | 0.010261 | 1815 | 25596 |
| Consolidation | ensemble | 0.757593 | 0.747730 | 0.767598 | 0.173934 | 0.010345 | 1815 | 25596 |
| Edema | densenet121 | 0.833068 | 0.820875 | 0.844872 | 0.157088 | 0.008312 | 925 | 25596 |
| Edema | swin_tiny | 0.845693 | 0.834334 | 0.856452 | 0.164994 | 0.011352 | 925 | 25596 |
| Edema | efficientnet_b3 | 0.834821 | 0.822709 | 0.846470 | 0.164952 | 0.005395 | 925 | 25596 |
| Edema | ensemble | 0.851141 | 0.840318 | 0.861635 | 0.173518 | 0.006519 | 925 | 25596 |
| Emphysema | densenet121 | 0.887621 | 0.875801 | 0.898353 | 0.381992 | 0.008362 | 1093 | 25596 |
| Emphysema | swin_tiny | 0.899379 | 0.888817 | 0.909109 | 0.390877 | 0.011038 | 1093 | 25596 |
| Emphysema | efficientnet_b3 | 0.890104 | 0.879389 | 0.900487 | 0.359489 | 0.010017 | 1093 | 25596 |
| Emphysema | ensemble | 0.912295 | 0.903139 | 0.920961 | 0.405076 | 0.007739 | 1093 | 25596 |
| Fibrosis | densenet121 | 0.785010 | 0.762971 | 0.806525 | 0.083517 | 0.001478 | 435 | 25596 |
| Fibrosis | swin_tiny | 0.812946 | 0.791594 | 0.832871 | 0.096532 | 0.001178 | 435 | 25596 |
| Fibrosis | efficientnet_b3 | 0.797147 | 0.775825 | 0.818135 | 0.085223 | 0.001320 | 435 | 25596 |
| Fibrosis | ensemble | 0.822048 | 0.802471 | 0.841881 | 0.099899 | 0.001894 | 435 | 25596 |
| Pleural_Thickening | densenet121 | 0.755047 | 0.740503 | 0.767512 | 0.124698 | 0.012260 | 1143 | 25596 |
| Pleural_Thickening | swin_tiny | 0.766523 | 0.752896 | 0.779907 | 0.136960 | 0.007660 | 1143 | 25596 |
| Pleural_Thickening | efficientnet_b3 | 0.742780 | 0.727737 | 0.756151 | 0.120894 | 0.007444 | 1143 | 25596 |
| Pleural_Thickening | ensemble | 0.769883 | 0.755821 | 0.782677 | 0.135585 | 0.007242 | 1143 | 25596 |
| Hernia | densenet121 | 0.772339 | 0.711942 | 0.830072 | 0.152244 | 0.009065 | 86 | 25596 |
| Hernia | swin_tiny | 0.742934 | 0.684329 | 0.798840 | 0.013110 | 0.006712 | 86 | 25596 |
| Hernia | efficientnet_b3 | 0.812437 | 0.767283 | 0.854152 | 0.055471 | 0.008874 | 86 | 25596 |
| Hernia | ensemble | 0.840065 | 0.785501 | 0.886550 | 0.142545 | 0.008217 | 86 | 25596 |

### 4b) Per-finding AUROC and AUPRC on internal vs. external dataset (`tables/internal_vs_external_auroc.txt`)

| target | model | dataset | auroc | ci_low | ci_high | auprc | ece | n_pos | n_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | nih_test | 0.761849 | 0.753423 | 0.769666 | 0.326515 | 0.033131 | 3279 | 25596 |
| Atelectasis | swin_tiny | nih_test | 0.773383 | 0.765138 | 0.780839 | 0.352453 | 0.021883 | 3279 | 25596 |
| Atelectasis | efficientnet_b3 | nih_test | 0.764296 | 0.756159 | 0.771910 | 0.341509 | 0.017874 | 3279 | 25596 |
| Atelectasis | ensemble | nih_test | 0.777938 | 0.769797 | 0.785279 | 0.358142 | 0.011387 | 3279 | 25596 |
| Cardiomegaly | densenet121 | nih_test | 0.876587 | 0.866147 | 0.887001 | 0.327217 | 0.008634 | 1069 | 25596 |
| Cardiomegaly | swin_tiny | nih_test | 0.878665 | 0.868218 | 0.888862 | 0.337100 | 0.013847 | 1069 | 25596 |
| Cardiomegaly | efficientnet_b3 | nih_test | 0.867529 | 0.855915 | 0.879033 | 0.327194 | 0.015312 | 1069 | 25596 |
| Cardiomegaly | ensemble | nih_test | 0.894502 | 0.885586 | 0.903548 | 0.355339 | 0.011109 | 1069 | 25596 |
| Consolidation | densenet121 | nih_test | 0.741080 | 0.730432 | 0.751658 | 0.161634 | 0.019205 | 1815 | 25596 |
| Consolidation | swin_tiny | nih_test | 0.756655 | 0.746692 | 0.766732 | 0.173336 | 0.015233 | 1815 | 25596 |
| Consolidation | efficientnet_b3 | nih_test | 0.736546 | 0.726381 | 0.746449 | 0.156824 | 0.010261 | 1815 | 25596 |
| Consolidation | ensemble | nih_test | 0.757593 | 0.747730 | 0.767598 | 0.173934 | 0.010345 | 1815 | 25596 |
| Infiltration | densenet121 | nih_test | 0.687616 | 0.680146 | 0.695047 | 0.388626 | 0.052413 | 6112 | 25596 |
| Infiltration | swin_tiny | nih_test | 0.701533 | 0.693936 | 0.708543 | 0.403179 | 0.033630 | 6112 | 25596 |
| Infiltration | efficientnet_b3 | nih_test | 0.697694 | 0.690433 | 0.704352 | 0.394630 | 0.050009 | 6112 | 25596 |
| Infiltration | ensemble | nih_test | 0.704680 | 0.697225 | 0.711786 | 0.403450 | 0.033804 | 6112 | 25596 |
| Nodule/Mass | densenet121 | nih_test | 0.750431 | 0.740652 | 0.760029 | 0.349201 | 0.036473 | 3052 | 25596 |
| Nodule/Mass | swin_tiny | nih_test | 0.770412 | 0.761319 | 0.779861 | 0.378046 | 0.040210 | 3052 | 25596 |
| Nodule/Mass | efficientnet_b3 | nih_test | 0.744877 | 0.735083 | 0.754787 | 0.345471 | 0.047915 | 3052 | 25596 |
| Nodule/Mass | ensemble | nih_test | 0.775345 | 0.766297 | 0.784883 | 0.384026 | 0.038032 | 3052 | 25596 |
| Pleural effusion | densenet121 | nih_test | 0.823288 | 0.817164 | 0.829326 | 0.510339 | 0.037681 | 4658 | 25596 |
| Pleural effusion | swin_tiny | nih_test | 0.829174 | 0.823112 | 0.835043 | 0.514786 | 0.032497 | 4658 | 25596 |
| Pleural effusion | efficientnet_b3 | nih_test | 0.823176 | 0.817196 | 0.829324 | 0.514537 | 0.019468 | 4658 | 25596 |
| Pleural effusion | ensemble | nih_test | 0.835159 | 0.829583 | 0.841117 | 0.531858 | 0.017978 | 4658 | 25596 |
| Pleural thickening | densenet121 | nih_test | 0.755047 | 0.740503 | 0.767512 | 0.124698 | 0.012260 | 1143 | 25596 |
| Pleural thickening | swin_tiny | nih_test | 0.766523 | 0.752896 | 0.779907 | 0.136960 | 0.007660 | 1143 | 25596 |
| Pleural thickening | efficientnet_b3 | nih_test | 0.742780 | 0.727737 | 0.756151 | 0.120894 | 0.007444 | 1143 | 25596 |
| Pleural thickening | ensemble | nih_test | 0.769883 | 0.755821 | 0.782677 | 0.135585 | 0.007242 | 1143 | 25596 |
| Pneumothorax | densenet121 | nih_test | 0.844275 | 0.836307 | 0.852438 | 0.406543 | 0.041976 | 2665 | 25596 |
| Pneumothorax | swin_tiny | nih_test | 0.858396 | 0.850918 | 0.865744 | 0.423075 | 0.047947 | 2665 | 25596 |
| Pneumothorax | efficientnet_b3 | nih_test | 0.852191 | 0.844232 | 0.860066 | 0.407214 | 0.051877 | 2665 | 25596 |
| Pneumothorax | ensemble | nih_test | 0.869970 | 0.863152 | 0.876855 | 0.435640 | 0.044621 | 2665 | 25596 |
| Pulmonary fibrosis | densenet121 | nih_test | 0.785010 | 0.762971 | 0.806525 | 0.083517 | 0.001478 | 435 | 25596 |
| Pulmonary fibrosis | swin_tiny | nih_test | 0.812946 | 0.791594 | 0.832871 | 0.096532 | 0.001178 | 435 | 25596 |
| Pulmonary fibrosis | efficientnet_b3 | nih_test | 0.797147 | 0.775825 | 0.818135 | 0.085223 | 0.001320 | 435 | 25596 |
| Pulmonary fibrosis | ensemble | nih_test | 0.822048 | 0.802471 | 0.841881 | 0.099899 | 0.001894 | 435 | 25596 |
| Atelectasis | densenet121 | vinbigdata | 0.790583 | 0.742829 | 0.836653 | 0.011838 | 0.033008 | 62 | 15000 |
| Atelectasis | swin_tiny | vinbigdata | 0.759531 | 0.717564 | 0.798303 | 0.011159 | 0.035384 | 62 | 15000 |
| Atelectasis | efficientnet_b3 | vinbigdata | 0.726082 | 0.680087 | 0.767213 | 0.008041 | 0.048313 | 62 | 15000 |
| Atelectasis | ensemble | vinbigdata | 0.772085 | 0.734056 | 0.810379 | 0.009813 | 0.038902 | 62 | 15000 |
| Cardiomegaly | densenet121 | vinbigdata | 0.905977 | 0.899062 | 0.913352 | 0.640761 | 0.084849 | 1817 | 15000 |
| Cardiomegaly | swin_tiny | vinbigdata | 0.879388 | 0.871800 | 0.887473 | 0.546827 | 0.087948 | 1817 | 15000 |
| Cardiomegaly | efficientnet_b3 | vinbigdata | 0.890092 | 0.881494 | 0.898716 | 0.587066 | 0.094723 | 1817 | 15000 |
| Cardiomegaly | ensemble | vinbigdata | 0.915071 | 0.909012 | 0.921096 | 0.633513 | 0.089174 | 1817 | 15000 |
| Consolidation | densenet121 | vinbigdata | 0.919052 | 0.888282 | 0.945264 | 0.129094 | 0.017227 | 121 | 15000 |
| Consolidation | swin_tiny | vinbigdata | 0.960080 | 0.946808 | 0.970478 | 0.176727 | 0.013743 | 121 | 15000 |
| Consolidation | efficientnet_b3 | vinbigdata | 0.962593 | 0.952107 | 0.971827 | 0.196007 | 0.019541 | 121 | 15000 |
| Consolidation | ensemble | vinbigdata | 0.966985 | 0.956458 | 0.975729 | 0.204744 | 0.018141 | 121 | 15000 |
| Infiltration | densenet121 | vinbigdata | 0.749059 | 0.714876 | 0.779775 | 0.135531 | 0.128837 | 245 | 15000 |
| Infiltration | swin_tiny | vinbigdata | 0.872926 | 0.846463 | 0.897223 | 0.279377 | 0.100137 | 245 | 15000 |
| Infiltration | efficientnet_b3 | vinbigdata | 0.831300 | 0.798558 | 0.860270 | 0.225440 | 0.080145 | 245 | 15000 |
| Infiltration | ensemble | vinbigdata | 0.847376 | 0.818025 | 0.872712 | 0.241296 | 0.103888 | 245 | 15000 |
| Nodule/Mass | densenet121 | vinbigdata | 0.843442 | 0.820327 | 0.865458 | 0.312044 | 0.030346 | 405 | 15000 |
| Nodule/Mass | swin_tiny | vinbigdata | 0.868422 | 0.848482 | 0.887391 | 0.340104 | 0.029807 | 405 | 15000 |
| Nodule/Mass | efficientnet_b3 | vinbigdata | 0.838339 | 0.815913 | 0.860163 | 0.325118 | 0.024431 | 405 | 15000 |
| Nodule/Mass | ensemble | vinbigdata | 0.874932 | 0.855552 | 0.892727 | 0.368553 | 0.028433 | 405 | 15000 |
| Pleural effusion | densenet121 | vinbigdata | 0.947190 | 0.935987 | 0.955934 | 0.675970 | 0.021026 | 634 | 15000 |
| Pleural effusion | swin_tiny | vinbigdata | 0.957048 | 0.948114 | 0.965515 | 0.729736 | 0.022344 | 634 | 15000 |
| Pleural effusion | efficientnet_b3 | vinbigdata | 0.938929 | 0.926472 | 0.949793 | 0.703082 | 0.023141 | 634 | 15000 |
| Pleural effusion | ensemble | vinbigdata | 0.958077 | 0.948705 | 0.966140 | 0.738471 | 0.025112 | 634 | 15000 |
| Pleural thickening | densenet121 | vinbigdata | 0.819625 | 0.805523 | 0.834769 | 0.302075 | 0.035261 | 882 | 15000 |
| Pleural thickening | swin_tiny | vinbigdata | 0.871968 | 0.860116 | 0.883652 | 0.378693 | 0.031775 | 882 | 15000 |
| Pleural thickening | efficientnet_b3 | vinbigdata | 0.874269 | 0.861876 | 0.885292 | 0.387908 | 0.029203 | 882 | 15000 |
| Pleural thickening | ensemble | vinbigdata | 0.882193 | 0.871276 | 0.893727 | 0.399110 | 0.032058 | 882 | 15000 |
| Pneumothorax | densenet121 | vinbigdata | 0.816388 | 0.745256 | 0.882425 | 0.057382 | 0.015118 | 58 | 15000 |
| Pneumothorax | swin_tiny | vinbigdata | 0.888953 | 0.837392 | 0.933982 | 0.083831 | 0.013326 | 58 | 15000 |
| Pneumothorax | efficientnet_b3 | vinbigdata | 0.871520 | 0.822291 | 0.916959 | 0.080574 | 0.015570 | 58 | 15000 |
| Pneumothorax | ensemble | vinbigdata | 0.907936 | 0.869382 | 0.941925 | 0.094536 | 0.014742 | 58 | 15000 |
| Pulmonary fibrosis | densenet121 | vinbigdata | 0.756107 | 0.740102 | 0.771730 | 0.263772 | 0.044684 | 1017 | 15000 |
| Pulmonary fibrosis | swin_tiny | vinbigdata | 0.807084 | 0.792859 | 0.822418 | 0.378145 | 0.044648 | 1017 | 15000 |
| Pulmonary fibrosis | efficientnet_b3 | vinbigdata | 0.809436 | 0.795869 | 0.823441 | 0.343278 | 0.047328 | 1017 | 15000 |
| Pulmonary fibrosis | ensemble | vinbigdata | 0.818306 | 0.805287 | 0.832309 | 0.379885 | 0.045553 | 1017 | 15000 |

**AUROC change per finding (`VinBigData - NIH Test`, computed directly from `tables/internal_vs_external_auroc.txt`):**

| target | model | nih_test_auroc | vinbigdata_auroc | diff_ext_minus_int |
| --- | --- | --- | --- | --- |
| Atelectasis | densenet121 | 0.761849 | 0.790583 | 0.028735 |
| Atelectasis | swin_tiny | 0.773383 | 0.759531 | -0.013851 |
| Atelectasis | efficientnet_b3 | 0.764296 | 0.726082 | -0.038214 |
| Atelectasis | ensemble | 0.777938 | 0.772085 | -0.005853 |
| Cardiomegaly | densenet121 | 0.876587 | 0.905977 | 0.029390 |
| Cardiomegaly | swin_tiny | 0.878665 | 0.879388 | 0.000723 |
| Cardiomegaly | efficientnet_b3 | 0.867529 | 0.890092 | 0.022563 |
| Cardiomegaly | ensemble | 0.894502 | 0.915071 | 0.020569 |
| Consolidation | densenet121 | 0.741080 | 0.919052 | 0.177972 |
| Consolidation | swin_tiny | 0.756655 | 0.960080 | 0.203425 |
| Consolidation | efficientnet_b3 | 0.736546 | 0.962593 | 0.226047 |
| Consolidation | ensemble | 0.757593 | 0.966985 | 0.209392 |
| Infiltration | densenet121 | 0.687616 | 0.749059 | 0.061443 |
| Infiltration | swin_tiny | 0.701533 | 0.872926 | 0.171393 |
| Infiltration | efficientnet_b3 | 0.697694 | 0.831300 | 0.133606 |
| Infiltration | ensemble | 0.704680 | 0.847376 | 0.142696 |
| Nodule/Mass | densenet121 | 0.750431 | 0.843442 | 0.093011 |
| Nodule/Mass | swin_tiny | 0.770412 | 0.868422 | 0.098010 |
| Nodule/Mass | efficientnet_b3 | 0.744877 | 0.838339 | 0.093463 |
| Nodule/Mass | ensemble | 0.775345 | 0.874932 | 0.099587 |
| Pleural effusion | densenet121 | 0.823288 | 0.947190 | 0.123901 |
| Pleural effusion | swin_tiny | 0.829174 | 0.957048 | 0.127874 |
| Pleural effusion | efficientnet_b3 | 0.823176 | 0.938929 | 0.115753 |
| Pleural effusion | ensemble | 0.835159 | 0.958077 | 0.122918 |
| Pleural thickening | densenet121 | 0.755047 | 0.819625 | 0.064578 |
| Pleural thickening | swin_tiny | 0.766523 | 0.871968 | 0.105445 |
| Pleural thickening | efficientnet_b3 | 0.742780 | 0.874269 | 0.131489 |
| Pleural thickening | ensemble | 0.769883 | 0.882193 | 0.112309 |
| Pneumothorax | densenet121 | 0.844275 | 0.816388 | -0.027887 |
| Pneumothorax | swin_tiny | 0.858396 | 0.888953 | 0.030557 |
| Pneumothorax | efficientnet_b3 | 0.852191 | 0.871520 | 0.019330 |
| Pneumothorax | ensemble | 0.869970 | 0.907936 | 0.037966 |
| Pulmonary fibrosis | densenet121 | 0.785010 | 0.756107 | -0.028903 |
| Pulmonary fibrosis | swin_tiny | 0.812946 | 0.807084 | -0.005862 |
| Pulmonary fibrosis | efficientnet_b3 | 0.797147 | 0.809436 | 0.012289 |
| Pulmonary fibrosis | ensemble | 0.822048 | 0.818306 | -0.003742 |

### 4c) `calibration.json` (temperatures, ECE before and after per model)

NOT RUN (`results/calibration.json` is not present locally; note `tables/nih_test_14labels.txt` and `tables/internal_vs_external_auroc.txt` were generated after calibration on Kaggle, so calibrated post-evaluation metrics appear in 4a/4b, while `calibration.json` itself is absent locally).

### 4d) Youden thresholds per finding

NOT RUN (`results/calibration.json` is not present locally).

### 4e) Explanation methods (localisation hit rate, IoU, seconds per image, number of images used)

- Grad-CAM++: NOT RUN
- HiResCAM: NOT RUN
- LayerCAM: NOT RUN
- LIME: NOT RUN
- SHAP: NOT RUN

### 4f) The four reliability signals (definitions from `src/signals/signals.py` & summary stats)

**Summary stats (`results/signals/signals_A.csv.gz` / `results/tables/agreement_summary.csv`):** NOT RUN

**Signal computation functions (`src/signals/signals.py`):**
```python
def _rankdata_average_torch(x: torch.Tensor) -> torch.Tensor:
    """Compute exact average-tie ranks along the last dimension on CPU or GPU."""
    n = x.shape[-1]
    order_asc = torch.argsort(x, dim=-1, stable=True)
    ranks_asc = torch.empty_like(x, dtype=torch.float32)
    grid = torch.arange(n, device=x.device, dtype=torch.float32).expand_as(x)
    ranks_asc.scatter_(-1, order_asc, grid)

    x_rev = torch.flip(x, dims=[-1])
    order_rev = torch.argsort(x_rev, dim=-1, stable=True)
    ranks_rev_flipped = torch.empty_like(x, dtype=torch.float32)
    ranks_rev_flipped.scatter_(-1, order_rev, grid)
    ranks_desc_tie = torch.flip(ranks_rev_flipped, dims=[-1])

    return 0.5 * (ranks_asc + ranks_desc_tie)


def spearman_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Vectorized Spearman correlation along the last dim for shape (..., P)."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}.")
    a_f = a.float()
    b_f = b.float()
    ra = _rankdata_average_torch(a_f)
    rb = _rankdata_average_torch(b_f)

    ra_c = ra - ra.mean(dim=-1, keepdim=True)
    rb_c = rb - rb.mean(dim=-1, keepdim=True)

    num = (ra_c * rb_c).sum(dim=-1)
    denom = torch.sqrt((ra_c * ra_c).sum(dim=-1) * (rb_c * rb_c).sum(dim=-1))
    out = torch.where(
        denom > 1e-12,
        num / denom.clamp(min=1e-12),
        torch.full_like(denom, float("nan")),
    )
    return torch.clamp(out, -1.0, 1.0)


def localisation_score(cam_map: np.ndarray | torch.Tensor, mask: np.ndarray | torch.Tensor) -> float:
    """Compute sum(cam * R) / sum(cam) for a 2D map and binary thoracic mask R."""
    m = torch.as_tensor(cam_map, dtype=torch.float32)
    r = torch.as_tensor(mask, dtype=torch.float32)
    total = float(m.sum().item())
    if total <= 1e-12:
        return 0.0
    inside = float((m * r).sum().item())
    return float(max(0.0, min(1.0, inside / total)))


def discriminativeness_score(
    target_map: np.ndarray | torch.Tensor,
    other_maps: list[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
) -> float:
    """Compute 1 - max_{g != T} Spearman(m_gc(T), m_gc(g))."""
    t_flat = torch.as_tensor(target_map, dtype=torch.float32).reshape(1, -1)
    if isinstance(other_maps, (list, tuple)):
        others = torch.stack(
            [torch.as_tensor(o, dtype=torch.float32).reshape(-1) for o in other_maps], dim=0
        )
    else:
        others = torch.as_tensor(other_maps, dtype=torch.float32).reshape(len(other_maps), -1)

    t_rep = t_flat.expand_as(others)
    rhos = spearman_torch(t_rep, others)
    valid = rhos[~torch.isnan(rhos)]
    if valid.numel() == 0:
        return float("nan")
    return float(1.0 - valid.max().item())


@torch.no_grad()
def predict_thoracic_masks(
    images_uint8: np.ndarray,
    seg_model: Any,
    batch_size: int = 32,
    out_size: int = 224,
) -> np.ndarray:
    """Return binary (N, 224, 224) thoracic masks (Left Lung OR Right Lung OR Heart)."""
    device = next(seg_model.parameters()).device
    target_indices = [seg_model.targets.index(name) for name in THORACIC_TARGETS]
    n_imgs = len(images_uint8)
    masks = np.zeros((n_imgs, out_size, out_size), dtype=np.float32)

    for start in range(0, n_imgs, batch_size):
        batch_u8 = images_uint8[start : start + batch_size].astype(np.float32)
        x_xrv = ((batch_u8 / 255.0) * 2.0 - 1.0) * 1024.0
        xb = torch.from_numpy(x_xrv).unsqueeze(1).to(device)
        logits = seg_model(xb)
        probs = torch.sigmoid(logits[:, target_indices, :, :])
        combined = (probs > 0.5).any(dim=1, keepdim=True).float()
        resized = F.interpolate(combined, size=(out_size, out_size), mode="nearest")
        masks[start : start + batch_size] = resized.squeeze(1).cpu().numpy()
    return masks


def compute_signals_for_batch(
    model: torch.nn.Module,
    images_uint8: np.ndarray,
    image_ids: list[str],
    npy_rows: list[int],
    thoracic_masks: np.ndarray,
    probs_14: np.ndarray | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Compute stability, agreement, localisation, and discriminativeness for all 9 targets."""
    device = next(model.parameters()).device
    model.eval()
    n_imgs = len(images_uint8)
    target_names = list(SHARED_TARGETS.keys())

    x_norm = normalize_uint8_batch(images_uint8, device=device)

    if probs_14 is None:
        probs_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, n_imgs, batch_size):
                probs_chunks.append(torch.sigmoid(model(x_norm[s : s + batch_size])).cpu().numpy())
        probs_14 = np.concatenate(probs_chunks, axis=0)

    cam_idx_map = resolve_shared_target_cam_indices(probs_14)

    noise_02 = torch.empty_like(x_norm)
    noise_05 = torch.empty_like(x_norm)
    for i, row_id in enumerate(npy_rows):
        gen = torch.Generator(device="cpu").manual_seed(42 + int(row_id))
        n1 = torch.randn(x_norm.shape[1:], generator=gen, dtype=torch.float32) * 0.02
        n2 = torch.randn(x_norm.shape[1:], generator=gen, dtype=torch.float32) * 0.05
        noise_02[i] = n1.to(device)
        noise_05[i] = n2.to(device)

    x_p1 = x_norm + noise_02
    x_p2 = x_norm + noise_05
    x_p3 = x_norm * 1.05

    exp_gc = CamExplainer(model, method="gradcampp")
    exp_hr = CamExplainer(model, method="hirescam")
    exp_lc = CamExplainer(model, method="layercam")

    def _run_cam_batched(explainer: CamExplainer, x_in: torch.Tensor, cls_list: list[int]) -> np.ndarray:
        parts: list[np.ndarray] = []
        for s in range(0, n_imgs, batch_size):
            parts.append(explainer(x_in[s : s + batch_size], cls_list[s : s + batch_size]))
        return np.concatenate(parts, axis=0)

    maps_gc: dict[str, torch.Tensor] = {}
    maps_hr: dict[str, torch.Tensor] = {}
    maps_lc: dict[str, torch.Tensor] = {}
    maps_p1: dict[str, torch.Tensor] = {}
    maps_p2: dict[str, torch.Tensor] = {}
    maps_p3: dict[str, torch.Tensor] = {}

    for target in target_names:
        cls_list = cam_idx_map[target]
        maps_gc[target] = torch.from_numpy(_run_cam_batched(exp_gc, x_norm, cls_list)).to(device).reshape(n_imgs, -1)
        maps_hr[target] = torch.from_numpy(_run_cam_batched(exp_hr, x_norm, cls_list)).to(device).reshape(n_imgs, -1)
        maps_lc[target] = torch.from_numpy(_run_cam_batched(exp_lc, x_norm, cls_list)).to(device).reshape(n_imgs, -1)
        maps_p1[target] = torch.from_numpy(_run_cam_batched(exp_gc, x_p1, cls_list)).to(device).reshape(n_imgs, -1)
        maps_p2[target] = torch.from_numpy(_run_cam_batched(exp_gc, x_p2, cls_list)).to(device).reshape(n_imgs, -1)
        maps_p3[target] = torch.from_numpy(_run_cam_batched(exp_gc, x_p3, cls_list)).to(device).reshape(n_imgs, -1)

    masks_flat = torch.from_numpy(thoracic_masks.astype(np.float32)).to(device).reshape(n_imgs, -1)

    rows: list[dict[str, Any]] = []
    for target in target_names:
        mgc = maps_gc[target]
        mhr = maps_hr[target]
        mlc = maps_lc[target]

        s1 = spearman_torch(mgc, maps_p1[target])
        s2 = spearman_torch(mgc, maps_p2[target])
        s3 = spearman_torch(mgc, maps_p3[target])
        stability = torch.nanmean(torch.stack([s1, s2, s3], dim=1), dim=1)

        a12 = spearman_torch(mgc, mhr)
        a13 = spearman_torch(mgc, mlc)
        a23 = spearman_torch(mhr, mlc)
        agreement = torch.nanmean(torch.stack([a12, a13, a23], dim=1), dim=1)

        mgc_sum = mgc.sum(dim=1)
        loc = torch.where(
            mgc_sum > 1e-12,
            (mgc * masks_flat).sum(dim=1) / mgc_sum.clamp(min=1e-12),
            torch.zeros_like(mgc_sum),
        )
        loc = torch.clamp(loc, 0.0, 1.0)

        other_corrs = [
            spearman_torch(mgc, maps_gc[other]) for other in target_names if other != target
        ]
        other_stack = torch.stack(other_corrs, dim=1)
        all_nan = torch.isnan(other_stack).all(dim=1)
        safe_stack = torch.where(
            torch.isnan(other_stack),
            torch.full_like(other_stack, float("-inf")),
            other_stack,
        )
        max_other = safe_stack.max(dim=1).values
        disc = torch.where(all_nan, torch.full_like(max_other, float("nan")), 1.0 - max_other)

        stab_np = stability.cpu().numpy()
        agr_np = agreement.cpu().numpy()
        loc_np = loc.cpu().numpy()
        disc_np = disc.cpu().numpy()

        for i in range(n_imgs):
            rows.append(
                {
                    "image_id": image_ids[i],
                    "target": target,
                    "stability": float(stab_np[i]),
                    "agreement": float(agr_np[i]),
                    "localisation": float(loc_np[i]),
                    "discriminativeness": float(disc_np[i]),
                }
            )

    return pd.DataFrame(
        rows,
        columns=["image_id", "target", "stability", "agreement", "localisation", "discriminativeness"],
    )
```

### 4g) Error detector

NOT RUN (`src/analysis/error_detection.py` and `results/tables/error_detection_*.csv` do not exist in the repository).

### 4h) Runtime benchmark table

NOT RUN (`scripts/benchmark_runtime.py` and `results/tables/runtime.csv` do not exist in the repository).

## 5. FIGURES

NOT RUN (`results/figures/` does not exist in the repository; `results/` contains only `.gitkeep`).

## 6. CODE

### Data loading

#### `src/data/build_nih_index.py` (main functions; > 150 lines)
```python
def encode_finding_labels(finding_series: pd.Series) -> pd.DataFrame:
    """Convert pipe-separated 'Finding Labels' strings into 14 0/1 columns."""
    label_to_idx = {label: i for i, label in enumerate(NIH_LABELS)}
    matrix = np.zeros((len(finding_series), len(NIH_LABELS)), dtype=np.int64)

    for row_idx, raw_value in enumerate(finding_series.fillna("").astype(str)):
        tokens = [tok.strip() for tok in raw_value.split("|") if tok.strip()]
        if not tokens or tokens == ["No Finding"]:
            continue
        for tok in tokens:
            if tok == "No Finding":
                continue
            if tok not in label_to_idx:
                raise ValueError(f"Unknown NIH finding label '{tok}' in row {row_idx}.")
            matrix[row_idx, label_to_idx[tok]] = 1

    return pd.DataFrame(matrix, columns=list(NIH_LABELS), index=finding_series.index)


def assign_patient_splits(
    df: pd.DataFrame,
    train_val_ids: Iterable[str],
    test_ids: Iterable[str],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
    image_col: str = "image_id",
    patient_col: str = "patient_id",
) -> pd.Series:
    """Assign 'train', 'val', or 'test' at the patient level and verify no leakage.

    Test images are exactly those in ``test_ids``. Patients in ``train_val_ids``
    are split 90/10 (by unique patient_id, deterministically with ``seed``)
    into ``train`` and ``val`` so all images of a patient share one split.
    Raises ``ValueError`` if any ``patient_id`` appears in more than one split.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    train_val_set = set(train_val_ids)
    test_set = set(test_ids)
    image_overlap = train_val_set & test_set
    if image_overlap:
        raise ValueError(
            f"{len(image_overlap)} image(s) appear in both train_val_list and test_list."
        )

    img_series = df[image_col].astype(str)
    is_test = img_series.isin(test_set)
    is_train_val = img_series.isin(train_val_set)

    unassigned = ~(is_test | is_train_val)
    if unassigned.any():
        examples = img_series[unassigned].head(5).tolist()
        raise ValueError(
            f"{int(unassigned.sum())} image(s) in label CSV are in neither "
            f"train_val_list nor test_list. Examples: {examples}"
        )

    test_patients = set(df.loc[is_test, patient_col].tolist())
    train_val_patients_all = set(df.loc[is_train_val, patient_col].tolist())
    cross_split_patients = test_patients & train_val_patients_all
    if cross_split_patients:
        raise ValueError(
            f"Patient leakage detected between train_val and test: "
            f"{len(cross_split_patients)} patient(s) appear in both."
        )

    unique_tv_patients = sorted(train_val_patients_all)
    if len(unique_tv_patients) < 2:
        raise ValueError(
            f"Need at least 2 unique train_val patients to split, got {len(unique_tv_patients)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = np.array(unique_tv_patients, dtype=object)
    rng.shuffle(shuffled)

    n_val = max(1, min(len(unique_tv_patients) - 1, int(round(len(unique_tv_patients) * val_fraction))))
    val_patients = set(shuffled[:n_val].tolist())
    train_patients = set(shuffled[n_val:].tolist())

    splits = pd.Series(index=df.index, dtype="object")
    splits.loc[is_test] = "test"
    splits.loc[is_train_val & df[patient_col].isin(val_patients)] = "val"
    splits.loc[is_train_val & df[patient_col].isin(train_patients)] = "train"

    if splits.isna().any():
        raise ValueError("Some rows could not be assigned a split.")

    validate_no_patient_overlap(df[patient_col], splits)
    return splits


def build_nih_index_df(
    entry_df: pd.DataFrame,
    train_val_ids: Iterable[str],
    test_ids: Iterable[str],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Construct the complete nih_index DataFrame from raw Data_Entry_2017 table."""
    required_cols = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required_cols - set(entry_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in NIH CSV: {sorted(missing)}")

    base = pd.DataFrame(
        {
            "image_id": entry_df["Image Index"].astype(str),
            "patient_id": entry_df["Patient ID"],
        },
        index=entry_df.index,
    )
    base["split"] = assign_patient_splits(
        base,
        train_val_ids=train_val_ids,
        test_ids=test_ids,
        val_fraction=val_fraction,
        seed=seed,
    )
    label_df = encode_finding_labels(entry_df["Finding Labels"])
    out = pd.concat([base, label_df], axis=1).reset_index(drop=True)
    out["npy_row"] = np.arange(len(out), dtype=np.int64)

    ordered_cols = ["image_id", "patient_id", "split", *NIH_LABELS, "npy_row"]
    return out[ordered_cols]


def build_nih_index(
    nih_raw: str | Path,
    work_dir: str | Path,
    seed: int = DEFAULT_SEED,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> Path:
    """Load NIH CSV + split lists, build nih_index.csv in work_dir, and print summary."""
    nih_dir = Path(nih_raw)
    csv_path = nih_dir / "Data_Entry_2017.csv"
    train_val_path = nih_dir / "train_val_list.txt"
    test_path = nih_dir / "test_list.txt"

    entry_df = pd.read_csv(csv_path)
    train_val_ids = read_split_list(train_val_path)
    test_ids = read_split_list(test_path)

    index_df = build_nih_index_df(
        entry_df,
        train_val_ids=train_val_ids,
        test_ids=test_ids,
        val_fraction=val_fraction,
        seed=seed,
    )

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nih_index.csv"
    index_df.to_csv(out_path, index=False)

    print(f"Wrote {out_path}")
    print(summarize_nih_index(index_df))
    return out_path
```

#### `src/data/resize_to_npy.py` (main functions; > 150 lines)
```python
def scale_box_to_224(
    box: tuple[float, float, float, float] | list[float],
    orig_width: float,
    orig_height: float,
    target_size: int = IMG_SIZE,
) -> list[float]:
    """Scale [x1, y1, x2, y2] from original pixel coordinates into target_size x target_size."""
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError(
            f"Original image width and height must be positive, got ({orig_width}, {orig_height})."
        )
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")

    x1, y1, x2, y2 = [float(v) for v in box]
    sx = float(target_size) / float(orig_width)
    sy = float(target_size) / float(orig_height)

    nx1 = max(0.0, min(float(target_size), x1 * sx))
    ny1 = max(0.0, min(float(target_size), y1 * sy))
    nx2 = max(0.0, min(float(target_size), x2 * sx))
    ny2 = max(0.0, min(float(target_size), y2 * sy))

    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1

    return [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)]


def run_nih_mode(
    nih_raw: str | Path,
    work_dir: str | Path,
    img_size: int = IMG_SIZE,
    workers: int = DEFAULT_WORKERS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Path:
    """Resize NIH images listed in work_dir/nih_index.csv into work_dir/nih_224.npy."""
    work_path = Path(work_dir)
    index_path = work_path / "nih_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(
            f"nih_index.csv not found at {index_path}. Run src.data.build_nih_index first."
        )

    index_df = pd.read_csv(index_path).sort_values("npy_row").reset_index(drop=True)
    file_map = _index_image_files(nih_raw)
    tasks = _resolve_tasks_or_raise(
        image_ids=index_df["image_id"].astype(str).tolist(),
        npy_rows=index_df["npy_row"].astype(int).tolist(),
        file_map=file_map,
        img_size=img_size,
        source_desc=str(nih_raw),
    )

    out_npy = work_path / "nih_224.npy"
    write_resized_memmap(
        tasks,
        out_npy_path=out_npy,
        img_size=img_size,
        workers=workers,
        chunk_size=chunk_size,
    )
    print(f"Wrote {out_npy} with shape ({len(tasks)}, {img_size}, {img_size}) uint8.")
    return out_npy


def build_vin_index_and_boxes(
    train_df: pd.DataFrame,
    orig_sizes: dict[str, tuple[float, float]],
    target_size: int = IMG_SIZE,
) -> tuple[pd.DataFrame, dict[str, dict[str, list[list[float]]]]]:
    """Build vin_index DataFrame (>=2 distinct rad_ids per target) and scaled boxes."""
    required = {"image_id", "class_name", "rad_id"}
    missing_cols = required - set(train_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in VinBigData train.csv: {sorted(missing_cols)}")

    target_names = list(SHARED_TARGETS.keys())
    vin_class_to_target = {
        str(spec["vin_class"]): target_name for target_name, spec in SHARED_TARGETS.items()
    }

    df = train_df.copy()
    df["image_id"] = df["image_id"].astype(str)
    df["class_name"] = df["class_name"].astype(str).str.strip()
    df["rad_id"] = df["rad_id"].astype(str).str.strip()

    image_ids = sorted(df["image_id"].unique().tolist())
    img_to_row = {img_id: idx for idx, img_id in enumerate(image_ids)}

    label_matrix = np.zeros((len(image_ids), len(target_names)), dtype=np.int64)
    target_to_col = {name: idx for idx, name in enumerate(target_names)}

    relevant = df[df["class_name"].isin(vin_class_to_target.keys())].copy()
    relevant["target"] = relevant["class_name"].map(vin_class_to_target)

    if not relevant.empty:
        rad_counts = (
            relevant.groupby(["image_id", "target"])["rad_id"]
            .nunique()
            .reset_index(name="n_rads")
        )
        positives = rad_counts[rad_counts["n_rads"] >= 2]
        for row in positives.itertuples(index=False):
            label_matrix[img_to_row[row.image_id], target_to_col[row.target]] = 1

    index_df = pd.DataFrame(
        {
            "image_id": image_ids,
            "npy_row": np.arange(len(image_ids), dtype=np.int64),
        }
    )
    for idx, target_name in enumerate(target_names):
        index_df[target_name] = label_matrix[:, idx]

    boxes: dict[str, dict[str, list[list[float]]]] = {}
    has_box_cols = {"x_min", "y_min", "x_max", "y_max"}.issubset(relevant.columns)
    if has_box_cols and not relevant.empty:
        box_rows = relevant.dropna(subset=["x_min", "y_min", "x_max", "y_max"])
        for row in box_rows.itertuples(index=False):
            img_id = row.image_id
            if img_id not in orig_sizes:
                raise ValueError(f"Original image size missing for '{img_id}'.")
            orig_w, orig_h = orig_sizes[img_id]
            scaled = scale_box_to_224(
                (row.x_min, row.y_min, row.x_max, row.y_max),
                orig_width=orig_w,
                orig_height=orig_h,
                target_size=target_size,
            )
            boxes.setdefault(img_id, {}).setdefault(row.target, []).append(scaled)

    return index_df, boxes


def run_vin_mode(
    vin_raw: str | Path,
    work_dir: str | Path,
    vin_train_csv: str | Path | None = None,
    vin_meta_csv: str | Path | None = None,
    img_size: int = IMG_SIZE,
    workers: int = DEFAULT_WORKERS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[Path, Path, Path]:
    """Build vin_index.csv, vin_224.npy, and vin_boxes_224.json in work_dir."""
    vin_dir = Path(vin_raw)
    work_path = Path(work_dir)

    train_csv_path = Path(vin_train_csv) if vin_train_csv else _find_vin_file(vin_dir, ["train.csv"])
    if train_csv_path is None or not train_csv_path.is_file():
        raise FileNotFoundError(
            f"VinBigData train.csv not found under {vin_dir}. "
            "Pass --vin-train-csv explicitly if train.csv is in another folder."
        )

    meta_csv_path = (
        Path(vin_meta_csv)
        if vin_meta_csv
        else _find_vin_file(vin_dir, ["train_meta.csv", "meta.csv", "train_metadata.csv"])
    )
    if meta_csv_path is None or not meta_csv_path.is_file():
        print(
            "STOP: Original image width/height metadata file was not found under "
            f"{vin_dir}. vin_boxes_224.json was NOT written."
        )
        raise SystemExit(1)

    train_df = pd.read_csv(train_csv_path)
    meta_df = pd.read_csv(meta_csv_path)
    image_ids = sorted(train_df["image_id"].astype(str).unique().tolist())

    try:
        orig_sizes = _extract_orig_sizes(meta_df, image_ids=image_ids, train_df=train_df)
    except ValueError as exc:
        print(
            f"STOP: Original image sizes unavailable or invalid ({exc}). "
            "vin_boxes_224.json was NOT written."
        )
        raise SystemExit(1) from exc

    index_df, boxes = build_vin_index_and_boxes(
        train_df, orig_sizes=orig_sizes, target_size=img_size
    )

    file_map = _index_image_files(vin_dir, prefer_subdir="train")
    tasks = _resolve_tasks_or_raise(
        image_ids=index_df["image_id"].astype(str).tolist(),
        npy_rows=index_df["npy_row"].astype(int).tolist(),
        file_map=file_map,
        img_size=img_size,
        source_desc=str(vin_dir),
    )

    work_path.mkdir(parents=True, exist_ok=True)
    index_path = work_path / "vin_index.csv"
    npy_path = work_path / "vin_224.npy"
    boxes_path = work_path / "vin_boxes_224.json"

    write_resized_memmap(
        tasks,
        out_npy_path=npy_path,
        img_size=img_size,
        workers=workers,
        chunk_size=chunk_size,
    )
    index_df.to_csv(index_path, index=False)
    boxes_path.write_text(json.dumps(boxes), encoding="utf-8")

    print(f"Wrote {index_path} ({len(index_df)} images)")
    print(f"Wrote {npy_path} with shape ({len(index_df)}, {img_size}, {img_size}) uint8.")
    print(f"Wrote {boxes_path} ({len(boxes)} images with boxes).")
    print("\nPositive counts per SHARED_TARGET (>= 2 distinct radiologists):")
    for target in SHARED_TARGETS:
        n_pos = int(index_df[target].sum())
        n_box_imgs = sum(1 for img_boxes in boxes.values() if target in img_boxes)
        print(f"  {target}: positives={n_pos}, images_with_boxes={n_box_imgs}")

    return index_path, npy_path, boxes_path
```

#### `src/data/dataset.py` (main functions/class; > 150 lines)
```python
def resolve_nih_data_paths(paths: dict[str, str]) -> tuple[Path, Path]:
    """Resolve nih_224.npy and nih_index.csv paths from configs/paths.yaml profile."""
    nih_224_cfg = Path(paths["nih_224"])
    work_dir = Path(paths["work_dir"])

    if nih_224_cfg.suffix == ".npy":
        npy_path = nih_224_cfg
    elif (nih_224_cfg / "nih_224.npy").is_file():
        npy_path = nih_224_cfg / "nih_224.npy"
    else:
        npy_path = work_dir / "nih_224.npy"

    if paths.get("nih_index"):
        index_path = Path(paths["nih_index"])
    elif (npy_path.parent / "nih_index.csv").is_file():
        index_path = npy_path.parent / "nih_index.csv"
    else:
        index_path = work_dir / "nih_index.csv"

    return npy_path, index_path


def build_nih_transform(split: str, img_size: int = 224) -> Callable[[np.ndarray], torch.Tensor]:
    """Build deterministic or training transform for a (H, W) uint8 grayscale array."""
    if split == "train":
        pil_aug = T.Compose(
            [
                T.RandomResizedCrop(
                    img_size,
                    scale=(0.8, 1.0),
                    ratio=(0.95, 1.05),
                ),
                T.RandomRotation(10),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.ToTensor(),
            ]
        )

        def _train_transform(img_hw: np.ndarray) -> torch.Tensor:
            pil_img = Image.fromarray(img_hw, mode="L")
            t1 = pil_aug(pil_img)
            return _repeat_to_3_and_normalize(t1)

        return _train_transform

    def _eval_transform(img_hw: np.ndarray) -> torch.Tensor:
        arr = np.array(img_hw, dtype=np.float32, copy=True) / 255.0
        t1 = torch.from_numpy(arr).unsqueeze(0)
        return _repeat_to_3_and_normalize(t1)

    return _eval_transform


class NIHMemmapDataset(Dataset):
    """Dataset reading 224x224 grayscale images from a .npy memmap via nih_index.csv."""

    def __init__(
        self,
        npy_path: str | Path,
        index_df: pd.DataFrame,
        split: str,
        img_size: int = 224,
        train_fraction: float = 1.0,
        seed: int = 42,
        max_samples: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")

        sub = index_df[index_df["split"] == split].copy().reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No rows found for split='{split}' in nih_index.csv.")

        if split == "train" and train_fraction < 1.0:
            if not (0.0 < train_fraction <= 1.0):
                raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}.")
            n_keep = max(1, int(round(len(sub) * train_fraction)))
            rng = np.random.default_rng(seed)
            chosen = np.sort(rng.choice(len(sub), size=n_keep, replace=False))
            sub = sub.iloc[chosen].reset_index(drop=True)

        if max_samples is not None and max_samples < len(sub):
            rng = np.random.default_rng(seed)
            chosen = np.sort(rng.choice(len(sub), size=max_samples, replace=False))
            sub = sub.iloc[chosen].reset_index(drop=True)

        self.npy_path = str(npy_path)
        self.split = split
        self.img_size = int(img_size)
        self.image_ids = sub["image_id"].astype(str).tolist()
        self.npy_rows = sub["npy_row"].astype(np.int64).to_numpy()
        self.labels = sub[list(NIH_LABELS)].to_numpy(dtype=np.float32)
        self.transform = build_nih_transform(split=split, img_size=self.img_size)
        self._mmap: np.ndarray | None = None

    def _get_mmap(self) -> np.ndarray:
        if self._mmap is None:
            self._mmap = np.load(self.npy_path, mmap_mode="r")
        return self._mmap

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state

    def __len__(self) -> int:
        return len(self.npy_rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = self._get_mmap()
        img_hw = arr[int(self.npy_rows[idx])]
        x = self.transform(img_hw)
        y = torch.from_numpy(self.labels[idx].copy())
        return x, y
```

### Training

#### `src/models/factory.py` (full code; <= 150 lines)
```python
"""Model factory wrapping timm.create_model for Project 60 classifiers.

How to run:
    python -m src.models.factory --timm-name densenet121 --no-pretrained
"""

from __future__ import annotations

import argparse

import timm
import torch
import torch.nn as nn

from src.constants import NIH_LABELS


def create_model(
    timm_name: str,
    num_classes: int = len(NIH_LABELS),
    pretrained: bool = True,
) -> nn.Module:
    """Create a multi-label classifier using timm.create_model."""
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a timm model and verify forward shape.")
    parser.add_argument("--timm-name", type=str, required=True, help="timm backbone name.")
    parser.add_argument("--num-classes", type=int, default=len(NIH_LABELS), help="Number of logits.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable downloading pretrained weights.",
    )
    args = parser.parse_args()

    model = create_model(
        timm_name=args.timm_name,
        num_classes=args.num_classes,
        pretrained=not args.no_pretrained,
    )
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 224, 224))
    print(f"Model '{args.timm_name}' output shape: {tuple(out.shape)}")


if __name__ == "__main__":
    main()
```

#### `src/train/trainer.py` (main functions; > 150 lines)
```python
def smoothed_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Compute BCEWithLogitsLoss with target = t*(1 - eps) + eps/2."""
    smoothed = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    return nn.functional.binary_cross_entropy_with_logits(logits, smoothed)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup for warmup_steps, then cosine decay down to min_lr."""
    min_factor = min(1.0, float(min_lr) / float(base_lr)) if base_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        s = step + 1
        if warmup_steps > 0 and s <= warmup_steps:
            return float(s) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(s - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    device: torch.device,
    label_smoothing: float,
    amp_enabled: bool,
    grad_clip: float = 1.0,
) -> float:
    """Run one training epoch and return mean sample-weighted training loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with _autocast_ctx(amp_enabled):
            logits = model(x)
            loss = smoothed_bce_with_logits(logits, y, label_smoothing=label_smoothing)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_smoothing: float,
    amp_enabled: bool,
) -> tuple[float, float]:
    """Evaluate model on val loader and return (val_loss, val_mean_auroc)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for x, y in tqdm(loader, desc="Val", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with _autocast_ctx(amp_enabled):
            logits = model(x)
            loss = smoothed_bce_with_logits(logits, y, label_smoothing=label_smoothing)

        probs = torch.sigmoid(logits.float())
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_targets.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_probs, axis=0)
    mean_auroc = compute_mean_auroc(y_true, y_score)
    return total_loss / max(1, total_samples), mean_auroc


def fit_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    test_image_ids: list[str],
    cfg: dict[str, Any],
    device: torch.device,
    effective_run_name: str,
    full_train_size: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train with auto-resume + early stopping, then predict NIH test logits from best.pt."""
    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt_dir = results_dir / "checkpoints" / effective_run_name
    log_dir = results_dir / "logs" / effective_run_name
    preds_dir = results_dir / "preds"

    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    metrics_csv = log_dir / "metrics.csv"

    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    epochs = 1 if smoke else int(cfg["epochs"])
    warmup_steps = int(cfg.get("warmup_steps", 300))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    patience = int(cfg.get("patience", 2))

    amp_enabled = device.type == "cuda"
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        base_lr=lr,
        min_lr=1e-6,
    )
    scaler = _make_grad_scaler(enabled=amp_enabled)

    start_epoch = 1
    best_metric = float("-inf")
    epochs_without_improvement = 0

    if last_ckpt_path.is_file() and not smoke:
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", float("-inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        print(
            f"Resumed from {last_ckpt_path} at epoch {start_epoch} "
            f"(best_val_mean_auroc={best_metric:.4f})."
        )

    for epoch in range(start_epoch, epochs + 1):
        if epochs_without_improvement >= patience:
            print(f"Early stopping already reached (patience={patience}).")
            break

        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            label_smoothing=label_smoothing,
            amp_enabled=amp_enabled,
            grad_clip=1.0,
        )
        val_loss, val_mean_auroc = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            label_smoothing=label_smoothing,
            amp_enabled=amp_enabled,
        )
        epoch_seconds = time.perf_counter() - t0

        improved = (not math.isnan(val_mean_auroc)) and (val_mean_auroc > best_metric)
        if improved:
            best_metric = val_mean_auroc
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_metric": best_metric,
            "epochs_without_improvement": epochs_without_improvement,
            "config": cfg,
        }
        if improved or not best_ckpt_path.is_file():
            _save_checkpoint_atomic(ckpt_payload, best_ckpt_path)
        _save_checkpoint_atomic(ckpt_payload, last_ckpt_path)

        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_mean_auroc": f"{val_mean_auroc:.6f}" if not math.isnan(val_mean_auroc) else "nan",
            "epoch_seconds": f"{epoch_seconds:.2f}",
        }
        _append_metrics_row(metrics_csv, row)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | val_mean_auroc={val_mean_auroc:.6f} | "
            f"epoch_seconds={epoch_seconds:.2f}"
        )

        if smoke and full_train_size is not None and len(train_loader.dataset) > 0:
            est_full_sec = epoch_seconds * (float(full_train_size) / float(len(train_loader.dataset)))
            print(
                f"SMOKE TIMING: {epoch_seconds:.2f}s for {len(train_loader.dataset)} train images; "
                f"estimated full epoch ({full_train_size} train images) = {est_full_sec:.2f}s "
                f"({est_full_sec / 60.0:.2f} min)"
            )

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    logits = predict_logits(model, test_loader, device=device, amp_enabled=amp_enabled)
    preds_dir.mkdir(parents=True, exist_ok=True)
    logits_path = preds_dir / f"{effective_run_name}_nih_test_logits.npy"
    ids_path = preds_dir / "nih_test_ids.csv"
    np.save(logits_path, logits)
    pd.DataFrame({"image_id": test_image_ids}).to_csv(ids_path, index=False)

    print(f"Saved test logits {logits.shape} to {logits_path}")
    print(f"Saved test image IDs ({len(test_image_ids)}) to {ids_path}")

    return {
        "best_metric": best_metric,
        "best_ckpt_path": str(best_ckpt_path),
        "last_ckpt_path": str(last_ckpt_path),
        "metrics_csv": str(metrics_csv),
        "logits_path": str(logits_path),
        "ids_path": str(ids_path),
    }
```

#### `src/train/train.py` (main functions; > 150 lines)
```python
def run_training(
    cfg: dict[str, Any],
    smoke: bool = False,
    pretrained: bool = True,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Build datasets, loaders, model, and execute fit_and_evaluate."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg["batch_size"])
    train_fraction = float(cfg.get("train_fraction", 1.0))
    run_name = str(cfg["run_name"])
    # Keep --smoke outputs separate so smoke benchmarking never blocks real checkpoint resume.
    effective_run_name = f"{run_name}_smoke" if smoke else run_name

    npy_path, index_path = resolve_nih_data_paths(cfg["paths"])
    index_df = pd.read_csv(index_path)

    full_train_count = int((index_df["split"] == "train").sum())
    if train_fraction < 1.0:
        full_train_count = max(1, int(round(full_train_count * train_fraction)))

    train_ds = NIHMemmapDataset(
        npy_path=npy_path,
        index_df=index_df,
        split="train",
        img_size=img_size,
        train_fraction=train_fraction,
        seed=seed,
        max_samples=SMOKE_TRAIN_LIMIT if smoke else None,
    )
    val_ds = NIHMemmapDataset(
        npy_path=npy_path,
        index_df=index_df,
        split="val",
        img_size=img_size,
        seed=seed,
        max_samples=SMOKE_VAL_LIMIT if smoke else None,
    )
    test_ds = NIHMemmapDataset(
        npy_path=npy_path,
        index_df=index_df,
        split="test",
        img_size=img_size,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        timm_name=str(cfg["timm_name"]),
        num_classes=len(NIH_LABELS),
        pretrained=pretrained,
    )

    print(
        f"Training '{effective_run_name}' ({cfg['timm_name']}) on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, smoke={smoke}"
    )

    return fit_and_evaluate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        test_image_ids=test_ds.image_ids,
        cfg=cfg,
        device=device,
        effective_run_name=effective_run_name,
        full_train_size=full_train_count,
        smoke=smoke,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Project 60 NIH classifier.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to model YAML config (e.g., configs/densenet121.yaml).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional paths.yaml profile override (defaults to P60_PROFILE or 'local').",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 1 epoch on 2000 train / 500 val images and print estimated full epoch time.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights (useful for offline CPU tests).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    run_training(cfg=cfg, smoke=args.smoke, pretrained=not args.no_pretrained)
```

### Calibration

#### `src/eval/calibrate.py` (main functions; > 150 lines)
```python
def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by minimizing pooled BCE over all 14 labels via LBFGS."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.float32)
    log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(torch.clamp(log_t, -4.0, 4.0))
        loss = F.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(torch.exp(torch.clamp(log_t.detach(), -4.0, 4.0)).item())
    return temp_val


def optimal_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose threshold maximizing Youden's J = sensitivity + specificity - 1."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_prob).ravel()
    if len(np.unique(yt)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(yt, yp)
    j = tpr - fpr
    finite_mask = np.isfinite(thresholds)
    if not np.any(finite_mask):
        return 0.5
    valid_indices = np.flatnonzero(finite_mask)
    best_rel = int(np.argmax(j[valid_indices]))
    return float(np.clip(thresholds[valid_indices[best_rel]], 0.0, 1.0))


def calibrate_models(
    val_logits_by_run: dict[str, np.ndarray],
    val_labels_14: np.ndarray,
    runs: tuple[str, ...] | list[str] = DEFAULT_RUNS,
) -> dict[str, Any]:
    """Fit temperatures, calibrate probs, compute ensemble thresholds and validation ECEs."""
    temperatures: dict[str, float] = {}
    val_ece: dict[str, Any] = {}
    calibrated_shared_probs: list[np.ndarray] = []

    for run in runs:
        logits = val_logits_by_run[run]
        probs_before = sigmoid_np(logits)
        ece_before, ece_before_per_label = _mean_ece_14(val_labels_14, probs_before)

        temp = fit_temperature(logits, val_labels_14)
        temperatures[run] = temp

        probs_after = sigmoid_np(logits / temp)
        ece_after, ece_after_per_label = _mean_ece_14(val_labels_14, probs_after)

        val_ece[run] = {
            "before": ece_before,
            "after": ece_after,
            "per_label_before": ece_before_per_label,
            "per_label_after": ece_after_per_label,
        }
        calibrated_shared_probs.append(nih_probs_to_shared(probs_after))

    ens_shared_probs = np.mean(np.stack(calibrated_shared_probs, axis=0), axis=0)
    shared_labels = nih_labels_to_shared(val_labels_14)

    thresholds: dict[str, float] = {}
    ens_ece_per_target: dict[str, float] = {}
    for col_idx, target in enumerate(SHARED_TARGETS.keys()):
        thresholds[target] = optimal_youden_threshold(
            shared_labels[:, col_idx], ens_shared_probs[:, col_idx]
        )
        ens_ece_per_target[target] = expected_calibration_error(
            shared_labels[:, col_idx], ens_shared_probs[:, col_idx]
        )

    val_ece["ensemble_shared"] = {
        "mean_ece": float(np.mean(list(ens_ece_per_target.values()))),
        "per_target": ens_ece_per_target,
    }

    return {
        "runs": list(runs),
        "temperatures": temperatures,
        "thresholds": thresholds,
        "val_ece": val_ece,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling on NIH validation and Youden-J thresholds."
    )
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    npy_path, index_path = resolve_nih_data_paths(paths)
    index_df = pd.read_csv(index_path)
    val_df = index_df[index_df["split"] == "val"].reset_index(drop=True)
    val_labels_14 = val_df[list(NIH_LABELS)].to_numpy(dtype=np.float32)

    val_logits_by_run: dict[str, np.ndarray] = {}
    for run in args.runs:
        val_logits_by_run[run] = _load_or_predict_val_logits(
            run=run,
            npy_path=npy_path,
            index_path=index_path,
            results_dir=results_dir,
            expected_len=len(val_df),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    calib = calibrate_models(val_logits_by_run, val_labels_14, runs=args.runs)
    out_path = results_dir / "calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    print(f"Saved {out_path}\n")
    print(f"{'Model':<18} {'Temp T':>10} {'ECE Before':>12} {'ECE After':>12}")
    print("-" * 56)
    for run in args.runs:
        ece_info = calib["val_ece"][run]
        print(
            f"{run:<18} {calib['temperatures'][run]:>10.4f} "
            f"{ece_info['before']:>12.5f} {ece_info['after']:>12.5f}"
        )

    print(f"\n{'Shared Target':<22} {'Threshold (Youden J)':>22}")
    print("-" * 46)
    for target, thr in calib["thresholds"].items():
        print(f"{target:<22} {thr:>22.4f}")
```

#### `src/eval/predict.py` (main functions; > 150 lines)
```python
def nih_probs_to_shared(probs_14: np.ndarray) -> np.ndarray:
    """Convert (N, 14) NIH probabilities into (N, 9) SHARED_TARGETS probabilities.

    For Nodule/Mass, takes max(prob_Nodule, prob_Mass) per SPEC.md.
    """
    if probs_14.ndim != 2 or probs_14.shape[1] != len(NIH_LABELS):
        raise ValueError(f"Expected shape (N, 14), got {probs_14.shape}.")
    nih_idx = {name: i for i, name in enumerate(NIH_LABELS)}
    cols: list[np.ndarray] = []
    for _, spec in SHARED_TARGETS.items():
        idxs = [nih_idx[lbl] for lbl in spec["nih_labels"]]
        if len(idxs) == 1:
            cols.append(probs_14[:, idxs[0]])
        else:
            cols.append(np.max(probs_14[:, idxs], axis=1))
    return np.stack(cols, axis=1)


def load_model_from_checkpoint(
    model_run: str,
    results_dir: str | Path | None = None,
    ckpt_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a trained Project 60 model from results/checkpoints/<run_name>/best.pt."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path is not None:
        resolved_ckpt = Path(ckpt_path)
    else:
        base_results = Path(results_dir) if results_dir is not None else Path(load_paths()["results_dir"])
        resolved_ckpt = base_results / "checkpoints" / model_run / "best.pt"

    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resolved_ckpt}")

    ckpt = torch.load(resolved_ckpt, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    timm_name = cfg.get("timm_name")
    if not timm_name and model_run in DEFAULT_RUN_CONFIGS:
        timm_name = load_yaml(DEFAULT_RUN_CONFIGS[model_run])["timm_name"]
    if not timm_name:
        timm_name = model_run

    model = create_model(timm_name=str(timm_name), num_classes=len(NIH_LABELS), pretrained=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_logits(
    model_run: str,
    npy_path: str | Path,
    index_csv: str | Path,
    split: str | None = None,
    batch_size: int = 128,
    results_dir: str | Path | None = None,
    ckpt_path: str | Path | None = None,
    num_workers: int = 2,
) -> np.ndarray:
    """Load best.pt from results/checkpoints/<run_name>/ and return logits (N, 14)."""
    index_df = pd.read_csv(index_csv)
    if split is not None:
        if "split" not in index_df.columns:
            raise ValueError(f"split='{split}' requested, but 'split' column missing in {index_csv}.")
        index_df = index_df[index_df["split"] == split].copy().reset_index(drop=True)
    if index_df.empty:
        raise ValueError(f"No rows selected from {index_csv} (split={split}).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    model, _ = load_model_from_checkpoint(
        model_run=model_run,
        results_dir=results_dir,
        ckpt_path=ckpt_path,
        device=device,
    )

    ds = MemmapImageEvalDataset(npy_path=npy_path, index_df=index_df)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=amp_enabled,
    )

    chunks: list[np.ndarray] = []
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with _autocast_ctx(amp_enabled):
            logits = model(xb)
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)
```

### Ensemble & Evaluation

#### `src/eval/metrics.py` (main functions; > 150 lines)
```python
def per_label_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Compute AUROC per label column; returns np.nan when a column has a single class."""
    yt = _ensure_2d(y_true)
    yp = _ensure_2d(y_prob)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}.")

    scores = np.full(yt.shape[1], np.nan, dtype=np.float64)
    for col in range(yt.shape[1]):
        if len(np.unique(yt[:, col])) < 2:
            continue
        scores[col] = float(roc_auc_score(yt[:, col], yp[:, col]))
    return scores


def mean_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute macro mean AUROC across labels with both positive and negative samples."""
    scores = per_label_auroc(y_true, y_prob)
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return float("nan")
    return float(np.mean(valid))


def per_label_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Compute AUPRC per label column; returns np.nan when a column has a single class."""
    yt = _ensure_2d(y_true)
    yp = _ensure_2d(y_prob)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}.")

    scores = np.full(yt.shape[1], np.nan, dtype=np.float64)
    for col in range(yt.shape[1]):
        if len(np.unique(yt[:, col])) < 2:
            continue
        scores[col] = float(average_precision_score(yt[:, col], yp[:, col]))
    return scores


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute binary Expected Calibration Error (ECE) for one label."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}.")
    if len(yt) == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    yp_clipped = np.clip(yp, 0.0, 1.0)
    bin_ids = np.minimum((yp_clipped * n_bins).astype(np.int64), n_bins - 1)
    n_total = float(len(yt))
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp_clipped[mask]))
        ece += (count / n_total) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n: int = 1000,
    seed: int = 42,
    groups: np.ndarray | list | None = None,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute (ci_low, ci_high) via bootstrap resampling over images (or groups)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob)
    n_rows = len(yt)
    if n_rows != len(yp):
        raise ValueError(f"Length mismatch: y_true={n_rows}, y_prob={len(yp)}.")
    if n_rows == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    replicates: list[float] = []

    if groups is None:
        for _ in range(n):
            idx = rng.integers(0, n_rows, size=n_rows)
            val = float(metric_fn(yt[idx], yp[idx]))
            if not np.isnan(val):
                replicates.append(val)
    else:
        grp_arr = np.asarray(groups)
        if len(grp_arr) != n_rows:
            raise ValueError(f"groups length {len(grp_arr)} != {n_rows}.")
        unique_groups, inverse = np.unique(grp_arr, return_inverse=True)
        group_indices = [np.flatnonzero(inverse == g) for g in range(len(unique_groups))]
        n_groups = len(unique_groups)
        for _ in range(n):
            drawn = rng.integers(0, n_groups, size=n_groups)
            idx = np.concatenate([group_indices[g] for g in drawn])
            val = float(metric_fn(yt[idx], yp[idx]))
            if not np.isnan(val):
                replicates.append(val)

    if not replicates:
        return float("nan"), float("nan")

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(replicates, [low_q, high_q])
    return float(ci_low), float(ci_high)
```

#### `src/eval/evaluate_all.py` (main functions; > 150 lines)
```python
def evaluate_datasets(
    nih_test_logits_by_run: dict[str, np.ndarray],
    nih_test_labels_14: np.ndarray,
    nih_test_ids: list[str],
    vin_logits_by_run: dict[str, np.ndarray],
    vin_labels_shared: np.ndarray,
    vin_ids: list[str],
    temperatures: dict[str, float],
    runs: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute all internal and external tables and long-format prediction DataFrames."""
    nih_probs_14_by_run = {
        r: sigmoid_np(nih_test_logits_by_run[r] / float(temperatures[r])) for r in runs
    }
    vin_probs_14_by_run = {
        r: sigmoid_np(vin_logits_by_run[r] / float(temperatures[r])) for r in runs
    }

    nih_ens_14 = np.mean(np.stack([nih_probs_14_by_run[r] for r in runs], axis=0), axis=0)
    nih_shared_by_run = {r: nih_probs_to_shared(nih_probs_14_by_run[r]) for r in runs}
    vin_shared_by_run = {r: nih_probs_to_shared(vin_probs_14_by_run[r]) for r in runs}

    nih_ens_shared = np.mean(np.stack([nih_shared_by_run[r] for r in runs], axis=0), axis=0)
    vin_ens_shared = np.mean(np.stack([vin_shared_by_run[r] for r in runs], axis=0), axis=0)

    nih_shared_labels = nih_labels_to_shared(nih_test_labels_14)

    rows_14: list[dict[str, Any]] = []
    model_14_map = {**nih_probs_14_by_run, "ensemble": nih_ens_14}
    for col_idx, lbl in enumerate(NIH_LABELS):
        for model_name, probs in model_14_map.items():
            stats = _evaluate_binary_column(
                nih_test_labels_14[:, col_idx], probs[:, col_idx], n_boot=n_boot, seed=seed
            )
            rows_14.append({"label": lbl, "model": model_name, **stats})
    df_14 = pd.DataFrame(rows_14)

    rows_shared: list[dict[str, Any]] = []
    target_names = list(SHARED_TARGETS.keys())
    for ds_name, labels_mat, probs_map in (
        ("nih_test", nih_shared_labels, {**nih_shared_by_run, "ensemble": nih_ens_shared}),
        ("vinbigdata", vin_labels_shared, {**vin_shared_by_run, "ensemble": vin_ens_shared}),
    ):
        for col_idx, target in enumerate(target_names):
            for model_name, probs in probs_map.items():
                stats = _evaluate_binary_column(
                    labels_mat[:, col_idx], probs[:, col_idx], n_boot=n_boot, seed=seed
                )
                rows_shared.append(
                    {"target": target, "model": model_name, "dataset": ds_name, **stats}
                )
    df_shared = pd.DataFrame(
        rows_shared,
        columns=[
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
        ],
    )

    nih_long = _build_long_predictions(
        nih_test_ids, nih_shared_labels, nih_shared_by_run, nih_ens_shared, runs
    )
    vin_long = _build_long_predictions(
        vin_ids, vin_labels_shared, vin_shared_by_run, vin_ens_shared, runs
    )
    return df_shared, df_14, vin_long, nih_long


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate calibrated models and ensemble on NIH test and VinBigData."
    )
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    calib_path = results_dir / "calibration.json"
    if not calib_path.is_file():
        raise FileNotFoundError(
            f"Missing {calib_path}. Run `python -m src.eval.calibrate` first."
        )
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    runs: list[str] = list(calib.get("runs", DEFAULT_RUNS))
    temperatures: dict[str, float] = calib["temperatures"]

    nih_npy, nih_idx_path = resolve_nih_data_paths(paths)
    vin_npy, vin_idx_path = resolve_vin_data_paths(paths)

    nih_df = pd.read_csv(nih_idx_path)
    nih_test_df = nih_df[nih_df["split"] == "test"].reset_index(drop=True)
    nih_test_labels_14 = nih_test_df[list(NIH_LABELS)].to_numpy(dtype=np.float32)
    nih_test_ids = nih_test_df["image_id"].astype(str).tolist()

    vin_df = pd.read_csv(vin_idx_path)
    vin_labels_shared = vin_df[list(SHARED_TARGETS.keys())].to_numpy(dtype=np.int64)
    vin_ids = vin_df["image_id"].astype(str).tolist()

    preds_dir = results_dir / "preds"
    nih_logits_by_run: dict[str, np.ndarray] = {}
    vin_logits_by_run: dict[str, np.ndarray] = {}

    for run in runs:
        nih_logits_by_run[run] = _load_or_predict_split_logits(
            run=run,
            cache_path=preds_dir / f"{run}_nih_test_logits.npy",
            npy_path=nih_npy,
            index_path=nih_idx_path,
            split="test",
            expected_len=len(nih_test_df),
            results_dir=results_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        vin_logits_by_run[run] = _load_or_predict_split_logits(
            run=run,
            cache_path=preds_dir / f"{run}_vin_logits.npy",
            npy_path=vin_npy,
            index_path=vin_idx_path,
            split=None,
            expected_len=len(vin_df),
            results_dir=results_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    df_shared, df_14, vin_long, nih_long = evaluate_datasets(
        nih_test_logits_by_run=nih_logits_by_run,
        nih_test_labels_14=nih_test_labels_14,
        nih_test_ids=nih_test_ids,
        vin_logits_by_run=vin_logits_by_run,
        vin_labels_shared=vin_labels_shared,
        vin_ids=vin_ids,
        temperatures=temperatures,
        runs=runs,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    shared_csv = tables_dir / "internal_vs_external_auroc.csv"
    nih14_csv = tables_dir / "nih_test_14labels.csv"
    ext_preds_csv = preds_dir / "external_predictions.csv.gz"
    nih_preds_csv = preds_dir / "nih_test_predictions.csv.gz"

    df_shared.to_csv(shared_csv, index=False)
    df_14.to_csv(nih14_csv, index=False)
    vin_long.to_csv(ext_preds_csv, index=False, compression="gzip")
    nih_long.to_csv(nih_preds_csv, index=False, compression="gzip")

    print(f"Saved {shared_csv}")
    print(f"Saved {nih14_csv}")
    print(f"Saved {ext_preds_csv}")
    print(f"Saved {nih_preds_csv}\n")

    ens = df_shared[df_shared["model"] == "ensemble"]
    nih_map = ens[ens["dataset"] == "nih_test"].set_index("target")["auroc"].to_dict()
    vin_map = ens[ens["dataset"] == "vinbigdata"].set_index("target")["auroc"].to_dict()

    print(f"{'Target':<22} {'NIH Test':>10} {'VinBigData':>12} {'Diff (Ext-Int)':>16}")
    print("-" * 64)
    for target in SHARED_TARGETS:
        a_nih = nih_map.get(target, float("nan"))
        a_vin = vin_map.get(target, float("nan"))
        diff = a_vin - a_nih
        print(f"{target:<22} {a_nih:>10.4f} {a_vin:>12.4f} {diff:>+16.4f}")
```

### Explanations

#### `src/xai/cam.py` (main functions/class; > 150 lines)
```python
def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """Convert timm Swin output tokens (B, H, W, C) or (B, L, C) to (B, C, H, W)."""
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2)
    if tensor.ndim == 3:
        b, n_tokens, c = tensor.shape
        side = int(math.isqrt(n_tokens))
        if side * side != n_tokens:
            raise ValueError(f"Cannot reshape {n_tokens} tokens into a square feature map.")
        return tensor.reshape(b, side, side, c).permute(0, 3, 1, 2)
    raise ValueError(f"Expected 3D or 4D Swin tensor, got shape {tuple(tensor.shape)}.")


def resolve_cam_target_and_reshape(model: nn.Module):
    """Select the target layer and optional reshape_transform for a model."""
    # timm DenseNet-121: features.norm5 is the final 7x7 conv feature map before global_pool.
    features = getattr(model, "features", None)
    if features is not None and hasattr(features, "norm5"):
        return [features.norm5], None

    # timm Swin-T: model.norm is the final LayerNorm of the last stage.
    if hasattr(model, "layers") and hasattr(model, "norm"):
        return [model.norm], swin_reshape_transform

    # Generic fallback (for timm EfficientNet or small test ConvNets): last Conv2d.
    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return [last_conv], None

    raise ValueError("Could not automatically determine target layer for CAM.")


class CamExplainer:
    """Unified wrapper around pytorch-grad-cam for GradCAM++, HiResCAM, and LayerCAM."""

    def __init__(
        self,
        model: nn.Module,
        method: str = "gradcampp",
        target_layers: list[nn.Module] | None = None,
        reshape_transform=None,
    ) -> None:
        key = method.lower()
        if key not in CAM_METHODS:
            raise ValueError(f"Unknown CAM method '{method}'. Expected one of {sorted(CAM_METHODS)}.")

        self.model = model
        self.model.eval()
        self.method = key
        if target_layers is None:
            resolved_layers, resolved_reshape = resolve_cam_target_and_reshape(model)
            self.target_layers = resolved_layers
            self.reshape_transform = (
                reshape_transform if reshape_transform is not None else resolved_reshape
            )
        else:
            self.target_layers = target_layers
            self.reshape_transform = reshape_transform

        cam_cls = CAM_METHODS[key]
        self._cam = cam_cls(
            model=self.model,
            target_layers=self.target_layers,
            reshape_transform=self.reshape_transform,
        )

    def __call__(
        self,
        images_batch: torch.Tensor,
        class_indices: int | Sequence[int] | np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Compute min-max scaled (B, H, W) float32 CAMs for one class or per-image classes."""
        device = next(self.model.parameters()).device
        xb = images_batch.to(device)
        batch_size = xb.shape[0]

        if isinstance(class_indices, (int, np.integer)):
            targets = [ClassifierOutputTarget(int(class_indices)) for _ in range(batch_size)]
        else:
            idx_list = [int(c) for c in class_indices]
            if len(idx_list) != batch_size:
                raise ValueError(
                    f"Length of class_indices ({len(idx_list)}) must match batch size ({batch_size}). "
                    "Use explain_classes() for multiple classes per image."
                )
            targets = [ClassifierOutputTarget(c) for c in idx_list]

        raw_maps = self._cam(input_tensor=xb, targets=targets)
        return _minmax_scale_batch(raw_maps)

    def explain_classes(
        self,
        images_batch: torch.Tensor,
        class_indices: Sequence[int],
    ) -> dict[int, np.ndarray]:
        """Compute (B, H, W) CAMs for several class indices on the same image batch."""
        return {int(c): self(images_batch, int(c)) for c in class_indices}


def sanity_check_randomisation(
    model: nn.Module,
    images: torch.Tensor,
    class_idx: int | Sequence[int],
    method: str = "gradcampp",
    seed: int = 123,
) -> float:
    """Re-initialise final classifier layer and return mean Spearman vs original maps."""
    orig_explainer = CamExplainer(model, method=method)
    orig_maps = orig_explainer(images, class_idx)

    rand_model = copy.deepcopy(model)
    rand_model.eval()
    _reinit_final_classifier(rand_model, seed=seed)
    rand_explainer = CamExplainer(rand_model, method=method)
    rand_maps = rand_explainer(images, class_idx)

    corrs: list[float] = []
    for i in range(orig_maps.shape[0]):
        a = orig_maps[i].ravel()
        b = rand_maps[i].ravel()
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        rho = float(spearmanr(a, b).statistic)
        if not np.isnan(rho):
            corrs.append(rho)
    return float(np.mean(corrs)) if corrs else float("nan")
```

#### `scripts/make_overlay_figure.py` (full code; <= 150 lines)
```python
"""Save results/figures/overlays.png with 6 Grad-CAM++ overlays for top predicted targets.

How to run:
    python scripts/make_overlay_figure.py
    P60_PROFILE=kaggle python scripts/make_overlay_figure.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.calibrate import sigmoid_np  # noqa: E402
from src.eval.predict import (  # noqa: E402
    load_model_from_checkpoint,
    nih_probs_to_shared,
    resolve_vin_data_paths,
)
from src.signals.signals import normalize_uint8_batch, resolve_shared_target_cam_indices  # noqa: E402
from src.xai.cam import CamExplainer  # noqa: E402


def render_overlay_grid(
    images_uint8: np.ndarray,
    cam_maps: np.ndarray,
    titles: list[str],
    out_path: Path,
) -> Path:
    """Plot up to 6 grayscale images with jet CAM overlays and save to out_path."""
    n = len(images_uint8)
    cols = 3
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < n:
            ax.imshow(images_uint8[idx], cmap="gray", vmin=0, vmax=255)
            ax.imshow(cam_maps[idx], cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
            ax.set_title(titles[idx], fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create results/figures/overlays.png for 6 images.")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--n-images", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    results_dir = Path(paths["results_dir"])
    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    vin_df = pd.read_csv(vin_idx_path)

    subset_a_path = results_dir / "subsets" / "A.csv"
    if subset_a_path.is_file():
        sub_ids = pd.read_csv(subset_a_path)["image_id"].astype(str).tolist()
        pool_df = vin_df[vin_df["image_id"].isin(sub_ids)].reset_index(drop=True)
    else:
        pool_df = vin_df

    ext_preds_path = results_dir / "preds" / "external_predictions.csv.gz"
    ens_top_map: dict[str, tuple[str, float]] = {}
    if ext_preds_path.is_file():
        preds_df = pd.read_csv(ext_preds_path)
        idx_max = preds_df.groupby("image_id")["ens_prob"].idxmax()
        top_df = preds_df.loc[idx_max]
        for row in top_df.itertuples(index=False):
            ens_top_map[str(row.image_id)] = (str(row.target), float(row.ens_prob))

    rng = np.random.default_rng(args.seed)
    n_pick = min(args.n_images, len(pool_df))
    pos_cols = [c for c in SHARED_TARGETS if c in pool_df.columns]
    if pos_cols:
        has_pos = pool_df[pos_cols].sum(axis=1) > 0
        pos_pool = pool_df[has_pos]
        if len(pos_pool) >= n_pick:
            pool_df = pos_pool.reset_index(drop=True)

    chosen = np.sort(rng.choice(len(pool_df), size=n_pick, replace=False))
    picked_df = pool_df.iloc[chosen].reset_index(drop=True)

    vin_arr = np.load(vin_npy_path, mmap_mode="r")
    imgs_u8 = np.array(vin_arr[picked_df["npy_row"].astype(int).to_numpy()], copy=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint("densenet121", results_dir=results_dir, device=device)
    x_norm = normalize_uint8_batch(imgs_u8, device=device)
    with torch.no_grad():
        logits = model(x_norm).cpu().numpy()

    calib_path = results_dir / "calibration.json"
    temp = 1.0
    if calib_path.is_file():
        temp = float(json.loads(calib_path.read_text(encoding="utf-8"))["temperatures"].get("densenet121", 1.0))

    probs_14 = sigmoid_np(logits / temp)
    probs_9 = nih_probs_to_shared(probs_14)
    target_names = list(SHARED_TARGETS.keys())
    cam_idx_map = resolve_shared_target_cam_indices(probs_14)

    class_indices: list[int] = []
    titles: list[str] = []
    for i, img_id in enumerate(picked_df["image_id"].astype(str).tolist()):
        if img_id in ens_top_map:
            top_target, prob = ens_top_map[img_id]
        else:
            best_t_idx = int(np.argmax(probs_9[i]))
            top_target = target_names[best_t_idx]
            prob = float(probs_9[i, best_t_idx])
        class_indices.append(cam_idx_map[top_target][i])
        titles.append(f"{img_id[:10]}...\n{top_target} (p={prob:.2f})")

    explainer = CamExplainer(model, method="gradcampp")
    cam_maps = explainer(x_norm, class_indices)

    out_path = Path(args.output) if args.output else results_dir / "figures" / "overlays.png"
    render_overlay_grid(imgs_u8, cam_maps, titles, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
```

#### LIME & SHAP (`src/xai/lime_shap.py`, `src/xai/run_lime_shap.py`)
NOT RUN (not implemented in repository).

### Signals

#### `src/analysis/make_subsets.py` (full code; <= 150 lines)
```python
"""Build stratified-minimum analysis subset A (default 3,000) and subset B (300) from vin_index.csv.

Selects up to 100 positive images per SHARED_TARGET (where available), fills the
remaining slots up to --size-a (default 3,000) at random with seed 42, shuffles A deterministically
so subset B (the first 300 rows of A) is representative across targets and
negatives, and writes results/subsets/A.csv and results/subsets/B.csv.

How to run:
    python -m src.analysis.make_subsets
    P60_PROFILE=kaggle python -m src.analysis.make_subsets
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.predict import resolve_vin_data_paths  # noqa: E402

DEFAULT_N_A = 3000
DEFAULT_N_B = 300
DEFAULT_MIN_POS = 100
DEFAULT_SEED = 42


def build_subsets(
    vin_df: pd.DataFrame,
    n_a: int = DEFAULT_N_A,
    n_b: int = DEFAULT_N_B,
    min_pos_per_target: int = DEFAULT_MIN_POS,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (subset_a_ids_df, subset_b_ids_df, subset_a_full_df)."""
    df = vin_df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n_target_a = min(n_a, len(df))

    selected_indices: list[int] = []
    selected_set: set[int] = set()

    target_names = [t for t in SHARED_TARGETS.keys() if t in df.columns]
    # Process rarest targets first so scarce positives are secured first.
    target_names_sorted = sorted(target_names, key=lambda t: int(df[t].sum()))

    for target in target_names_sorted:
        already_pos = sum(int(df.loc[idx, target]) == 1 for idx in selected_indices)
        needed = min_pos_per_target - already_pos
        if needed <= 0:
            continue
        candidates = [
            int(idx)
            for idx in np.flatnonzero(df[target].to_numpy() == 1)
            if int(idx) not in selected_set
        ]
        if not candidates:
            continue
        take = min(needed, len(candidates), max(0, n_target_a - len(selected_indices)))
        if take <= 0:
            break
        chosen = rng.choice(candidates, size=take, replace=False)
        for idx in chosen.tolist():
            selected_indices.append(int(idx))
            selected_set.add(int(idx))

    remaining_needed = n_target_a - len(selected_indices)
    if remaining_needed > 0:
        pool = np.array([i for i in range(len(df)) if i not in selected_set], dtype=np.int64)
        take = min(remaining_needed, len(pool))
        if take > 0:
            chosen = rng.choice(pool, size=take, replace=False)
            selected_indices.extend(int(i) for i in chosen.tolist())

    # Shuffle A deterministically so the first n_b rows (subset B) are representative of A.
    perm = rng.permutation(len(selected_indices))
    ordered_indices = [selected_indices[int(p)] for p in perm]

    subset_a_full = df.iloc[ordered_indices].reset_index(drop=True)
    subset_a = subset_a_full[["image_id"]].copy()
    subset_b = subset_a.iloc[: min(n_b, len(subset_a))].reset_index(drop=True)
    return subset_a, subset_b, subset_a_full


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build analysis subset A (default 3,000) and subset B (300) from vin_index.csv."
    )
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--size-a", type=int, default=DEFAULT_N_A)
    parser.add_argument("--n-b", type=int, default=DEFAULT_N_B)
    parser.add_argument("--min-pos", type=int, default=DEFAULT_MIN_POS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    _, vin_idx_path = resolve_vin_data_paths(paths)
    vin_df = pd.read_csv(vin_idx_path)

    subset_a, subset_b, subset_a_full = build_subsets(
        vin_df,
        n_a=args.size_a,
        n_b=args.n_b,
        min_pos_per_target=args.min_pos,
        seed=args.seed,
    )

    subsets_dir = Path(paths["results_dir"]) / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    a_path = subsets_dir / "A.csv"
    b_path = subsets_dir / "B.csv"
    subset_a.to_csv(a_path, index=False)
    subset_b.to_csv(b_path, index=False)

    print(f"Saved {a_path} ({len(subset_a)} images) and {b_path} ({len(subset_b)} images).")
    print("\nPositive counts per target in subset A:")
    for target in SHARED_TARGETS:
        if target in subset_a_full.columns:
            print(f"  {target}: {int(subset_a_full[target].sum())}")


if __name__ == "__main__":
    main()
```

#### `src/signals/signals.py` (main functions; > 150 lines)
(See Section 4f above for `spearman_torch`, `localisation_score`, `discriminativeness_score`, `predict_thoracic_masks`, and `compute_signals_for_batch`.)

#### `src/signals/run_signals.py` (main functions; > 150 lines)
```python
def run_signals_pipeline(
    model_key: str = "densenet",
    limit: int | None = None,
    sanity: bool = False,
    chunk_size: int = 250,
    batch_size: int = 32,
    profile: str | None = None,
) -> Path | None:
    """Execute signal computation (or sanity check) on subset A."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    subset_a_path = results_dir / "subsets" / "A.csv"
    if not subset_a_path.is_file():
        raise FileNotFoundError(
            f"Missing {subset_a_path}. Run `python -m src.analysis.make_subsets` first."
        )

    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    subset_df = pd.read_csv(subset_a_path)
    vin_df = pd.read_csv(vin_idx_path)

    merged = subset_df[["image_id"]].merge(
        vin_df[["image_id", "npy_row"]], on="image_id", how="left", validate="one_to_one"
    )
    if merged["npy_row"].isna().any():
        missing = merged.loc[merged["npy_row"].isna(), "image_id"].head(5).tolist()
        raise ValueError(f"Subset A image_ids missing from vin_index.csv: {missing}")

    if limit is not None and limit < len(merged):
        merged = merged.iloc[:limit].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = MODEL_FLAG_TO_RUN[model_key]
    model, _ = load_model_from_checkpoint(run_name, results_dir=results_dir, device=device)

    vin_arr = np.load(vin_npy_path, mmap_mode="r")

    if sanity:
        n_san = min(50, len(merged))
        rows = merged["npy_row"].iloc[:n_san].astype(int).to_numpy()
        imgs_u8 = np.array(vin_arr[rows], copy=True)
        x_norm = normalize_uint8_batch(imgs_u8, device=device)
        with torch.no_grad():
            probs = torch.sigmoid(model(x_norm)).cpu().numpy()
        top_classes = np.argmax(probs, axis=1).tolist()
        mean_rho = sanity_check_randomisation(model, x_norm, top_classes, method="gradcampp")
        print(
            f"Randomisation sanity check ({run_name}, N={n_san}): "
            f"mean Spearman correlation = {mean_rho:.4f}"
        )
        return None

    seg_model = load_thoracic_segmenter(device=device)

    signals_dir = results_dir / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    chunk_prefix = "chunk_" if model_key == "densenet" else f"chunk_{model_key}_"
    n_targets = len(SHARED_TARGETS)

    chunk_paths: list[Path] = []
    n_total = len(merged)
    for chunk_idx, start in enumerate(range(0, n_total, chunk_size)):
        sub = merged.iloc[start : start + chunk_size].reset_index(drop=True)
        chunk_file = signals_dir / f"{chunk_prefix}{chunk_idx:03d}.csv.gz"
        expected_rows = len(sub) * n_targets

        if chunk_file.is_file():
            existing = pd.read_csv(chunk_file)
            if len(existing) == expected_rows and list(existing["image_id"].iloc[::n_targets]) == sub["image_id"].tolist():
                print(f"Skipping existing complete chunk {chunk_file.name} ({len(sub)} images)")
                chunk_paths.append(chunk_file)
                continue

        rows_np = sub["npy_row"].astype(int).to_numpy()
        imgs_u8 = np.array(vin_arr[rows_np], copy=True)
        masks = predict_thoracic_masks(imgs_u8, seg_model=seg_model, batch_size=batch_size)
        chunk_df = compute_signals_for_batch(
            model=model,
            images_uint8=imgs_u8,
            image_ids=sub["image_id"].astype(str).tolist(),
            npy_rows=rows_np.tolist(),
            thoracic_masks=masks,
            batch_size=batch_size,
        )
        tmp_file = chunk_file.with_suffix(".csv.gz.tmp")
        chunk_df.to_csv(tmp_file, index=False, compression="gzip")
        tmp_file.replace(chunk_file)
        chunk_paths.append(chunk_file)
        print(f"Saved {chunk_file.name} ({len(chunk_df)} rows)")

    all_chunks = [pd.read_csv(p) for p in chunk_paths]
    merged_df = pd.concat(all_chunks, ignore_index=True)
    out_name = "signals_A.csv.gz" if model_key == "densenet" else f"signals_A_{model_key}.csv.gz"
    out_path = signals_dir / out_name
    merged_df.to_csv(out_path, index=False, compression="gzip")
    print(f"Merged {len(merged_df)} rows into {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute explanation reliability signals on subset A.")
    parser.add_argument("--model", type=str, choices=["densenet", "swin"], default="densenet")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N images.")
    parser.add_argument(
        "--sanity",
        action="store_true",
        help="Run weight-randomisation sanity check on 50 images and print mean Spearman.",
    )
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_signals_pipeline(
        model_key=args.model,
        limit=args.limit,
        sanity=args.sanity,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        profile=args.profile,
    )
```

### Error detector

NOT RUN (not implemented in repository).

### Demo

NOT RUN (not implemented in repository).

## 7. PROBLEMS

1. **Kaggle input nesting and dataset classification tie (`scripts/inspect_data.py`):** Kaggle mounted datasets under `/kaggle/input/datasets/<owner>/<dataset>/...` (deeper than `max_depth=3` from `/kaggle/input`), so initial inspection missed NIH PNGs (`depth <= 3: 0`) and VinBigData. Additionally, `"chest-xray"` inside `vinbigdata-chest-xray-resized-png-256x256` tied its NIH and VinBigData scores at `1`; fixed by giving `vin`/`vinbig` higher priority and running `inspect_data.py` at `--max-depth 4`.
2. **Missing `train.csv` in Kaggle resized VinBigData dataset:** `xhlulu/vinbigdata-chest-xray-resized-png-256x256` contained `train/`, `test/`, and `train_meta.csv` (`dim0`, `dim1`) but omitted `train.csv`, requiring `train.csv` separately during Step 1.4 preprocessing and later packaging into `p60-nih-224` (`p60-vin-224`).
3. **Subset A size reduction (commit `9f3a7f7`):** In `src/analysis/make_subsets.py`, Subset A size was reduced from `5000` to `3000` (`--size-a`, default `3000`) to fit compute/time constraints.
4. **Incomplete local artifact collection:** Only Phase 3 evaluation outputs (`tables/internal_vs_external_auroc.txt` and `tables/nih_test_14labels.txt`) exist in the repository. Training logs (`metrics.csv`), `calibration.json`, Phase 4 XAI/signal outputs (`signals_A.csv.gz`, `overlays.png`), LIME/SHAP, Phase 5 error-detection/localisation/runtime, and Phase 6 Gradio demo have not been run/saved locally (`NOT RUN`).

## 8. DEMO

NOT RUN (`app/app.py` does not exist in the repository; `results/figures/demo.png` was not generated).
