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
