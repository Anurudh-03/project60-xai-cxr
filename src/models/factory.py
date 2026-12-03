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
