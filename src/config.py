"""Configuration loader for Project 60.

Loads a model/experiment YAML config together with a path profile from
``configs/paths.yaml`` (selected via the ``P60_PROFILE`` environment variable,
defaulting to ``'local'``).

How to run:
    python -m src.config --config configs/densenet121.yaml
    P60_PROFILE=kaggle python -m src.config --config configs/swin_tiny.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATHS_REL = Path("configs") / "paths.yaml"


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its top-level mapping."""
    resolved = _resolve_path(path)
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at top level of YAML file: {resolved}")
    return data


def get_profile(profile: str | None = None) -> str:
    """Return the active path profile from argument or P60_PROFILE env var."""
    return profile or os.environ.get("P60_PROFILE", "local")


def load_paths(
    paths_file: str | Path | None = None,
    profile: str | None = None,
) -> dict[str, str]:
    """Load paths for the active profile from ``configs/paths.yaml``."""
    target_file = paths_file if paths_file is not None else DEFAULT_PATHS_REL
    all_profiles = load_yaml(target_file)
    active_profile = get_profile(profile)
    if active_profile not in all_profiles:
        available = ", ".join(sorted(all_profiles.keys()))
        raise KeyError(
            f"Profile '{active_profile}' not found in {target_file}. "
            f"Available profiles: {available}"
        )
    profile_paths = all_profiles[active_profile]
    if not isinstance(profile_paths, dict):
        raise ValueError(f"Profile '{active_profile}' must map to path keys.")
    return {str(k): str(v) for k, v in profile_paths.items()}


def load_config(
    config_path: str | Path,
    paths_file: str | Path | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Load an experiment YAML config and attach the active ``paths`` profile."""
    cfg = load_yaml(config_path)
    active_profile = get_profile(profile)
    cfg["profile"] = active_profile
    cfg["paths"] = load_paths(paths_file=paths_file, profile=active_profile)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a resolved Project 60 YAML configuration and path profile."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the experiment YAML config (e.g., configs/densenet121.yaml).",
    )
    parser.add_argument(
        "--paths",
        type=str,
        default=None,
        help="Optional override for paths YAML (defaults to configs/paths.yaml).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional profile name override (defaults to P60_PROFILE or 'local').",
    )
    args = parser.parse_args()
    resolved = load_config(args.config, paths_file=args.paths, profile=args.profile)
    print(json.dumps(resolved, indent=2))


if __name__ == "__main__":
    main()
