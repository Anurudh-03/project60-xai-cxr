"""Inspect NIH ChestX-ray14 and VinBigData datasets under /kaggle/input.

Searches the input directory with ``os.walk`` up to depth 3 without assuming
hard-coded dataset, CSV, or split file names, prints structured inspection
sections, and writes the full output to ``results/logs/inspect.txt``.

How to run:
    python scripts/inspect_data.py
    python scripts/inspect_data.py --input-dir /kaggle/input --output results/logs/inspect.txt
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".npy"}
WIDTH_HEIGHT_TOKENS = ("width", "height", "orig_w", "orig_h", "dim0", "dim1", "img_w", "img_h")


def _default_input_dir() -> str:
    """Derive the default Kaggle input root from configs/paths.yaml."""
    kaggle_paths = load_paths(profile="kaggle")
    nih_raw = kaggle_paths["nih_raw"]
    posix_parts = PurePosixPath(nih_raw).parts
    if len(posix_parts) >= 3 and posix_parts[0] == "/":
        # Keep '/<root>/<input>' (e.g. '/kaggle/input') from '/kaggle/input/PLACEHOLDER_*'.
        return str(PurePosixPath(*posix_parts[:3]))
    return str(PurePosixPath(nih_raw).parent)


def _default_output_path() -> Path:
    """Derive results/logs/inspect.txt from configs/paths.yaml ('local' profile)."""
    # Use the repo-relative 'results' directory from local profile so output
    # always lands at results/logs/inspect.txt as required.
    local_paths = load_paths(profile="local")
    return REPO_ROOT / local_paths["results_dir"] / "logs" / "inspect.txt"


def walk_to_depth(root_dir: str | Path, max_depth: int = 3):
    """Yield (dirpath, dirnames, filenames, depth) using os.walk up to max_depth."""
    root_str = os.path.abspath(str(root_dir))
    root_depth = root_str.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root_str):
        depth = dirpath.rstrip(os.sep).count(os.sep) - root_depth
        dirnames.sort()
        filenames.sort()
        yield dirpath, dirnames, filenames, depth
        if depth >= max_depth:
            dirnames[:] = []


def _read_csv_preview(csv_path: str, nrows: int = 3) -> tuple[list[str], pd.DataFrame | None, str | None]:
    try:
        df = pd.read_csv(csv_path, nrows=nrows)
        return [str(c) for c in df.columns], df, None
    except Exception as exc:  # pragma: no cover - defensive for malformed files
        return [], None, str(exc)


def _read_first_lines(txt_path: str, n: int = 3) -> list[str]:
    lines: list[str] = []
    with open(txt_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.rstrip("\r\n")
            if stripped:
                lines.append(stripped)
            if len(lines) >= n:
                break
    return lines


def _scan_dataset_dir(dataset_dir: str, remaining_depth: int) -> dict[str, Any]:
    """Collect structure and metadata previews inside one top-level folder."""
    top_dirs: list[str] = []
    top_files: list[str] = []
    csv_files: list[str] = []
    txt_files: list[str] = []
    json_files: list[str] = []
    image_files: list[str] = []

    for dirpath, dirnames, filenames, depth in walk_to_depth(dataset_dir, max_depth=remaining_depth):
        if depth == 0:
            top_dirs = list(dirnames)
            top_files = list(filenames)
        for fname in filenames:
            full_path = os.path.join(dirpath, fname)
            ext = os.path.splitext(fname)[1].lower()
            if ext == ".csv":
                csv_files.append(full_path)
            elif ext == ".txt":
                txt_files.append(full_path)
            elif ext == ".json":
                json_files.append(full_path)
            if ext in IMAGE_EXTENSIONS:
                image_files.append(full_path)

    csv_previews: dict[str, tuple[list[str], pd.DataFrame | None, str | None]] = {}
    for csv_path in csv_files:
        csv_previews[csv_path] = _read_csv_preview(csv_path, nrows=3)

    return {
        "root": dataset_dir,
        "name": os.path.basename(dataset_dir),
        "top_dirs": top_dirs,
        "top_files": top_files,
        "csv_files": csv_files,
        "csv_previews": csv_previews,
        "txt_files": txt_files,
        "json_files": json_files,
        "image_files": image_files,
    }


def _score_dataset(info: dict[str, Any]) -> tuple[int, int]:
    """Return (nih_score, vin_score) based on discovered schema and files."""
    nih_score = 0
    vin_score = 0

    for cols, _, _ in info["csv_previews"].values():
        lower_cols = {c.lower() for c in cols}
        if {"image index", "finding labels"} & lower_cols:
            nih_score += 5
        if any("finding" in c for c in lower_cols) and any("patient" in c for c in lower_cols):
            nih_score += 4
        if "class_name" in lower_cols and "image_id" in lower_cols:
            vin_score += 6
        if {"x_min", "y_min", "x_max", "y_max"} & lower_cols:
            vin_score += 4
        if "rad_id" in lower_cols:
            vin_score += 3

    for txt_path in info["txt_files"]:
        sample_lines = _read_first_lines(txt_path, n=3)
        if sample_lines and any(line.lower().endswith(".png") for line in sample_lines):
            nih_score += 3

    name_lower = info["name"].lower()
    if "nih" in name_lower or "chest-xray" in name_lower:
        nih_score += 1
    if "vin" in name_lower or "vinbig" in name_lower:
        vin_score += 1

    return nih_score, vin_score


def _classify_datasets(scanned: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Assign scanned directories to NIH and VinBigData without assuming names."""
    scored = [(info, *_score_dataset(info)) for info in scanned]

    nih_candidates = [item for item in scored if item[1] > item[2] and item[1] > 0]
    vin_candidates = [item for item in scored if item[2] > item[1] and item[2] > 0]

    nih_info = max(nih_candidates, key=lambda x: x[1])[0] if nih_candidates else None
    vin_info = max(vin_candidates, key=lambda x: x[2])[0] if vin_candidates else None

    return nih_info, vin_info


def _pick_nih_label_csv(info: dict[str, Any]) -> str | None:
    best_path: str | None = None
    best_score = -1
    for csv_path, (cols, _, _) in info["csv_previews"].items():
        lower_cols = {c.lower() for c in cols}
        score = 0
        if "finding labels" in lower_cols:
            score += 5
        if "image index" in lower_cols:
            score += 4
        if any("patient" in c for c in lower_cols):
            score += 2
        if "entry" in os.path.basename(csv_path).lower():
            score += 1
        if score > best_score:
            best_score = score
            best_path = csv_path
    return best_path


def _pick_vin_train_csv(info: dict[str, Any]) -> str | None:
    best_path: str | None = None
    best_score = -1
    for csv_path, (cols, _, _) in info["csv_previews"].items():
        lower_cols = {c.lower() for c in cols}
        score = 0
        if "class_name" in lower_cols:
            score += 5
        if "image_id" in lower_cols:
            score += 3
        if "class_id" in lower_cols:
            score += 2
        if "train" in os.path.basename(csv_path).lower():
            score += 1
        if score > best_score:
            best_score = score
            best_path = csv_path
    return best_path


def _has_width_height_columns(cols: list[str]) -> bool:
    lower_cols = [c.lower() for c in cols]
    has_w = any("width" in c or c in {"w", "cols", "dim0", "dim1"} for c in lower_cols)
    has_h = any("height" in c or c in {"h", "rows", "dim0", "dim1"} for c in lower_cols)
    if has_w and has_h:
        return True
    return any(any(tok in c for tok in WIDTH_HEIGHT_TOKENS) for c in lower_cols)


def _format_nih_section(info: dict[str, Any] | None) -> list[str]:
    lines = ["=" * 72, "SECTION (a): NIH CHESTX-RAY14 DATASET", "=" * 72]
    if info is None:
        lines.append("NIH dataset could not be identified under the input directory.")
        return lines

    lines.append(f"Detected root folder: {info['root']}")
    lines.append(f"Top-level folders ({len(info['top_dirs'])}): {info['top_dirs']}")
    lines.append(f"Top-level files ({len(info['top_files'])}): {info['top_files']}")

    lines.append("\n--- NIH Label CSV ---")
    label_csv = _pick_nih_label_csv(info)
    if label_csv is None:
        lines.append("No label CSV file found.")
    else:
        cols, df, err = info["csv_previews"][label_csv]
        lines.append(f"File: {label_csv}")
        if err:
            lines.append(f"Error reading CSV: {err}")
        else:
            lines.append(f"Columns ({len(cols)}): {cols}")
            lines.append("First 3 rows:")
            lines.append(df.head(3).to_string(index=False))

    lines.append("\n--- NIH Split List Files (.txt) ---")
    if not info["txt_files"]:
        lines.append("No .txt files found.")
    else:
        for txt_path in info["txt_files"]:
            sample = _read_first_lines(txt_path, n=3)
            lines.append(f"File: {txt_path}")
            lines.append(f"First 3 lines: {sample}")

    lines.append("\n--- NIH Image Organisation & PNG Count ---")
    png_files = [p for p in info["image_files"] if p.lower().endswith(".png")]
    lines.append(f"Number of PNG files found (depth <= 3): {len(png_files)}")
    if png_files:
        folder_counts = Counter(os.path.relpath(os.path.dirname(p), info["root"]) for p in png_files)
        lines.append(f"Number of image parent folders: {len(folder_counts)}")
        for folder_rel, cnt in sorted(folder_counts.items())[:10]:
            lines.append(f"  {folder_rel}: {cnt} PNG files")
        if len(folder_counts) > 10:
            lines.append(f"  ... ({len(folder_counts) - 10} more folders)")
        lines.append(f"Example full image path: {png_files[0]}")
    else:
        lines.append("No PNG files found within depth 3.")

    return lines


def _inspect_example_image(img_path: str) -> str:
    ext = os.path.splitext(img_path)[1].lower()
    if ext == ".npy":
        import numpy as np

        arr = np.load(img_path, mmap_mode="r")
        return f"shape={arr.shape}, dtype={arr.dtype}"
    with Image.open(img_path) as img:
        return f"size(WxH)={img.size}, mode={img.mode}, format={img.format}"


def _format_vin_section(info: dict[str, Any] | None) -> list[str]:
    lines = ["", "=" * 72, "SECTION (b): VINBIGDATA RESIZED DATASET", "=" * 72]
    if info is None:
        lines.append("VinBigData dataset could not be identified under the input directory.")
        return lines

    lines.append(f"Detected root folder: {info['root']}")
    lines.append(f"Top-level folders ({len(info['top_dirs'])}): {info['top_dirs']}")
    lines.append(f"Top-level files ({len(info['top_files'])}): {info['top_files']}")

    lines.append("\n--- VinBigData Annotations CSV (expected train.csv) ---")
    train_csv = _pick_vin_train_csv(info)
    if train_csv is None:
        lines.append("No annotations CSV file found.")
    else:
        cols, df, err = info["csv_previews"][train_csv]
        lines.append(f"File: {train_csv}")
        if err:
            lines.append(f"Error reading CSV: {err}")
        else:
            lines.append(f"Columns ({len(cols)}): {cols}")
            lines.append("First 3 rows:")
            lines.append(df.head(3).to_string(index=False))

            lines.append("\n--- VinBigData Unique Class Names with Counts ---")
            class_col = "class_name" if "class_name" in cols else ("class_id" if "class_id" in cols else None)
            if class_col is not None:
                usecols = [class_col] + (["image_id"] if "image_id" in cols else [])
                full_df = pd.read_csv(train_csv, usecols=usecols)
                lines.append(f"Total annotation rows: {len(full_df)}")
                if "image_id" in full_df.columns:
                    lines.append(f"Unique image_id count: {full_df['image_id'].nunique()}")
                counts = full_df[class_col].value_counts(dropna=False)
                for cls_name, cnt in counts.items():
                    lines.append(f"  {cls_name}: {int(cnt)}")
            else:
                lines.append("No class_name or class_id column found.")

    lines.append("\n--- VinBigData Original Width/Height Metadata Files ---")
    meta_matches: list[str] = []
    for csv_path, (cols, df, err) in info["csv_previews"].items():
        if _has_width_height_columns(cols):
            meta_matches.append(csv_path)
            lines.append(f"Metadata CSV: {csv_path}")
            if err:
                lines.append(f"  Error reading CSV: {err}")
            else:
                lines.append(f"  Columns ({len(cols)}): {cols}")
                lines.append("  First 3 rows:")
                lines.append(df.head(3).to_string(index=False))

    for json_path in info["json_files"]:
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            sample_keys: list[str] = []
            sample_preview: Any = None
            if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                sample_keys = [str(k) for k in payload[0].keys()]
                sample_preview = payload[:3]
            elif isinstance(payload, dict):
                sample_keys = [str(k) for k in payload.keys()]
                sample_preview = {k: payload[k] for k in sample_keys[:3]}
            if _has_width_height_columns(sample_keys):
                meta_matches.append(json_path)
                lines.append(f"Metadata JSON: {json_path}")
                lines.append(f"  Keys: {sample_keys}")
                lines.append(f"  First rows/entries: {sample_preview}")
        except Exception:
            continue

    if not meta_matches:
        lines.append("No metadata file with width/height columns detected.")
        other_csvs = [p for p in info["csv_files"] if p != train_csv]
        if other_csvs:
            lines.append("Other CSV files present:")
            for p in other_csvs:
                cols, df, _ = info["csv_previews"][p]
                lines.append(f"  {p} -> columns={cols}")
                if df is not None:
                    lines.append(df.head(3).to_string(index=False))

    lines.append("\n--- VinBigData Image Extension & Example Pixel Size ---")
    if not info["image_files"]:
        lines.append("No image files found within depth 3.")
    else:
        ext_counts = Counter(os.path.splitext(p)[1].lower() for p in info["image_files"])
        lines.append(f"Total image files found (depth <= 3): {len(info['image_files'])}")
        lines.append(f"Image extensions with counts: {dict(ext_counts)}")
        example_img = info["image_files"][0]
        lines.append(f"Example image path: {example_img}")
        lines.append(f"Example image extension: {os.path.splitext(example_img)[1].lower()}")
        try:
            lines.append(f"Example pixel size: {_inspect_example_image(example_img)}")
        except Exception as exc:
            lines.append(f"Failed to inspect example image: {exc}")

    return lines


def inspect_kaggle_input(input_dir: str | Path, max_depth: int = 3) -> str:
    """Walk input_dir to max_depth and return formatted inspection report."""
    input_path = os.path.abspath(str(input_dir))
    lines = [
        "=" * 72,
        "PROJECT 60 DATA INSPECTION REPORT",
        "=" * 72,
        f"Search root: {input_path}",
        f"Max walk depth: {max_depth}",
    ]

    if not os.path.exists(input_path):
        lines.append(f"ERROR: Input directory does not exist: {input_path}")
        return "\n".join(lines) + "\n"

    top_dirs: list[str] = []
    top_files: list[str] = []
    for _, dirnames, filenames, depth in walk_to_depth(input_path, max_depth=1):
        if depth == 0:
            top_dirs = [os.path.join(input_path, d) for d in dirnames]
            top_files = list(filenames)
            break

    lines.append(f"Top-level folders under search root ({len(top_dirs)}): {[os.path.basename(d) for d in top_dirs]}")
    if top_files:
        lines.append(f"Top-level files under search root ({len(top_files)}): {top_files}")

    # Depth 0 is input_dir, depth 1 is each top-level dataset folder, so remaining_depth = max_depth - 1.
    remaining_depth = max(0, max_depth - 1)
    scanned = [_scan_dataset_dir(d, remaining_depth=remaining_depth) for d in top_dirs]
    if not scanned and top_files:
        # Support passing a single dataset directory directly as --input-dir.
        scanned = [_scan_dataset_dir(input_path, remaining_depth=max_depth)]

    nih_info, vin_info = _classify_datasets(scanned)
    lines.extend(_format_nih_section(nih_info))
    lines.extend(_format_vin_section(vin_info))

    matched_roots = {x["root"] for x in (nih_info, vin_info) if x is not None}
    unmatched = [x for x in scanned if x["root"] not in matched_roots]
    if unmatched:
        lines.extend(["", "=" * 72, "UNCLASSIFIED TOP-LEVEL FOLDERS", "=" * 72])
        for info in unmatched:
            lines.append(f"Folder: {info['root']}")
            lines.append(f"  top_dirs={info['top_dirs']}, top_files={info['top_files']}")
            lines.append(f"  csv_files={info['csv_files']}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect NIH and VinBigData datasets under /kaggle/input up to depth 3."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=_default_input_dir(),
        help="Root directory to search with os.walk up to depth 3 (default from configs/paths.yaml).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_default_output_path()),
        help="Output log file path (default: results/logs/inspect.txt).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Maximum os.walk depth from --input-dir (default: 3).",
    )
    args = parser.parse_args()

    report = inspect_kaggle_input(args.input_dir, max_depth=args.max_depth)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
