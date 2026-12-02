"""Resize NIH and VinBigData chest X-ray images to 224x224 uint8 .npy memmaps.

Supports two modes:
- ``nih``: reads ``work_dir/nih_index.csv``, loads each NIH PNG as grayscale,
  resizes to 224x224 with ``cv2.INTER_AREA``, and writes ``work_dir/nih_224.npy``
  of shape ``(N, 224, 224)`` ``uint8`` in ``npy_row`` order via ``open_memmap``.
- ``vin``: reads VinBigData ``train.csv`` and its original-size metadata CSV,
  builds ``work_dir/vin_index.csv`` (target=1 iff >= 2 distinct ``rad_id``
  annotated that class), writes ``work_dir/vin_224.npy``, and writes
  ``work_dir/vin_boxes_224.json`` with boxes scaled to 224x224 using original
  width and height. Stops without writing boxes if original sizes are absent.

Long jobs save progress in chunks and resume if restarted.

How to run:
    python -m src.data.resize_to_npy --mode nih
    P60_PROFILE=kaggle python -m src.data.resize_to_npy --mode nih
    P60_PROFILE=kaggle python -m src.data.resize_to_npy --mode vin --vin-train-csv /path/to/train.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from numpy.lib.format import open_memmap
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402

IMG_SIZE = 224
DEFAULT_WORKERS = 4
DEFAULT_CHUNK_SIZE = 1000
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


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


def _load_and_resize_one(task: tuple[int, str, int]) -> tuple[int, np.ndarray]:
    """Worker function: load an image as grayscale and resize to (size, size) uint8."""
    npy_row, img_path, img_size = task
    buf = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to decode image file: {img_path}")
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return npy_row, np.asarray(img, dtype=np.uint8)


def _index_image_files(root_dir: str | Path, prefer_subdir: str | None = None) -> dict[str, str]:
    """Walk root_dir and map both filename and stem -> full file path."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {root}")

    search_root = root / prefer_subdir if (prefer_subdir and (root / prefer_subdir).is_dir()) else root
    by_name: dict[str, str] = {}
    for dirpath, _, filenames in os.walk(search_root):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMAGE_EXTS:
                full = os.path.join(dirpath, fname)
                by_name[fname] = full
                stem = os.path.splitext(fname)[0]
                by_name.setdefault(stem, full)
    return by_name


def _resolve_tasks_or_raise(
    image_ids: list[str],
    npy_rows: list[int],
    file_map: dict[str, str],
    img_size: int,
    source_desc: str,
) -> list[tuple[int, str, int]]:
    """Verify every image_id exists on disk and build worker tasks."""
    missing: list[str] = []
    tasks: list[tuple[int, str, int]] = []
    for row_idx, img_id in zip(npy_rows, image_ids):
        path = file_map.get(img_id) or file_map.get(os.path.splitext(img_id)[0])
        if path is None:
            missing.append(img_id)
        else:
            tasks.append((int(row_idx), path, int(img_size)))

    if missing:
        preview = missing[:5]
        raise FileNotFoundError(
            f"{len(missing)} image file(s) missing under {source_desc}. "
            f"Examples: {preview}"
        )
    return tasks


def write_resized_memmap(
    tasks: list[tuple[int, str, int]],
    out_npy_path: Path,
    img_size: int = IMG_SIZE,
    workers: int = DEFAULT_WORKERS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Path:
    """Write resized images to out_npy_path in chunks with resume support."""
    n_images = len(tasks)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = out_npy_path.with_suffix(".progress.json")

    tasks_sorted = sorted(tasks, key=lambda t: t[0])
    expected_rows = [t[0] for t in tasks_sorted]
    if expected_rows != list(range(n_images)):
        raise ValueError("npy_row must be contiguous 0..N-1 before writing memmap.")

    completed_chunks: set[int] = set()
    resuming = False
    if out_npy_path.exists() and progress_path.exists():
        try:
            meta = json.loads(progress_path.read_text(encoding="utf-8"))
            existing = open_memmap(out_npy_path, mode="r+")
            if tuple(existing.shape) == (n_images, img_size, img_size) and existing.dtype == np.uint8:
                completed_chunks = set(int(c) for c in meta.get("completed_chunks", []))
                resuming = True
            del existing
        except Exception:
            completed_chunks = set()
            resuming = False

    mode = "r+" if resuming else "w+"
    arr = open_memmap(
        out_npy_path,
        mode=mode,
        dtype=np.uint8,
        shape=(n_images, img_size, img_size),
    )

    chunks = [
        (chunk_idx, tasks_sorted[start : start + chunk_size])
        for chunk_idx, start in enumerate(range(0, n_images, chunk_size))
    ]
    pending_chunks = [(idx, chunk) for idx, chunk in chunks if idx not in completed_chunks]
    already_done_images = sum(len(c) for idx, c in chunks if idx in completed_chunks)

    if resuming and already_done_images > 0:
        print(f"Resuming {out_npy_path}: {already_done_images}/{n_images} images already written.")

    def _process_chunks(executor: ProcessPoolExecutor | None) -> None:
        with tqdm(
            total=n_images,
            initial=already_done_images,
            desc=f"Resizing -> {out_npy_path.name}",
            unit="img",
        ) as pbar:
            for chunk_idx, chunk in pending_chunks:
                if executor is not None:
                    results = list(executor.map(_load_and_resize_one, chunk, chunksize=32))
                else:
                    results = [_load_and_resize_one(t) for t in chunk]

                for npy_row, img in results:
                    arr[npy_row] = img

                arr.flush()
                completed_chunks.add(chunk_idx)
                tmp_prog = progress_path.with_suffix(".progress.tmp")
                tmp_prog.write_text(
                    json.dumps(
                        {
                            "shape": [n_images, img_size, img_size],
                            "chunk_size": chunk_size,
                            "completed_chunks": sorted(completed_chunks),
                        }
                    ),
                    encoding="utf-8",
                )
                tmp_prog.replace(progress_path)
                pbar.update(len(chunk))

    if workers > 1 and len(pending_chunks) > 0:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            _process_chunks(executor)
    else:
        _process_chunks(None)

    arr.flush()
    del arr
    if progress_path.exists():
        progress_path.unlink()
    return out_npy_path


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


def _find_vin_file(vin_raw: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = vin_raw / name
        if p.is_file():
            return p
    for dirpath, _, filenames in os.walk(vin_raw):
        depth = len(Path(dirpath).relative_to(vin_raw).parts)
        if depth > 2:
            continue
        for fname in filenames:
            if fname in candidates:
                return Path(dirpath) / fname
    return None


def _extract_orig_sizes(
    meta_df: pd.DataFrame,
    image_ids: list[str],
    train_df: pd.DataFrame | None = None,
) -> dict[str, tuple[float, float]]:
    """Extract {image_id: (orig_width, orig_height)} from VinBigData metadata CSV.

    Assumption: when metadata uses DICOM dimensions ``dim0`` and ``dim1`` (as in
    Kaggle's ``train_meta.csv``), ``dim0`` is height (Rows) and ``dim1`` is width
    (Columns).
    """
    cols_lower = {c.lower(): c for c in meta_df.columns}
    if "image_id" not in cols_lower:
        raise ValueError("Metadata CSV does not contain an 'image_id' column.")
    id_col = cols_lower["image_id"]

    width_col: str | None = None
    height_col: str | None = None
    for cand in ("orig_width", "original_width", "width", "img_width", "cols"):
        if cand in cols_lower:
            width_col = cols_lower[cand]
            break
    for cand in ("orig_height", "original_height", "height", "img_height", "rows"):
        if cand in cols_lower:
            height_col = cols_lower[cand]
            break

    if width_col is None or height_col is None:
        if "dim0" in cols_lower and "dim1" in cols_lower:
            # In DICOM metadata (pydicom pixel_array.shape), dim0=Rows (height), dim1=Columns (width).
            height_col = cols_lower["dim0"]
            width_col = cols_lower["dim1"]
        else:
            raise ValueError(
                f"Metadata CSV does not have recognizable original width/height columns: {list(meta_df.columns)}"
            )

    sub = meta_df[[id_col, width_col, height_col]].drop_duplicates(subset=[id_col])
    sizes: dict[str, tuple[float, float]] = {}
    for row in sub.itertuples(index=False):
        img_id = str(row[0])
        w = float(row[1])
        h = float(row[2])
        if np.isnan(w) or np.isnan(h) or w <= 0 or h <= 0:
            raise ValueError(f"Invalid original dimensions for {img_id}: width={w}, height={h}")
        sizes[img_id] = (w, h)

    missing_ids = [img_id for img_id in image_ids if img_id not in sizes]
    if missing_ids:
        raise ValueError(
            f"Original sizes missing for {len(missing_ids)} image_id(s), e.g. {missing_ids[:5]}"
        )

    if train_df is not None and {"x_max", "y_max"}.issubset(train_df.columns):
        bbox_rows = train_df.dropna(subset=["x_max", "y_max"])
        if not bbox_rows.empty:
            exceed_w = 0
            exceed_h = 0
            for r in bbox_rows[["image_id", "x_max", "y_max"]].itertuples(index=False):
                w, h = sizes[str(r[0])]
                if float(r[1]) > w + 2.0:
                    exceed_w += 1
                if float(r[2]) > h + 2.0:
                    exceed_h += 1
            if exceed_w > 0 or exceed_h > 0:
                raise ValueError(
                    f"Original size sanity check failed: {exceed_w} boxes exceed width and "
                    f"{exceed_h} boxes exceed height. Check width/height column mapping."
                )

    return sizes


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resize NIH or VinBigData chest X-rays to 224x224 uint8 .npy arrays."
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["nih", "vin"],
        help="Dataset mode: 'nih' or 'vin'.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional paths.yaml profile override (defaults to P60_PROFILE or 'local').",
    )
    parser.add_argument("--nih-raw", type=str, default=None, help="Override paths.nih_raw.")
    parser.add_argument("--vin-raw", type=str, default=None, help="Override paths.vin_raw.")
    parser.add_argument("--work-dir", type=str, default=None, help="Override paths.work_dir.")
    parser.add_argument(
        "--vin-train-csv",
        type=str,
        default=None,
        help="Optional explicit path to VinBigData train.csv.",
    )
    parser.add_argument(
        "--vin-meta-csv",
        type=str,
        default=None,
        help="Optional explicit path to VinBigData metadata CSV with original width/height.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=IMG_SIZE,
        help="Target square size (default: 224).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of multiprocessing workers (default: 4).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Images per memmap checkpoint chunk (default: 1000).",
    )
    args = parser.parse_args()

    paths = load_paths(profile=args.profile)
    work_dir = args.work_dir or paths["work_dir"]

    if args.mode == "nih":
        nih_raw = args.nih_raw or paths["nih_raw"]
        run_nih_mode(
            nih_raw=nih_raw,
            work_dir=work_dir,
            img_size=args.img_size,
            workers=args.workers,
            chunk_size=args.chunk_size,
        )
    else:
        vin_raw = args.vin_raw or paths["vin_raw"]
        run_vin_mode(
            vin_raw=vin_raw,
            work_dir=work_dir,
            vin_train_csv=args.vin_train_csv,
            vin_meta_csv=args.vin_meta_csv,
            img_size=args.img_size,
            workers=args.workers,
            chunk_size=args.chunk_size,
        )


if __name__ == "__main__":
    main()
