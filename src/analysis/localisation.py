"""Box-based localisation evaluation (Pointing Game hit rate & Box Energy) on Subset A.

Uses ``vin_boxes_224.json`` and ``results/subsets/A.csv``. For every positive
``(image_id, target)`` pair with at least one bounding box, recomputes
Grad-CAM++, HiResCAM, and LayerCAM maps for DenseNet-121 on the fly (never
saving full heatmaps) and evaluates:
- Pointing-Game hit: pixel of maximum intensity falls inside any target box.
- Box energy: sum(map inside union of target boxes) / sum(map).

Outputs:
- ``results/tables/localisation.csv``
- ``results/figures/localisation.png``

How to run:
    python -m src.analysis.localisation
    P60_PROFILE=kaggle python -m src.analysis.localisation
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_paths  # noqa: E402
from src.constants import SHARED_TARGETS  # noqa: E402
from src.eval.metrics import bootstrap_ci  # noqa: E402
from src.eval.predict import load_model_from_checkpoint, resolve_vin_data_paths  # noqa: E402
from src.signals.signals import normalize_uint8_batch, resolve_shared_target_cam_indices  # noqa: E402
from src.xai.cam import CamExplainer  # noqa: E402

CAM_METHODS_ORDER: tuple[str, ...] = ("gradcampp", "hirescam", "layercam")
CAM_DISPLAY_NAMES: dict[str, str] = {
    "gradcampp": "Grad-CAM++",
    "hirescam": "HiResCAM",
    "layercam": "LayerCAM",
}


def resolve_vin_boxes_path(paths: dict[str, str], vin_npy_path: Path | None = None) -> Path:
    """Resolve ``vin_boxes_224.json`` path from ``configs/paths.yaml`` profile."""
    if paths.get("vin_boxes"):
        return Path(paths["vin_boxes"])
    if vin_npy_path is not None and (vin_npy_path.parent / "vin_boxes_224.json").is_file():
        return vin_npy_path.parent / "vin_boxes_224.json"
    return Path(paths["work_dir"]) / "vin_boxes_224.json"


def boxes_to_union_mask(
    boxes: list[list[float]] | np.ndarray,
    height: int = 224,
    width: int = 224,
) -> np.ndarray:
    """Rasterize a list of [x_min, y_min, x_max, y_max] boxes into a (H, W) bool union mask."""
    mask = np.zeros((height, width), dtype=bool)
    for box in boxes:
        x_min, y_min, x_max, y_max = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        x0 = max(0, min(width - 1, int(math.floor(x_min))))
        y0 = max(0, min(height - 1, int(math.floor(y_min))))
        x1 = max(x0 + 1, min(width, int(math.ceil(x_max))))
        y1 = max(y0 + 1, min(height, int(math.ceil(y_max))))
        mask[y0:y1, x0:x1] = True
    return mask


def pointing_game_hit(cam_map: np.ndarray, box_mask: np.ndarray) -> float:
    """Return 1.0 if max-intensity pixel lies inside ``box_mask``, else 0.0."""
    m = np.asarray(cam_map, dtype=np.float32)
    mask = np.asarray(box_mask, dtype=bool)
    if float(np.max(m)) <= 1e-12:
        return 0.0
    max_y, max_x = np.unravel_index(int(np.argmax(m)), m.shape)
    return 1.0 if bool(mask[max_y, max_x]) else 0.0


def box_energy_ratio(cam_map: np.ndarray, box_mask: np.ndarray) -> float:
    """Return sum(map inside ``box_mask``) / sum(map), or 0.0 if map sum <= 1e-12."""
    m = np.asarray(cam_map, dtype=np.float32)
    mask = np.asarray(box_mask, dtype=bool)
    total = float(np.sum(m))
    if total <= 1e-12:
        return 0.0
    inside = float(np.sum(m[mask]))
    return float(max(0.0, min(1.0, inside / total)))


def _mean_metric(values: np.ndarray, _unused: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) > 0 else float("nan")


def summarize_localisation_scores(
    raw_df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Aggregate per-(target, method) and OVERALL localisation means with 95% bootstrap CIs."""
    summary_rows: list[dict[str, Any]] = []
    targets_present = [t for t in SHARED_TARGETS if t in set(raw_df["target"])]

    def _agg(sub: pd.DataFrame, target_label: str, method_key: str) -> dict[str, Any]:
        hits = sub["hit"].to_numpy(dtype=np.float64)
        energies = sub["energy"].to_numpy(dtype=np.float64)
        groups = sub["image_id"].astype(str).to_numpy()
        hit_lo, hit_hi = bootstrap_ci(
            _mean_metric, hits, hits, n=n_boot, seed=seed, groups=groups
        )
        en_lo, en_hi = bootstrap_ci(
            _mean_metric, energies, energies, n=n_boot, seed=seed, groups=groups
        )
        return {
            "target": target_label,
            "method": CAM_DISPLAY_NAMES.get(method_key, method_key),
            "hit_rate": float(np.mean(hits)),
            "hit_ci_low": hit_lo,
            "hit_ci_high": hit_hi,
            "box_energy": float(np.mean(energies)),
            "energy_ci_low": en_lo,
            "energy_ci_high": en_hi,
            "n_pos_boxes": int(len(sub)),
            "n_images": int(sub["image_id"].nunique()),
        }

    for target in targets_present:
        for method_key in CAM_METHODS_ORDER:
            sub = raw_df[(raw_df["target"] == target) & (raw_df["method"] == method_key)]
            if not sub.empty:
                summary_rows.append(_agg(sub, target_label=target, method_key=method_key))

    for method_key in CAM_METHODS_ORDER:
        sub = raw_df[raw_df["method"] == method_key]
        if not sub.empty:
            summary_rows.append(_agg(sub, target_label="OVERALL", method_key=method_key))

    return pd.DataFrame(summary_rows)


def plot_localisation_summary(summary_df: pd.DataFrame, out_path: Path) -> Path:
    """Render grouped bar chart with 95% CIs for pointing game hit rate & box energy."""
    df_t = summary_df[summary_df["target"] != "OVERALL"].copy()
    targets = [t for t in SHARED_TARGETS if t in set(df_t["target"])]
    if "OVERALL" in set(summary_df["target"]):
        targets.append("OVERALL")
    methods = [CAM_DISPLAY_NAMES[m] for m in CAM_METHODS_ORDER]

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 8.0), sharex=True)
    x = np.arange(len(targets), dtype=np.float64)
    width = 0.25

    for panel_idx, (metric_col, lo_col, hi_col, ylabel, title) in enumerate(
        (
            (
                "hit_rate",
                "hit_ci_low",
                "hit_ci_high",
                "Pointing-Game Hit Rate (proportion)",
                "DenseNet-121 Bounding-Box Localisation on Subset A (Pointing Game & Box Energy)",
            ),
            (
                "box_energy",
                "energy_ci_low",
                "energy_ci_high",
                "Box Energy Ratio (inside box / total)",
                "",
            ),
        )
    ):
        ax = axes[panel_idx]
        for m_idx, method_label in enumerate(methods):
            vals = []
            err_lo = []
            err_hi = []
            for t in targets:
                row = summary_df[(summary_df["target"] == t) & (summary_df["method"] == method_label)]
                if row.empty:
                    vals.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    r = row.iloc[0]
                    v = float(r[metric_col])
                    vals.append(v)
                    err_lo.append(max(0.0, v - float(r[lo_col])))
                    err_hi.append(max(0.0, float(r[hi_col]) - v))
            offset = (m_idx - 1) * width
            ax.bar(
                x + offset,
                vals,
                width=width,
                yerr=[err_lo, err_hi],
                capsize=3,
                label=method_label,
                alpha=0.9,
            )
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        if title:
            ax.set_title(title)
        if panel_idx == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=9)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(targets, rotation=25, ha="right", fontsize=9)
    axes[1].set_xlabel("Finding Target")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_localisation_pairs(
    model: torch.nn.Module,
    vin_arr: np.ndarray,
    pairs_df: pd.DataFrame,
    boxes_by_image: dict[str, dict[str, list[list[float]]]],
    batch_size: int = 32,
) -> pd.DataFrame:
    """Recompute DenseNet-121 CAMs on positive box pairs in batches and compute hit & energy."""
    device = next(model.parameters()).device
    model.eval()
    cpu_dev = torch.device("cpu")

    unique_imgs = pairs_df[["image_id", "npy_row"]].drop_duplicates().reset_index(drop=True)
    img_id_to_cls_map: dict[str, dict[str, int]] = {}

    for start in range(0, len(unique_imgs), batch_size):
        sub_u = unique_imgs.iloc[start : start + batch_size]
        imgs_u8 = np.array(vin_arr[sub_u["npy_row"].astype(int).to_numpy()], copy=True)
        x_norm = normalize_uint8_batch(imgs_u8, device=device)
        with torch.no_grad():
            probs_14 = torch.sigmoid(model(x_norm)).cpu().numpy()
        del x_norm
        cam_idx_map = resolve_shared_target_cam_indices(probs_14)
        for i, img_id in enumerate(sub_u["image_id"].astype(str).tolist()):
            img_id_to_cls_map[img_id] = {t: cam_idx_map[t][i] for t in SHARED_TARGETS}

    explainers = {m: CamExplainer(model, method=m) for m in CAM_METHODS_ORDER}
    raw_rows: list[dict[str, Any]] = []

    for start in range(0, len(pairs_df), batch_size):
        chunk = pairs_df.iloc[start : start + batch_size].reset_index(drop=True)
        imgs_u8 = np.array(vin_arr[chunk["npy_row"].astype(int).to_numpy()], copy=True)
        x_norm_cpu = normalize_uint8_batch(imgs_u8, device=cpu_dev)

        cls_indices = [
            img_id_to_cls_map[str(r.image_id)][str(r.target)]
            for r in chunk.itertuples(index=False)
        ]
        masks = [
            boxes_to_union_mask(boxes_by_image[str(r.image_id)][str(r.target)])
            for r in chunk.itertuples(index=False)
        ]

        for method_key, explainer in explainers.items():
            xb = x_norm_cpu.to(device)
            cam_maps = explainer(xb, cls_indices)
            del xb
            for i, r in enumerate(chunk.itertuples(index=False)):
                raw_rows.append(
                    {
                        "image_id": str(r.image_id),
                        "target": str(r.target),
                        "method": method_key,
                        "hit": pointing_game_hit(cam_maps[i], masks[i]),
                        "energy": box_energy_ratio(cam_maps[i], masks[i]),
                    }
                )
            del cam_maps

    return pd.DataFrame(raw_rows)


def run_localisation_pipeline(
    batch_size: int = 32,
    n_boot: int = 1000,
    seed: int = 42,
    profile: str | None = None,
) -> tuple[Path, Path]:
    """Run Subset A box-localisation evaluation for DenseNet-121."""
    paths = load_paths(profile=profile)
    results_dir = Path(paths["results_dir"])
    vin_npy_path, vin_idx_path = resolve_vin_data_paths(paths)
    boxes_path = resolve_vin_boxes_path(paths, vin_npy_path=vin_npy_path)

    if not boxes_path.is_file():
        print(
            f"STOP: {boxes_path} does not exist. Bounding-box localisation cannot run "
            "without vin_boxes_224.json."
        )
        raise SystemExit(1)

    subset_a_path = results_dir / "subsets" / "A.csv"
    if not subset_a_path.is_file():
        raise FileNotFoundError(
            f"Missing {subset_a_path}. Run `python -m src.analysis.make_subsets` first."
        )

    sub_a_df = pd.read_csv(subset_a_path)
    vin_df = pd.read_csv(vin_idx_path)
    sub_vin = sub_a_df[["image_id"]].merge(vin_df, on="image_id", how="left", validate="one_to_one")
    if sub_vin["npy_row"].isna().any():
        missing = sub_vin.loc[sub_vin["npy_row"].isna(), "image_id"].head(5).tolist()
        raise ValueError(f"Subset A image_ids missing from {vin_idx_path}: {missing}")

    boxes_by_image: dict[str, dict[str, list[list[float]]]] = json.loads(
        boxes_path.read_text(encoding="utf-8")
    )

    pair_rows: list[dict[str, Any]] = []
    for row in sub_vin.to_dict(orient="records"):
        img_id = str(row["image_id"])
        img_boxes = boxes_by_image.get(img_id, {})
        for target in SHARED_TARGETS:
            if int(row.get(target, 0)) == 1 and img_boxes.get(target):
                pair_rows.append(
                    {
                        "image_id": img_id,
                        "npy_row": int(row["npy_row"]),
                        "target": target,
                    }
                )

    if not pair_rows:
        raise ValueError("No positive (image, target) pairs in Subset A have bounding boxes.")

    pairs_df = pd.DataFrame(pair_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint("densenet121", results_dir=results_dir, device=device)
    vin_arr = np.load(vin_npy_path, mmap_mode="r")

    raw_df = evaluate_localisation_pairs(
        model=model,
        vin_arr=vin_arr,
        pairs_df=pairs_df,
        boxes_by_image=boxes_by_image,
        batch_size=batch_size,
    )
    summary_df = summarize_localisation_scores(raw_df, n_boot=n_boot, seed=seed)

    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    table_out = tables_dir / "localisation.csv"
    fig_out = figures_dir / "localisation.png"
    summary_df.to_csv(table_out, index=False)
    plot_localisation_summary(summary_df, fig_out)

    print(f"Evaluated {len(pairs_df)} positive box pairs across {pairs_df['image_id'].nunique()} images.")
    print(summary_df.to_string(index=False))
    print(f"\nSaved:\n  {table_out}\n  {fig_out}")
    return table_out, fig_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DenseNet-121 box localisation on Subset A.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default=None)
    args = parser.parse_args()

    run_localisation_pipeline(
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        seed=args.seed,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
