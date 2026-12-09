"""E123a: Deja View against the MAP BA on the bedroom, as pictures.

Both outputs come from `scene_eval.refine_variant` on the cached inputs (the MAP BA with
configs/map_ba.yaml, stage 2, on the cached RoMa v2 matches), aligned onto the ground
truth by Umeyama on the pixels as `labeled.align_output` does. Two figures:

- `e123a_bedroom_errors.jpg`: views 18, 0, 12, 6 (issue #7); per pixel, the distance of
  its point to the nearest ground-truth point, on one shared scale.
- `e123a_bedroom_wall.jpg`: the wall the door is in. Its plane is fitted (RANSAC, 1 cm)
  to view 6's ground-truth wall points; every pixel of every view whose ground truth
  is wall within 1 cm of it is kept. Left, a 10 cm high horizontal band of these points
  seen from above (along the wall against the offset from the plane, by view); right,
  the offsets of all of them. A doubled wall shows as layers, one per view.

Printed: per variant, the offsets' median (a shift of the whole wall, left by the
alignment) and interquartile range (the wall's thickness; robust to the few points far
off it), and the std of the per-view mean offsets (cm), the spread between the layers.

uv run python experiments/scripts/e123a_bedroom_figures.py
"""

import dataclasses
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.analysis.scene_eval import load_inputs, map_scene, refine_variant
from src.evaluation.labeled import align_output, nearest_distances
from src.refinement.multiview import RefineConfig

mpl.use("Agg")

SCENE = "ai_006_007_cam_00"
VIEWS = (18, 0, 12, 6)
WALL_VIEW = 6
EVAL = Path("configs/eval_hypersim.yaml")
DENSE_BA = Path("configs/map_ba.yaml")
OUT = Path("experiments/figures")
ERROR_MAX_CM = 10.0
SLICE_CM = 10.0  # height of the band seen from above
PLANE_TOL = 0.01  # m, RANSAC inlier and wall-membership distance
RNG = np.random.default_rng(0)


def fit_plane(points: np.ndarray, iters: int = 500) -> tuple[np.ndarray, float]:
    """RANSAC plane n . x = d with the most points within PLANE_TOL, refit by SVD."""
    best = np.zeros(len(points), dtype=bool)
    for _ in range(iters):
        a, b, c = points[RNG.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inliers = np.abs(points @ n - n @ a) < PLANE_TOL
        if inliers.sum() > best.sum():
            best = inliers
    centre = points[best].mean(0)
    n = np.linalg.svd(points[best] - centre)[2][-1]
    return n, float(n @ centre)


def outputs() -> tuple[dict, dict[str, np.ndarray]]:
    """Aligned per-GT-pixel points (N, 3) of Deja View and the MAP BA, and the inputs."""
    raw = yaml.safe_load(EVAL.read_text()) | yaml.safe_load(DENSE_BA.read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = dataclasses.replace(RefineConfig(), device=device)
    inputs = load_inputs(raw, SCENE, torch.device(device))
    shared = map_scene(raw, SCENE, inputs)
    variants = {v["name"]: v for v in raw["variants"]}
    out = {}
    for label, name in (("Deja View", "Déjà View (all pixels)"), ("MAP BA", "MAP BA")):
        _, _, _, points, _ = refine_variant(inputs, variants[name], base, None, shared)
        out[label] = align_output(inputs.truth, points)[0]
    return {"inputs": inputs}, out


def error_figure(inputs: object, aligned: dict[str, np.ndarray]) -> None:
    """Per-view error maps of both outputs on one scale."""
    truth = inputs.truth
    images = inputs.views.images
    fig, axes = plt.subplots(3, len(VIEWS), figsize=(4 * len(VIEWS), 9.4))
    for col, v in enumerate(VIEWS):
        axes[0, col].imshow(images[v])
        axes[0, col].set_title(f"view {v}")
    for row, (label, pred) in enumerate(aligned.items(), start=1):
        error = np.full(len(pred), np.nan)
        found = np.isfinite(pred).all(1)
        error[found] = 100 * nearest_distances(truth.points, pred[found])
        grid = np.full(truth.pixels.shape, np.nan)
        grid[truth.pixels] = error
        for col, v in enumerate(VIEWS):
            im = axes[row, col].imshow(
                grid[v], cmap="inferno", vmin=0, vmax=ERROR_MAX_CM
            )
        axes[row, 0].set_ylabel(label, fontsize=13)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[1:], shrink=0.8, label="distance to the GT surface, cm")
    fig.suptitle("Bedroom: error of each pixel's point, Deja View vs MAP BA")
    fig.savefig(OUT / "e123a_bedroom_errors.jpg", dpi=110, bbox_inches="tight")
    plt.close(fig)


def wall_figure(inputs: object, aligned: dict[str, np.ndarray]) -> None:
    """Top-down band and offset histogram of the door wall, per variant."""
    truth = inputs.truth
    wall_ids = [i for i, c in truth.classes.items() if c == "wall"]
    is_wall = np.isin(truth.instance, wall_ids)
    view_of = np.nonzero(truth.pixels)[0]
    seed = truth.points[is_wall & (view_of == WALL_VIEW)]
    n, d = fit_plane(seed)
    on_wall = is_wall & (np.abs(truth.points @ n - d) < PLANE_TOL)
    up = np.array([0.0, 0.0, 1.0])
    along = np.cross(up, n)
    along /= np.linalg.norm(along)
    height = truth.points[on_wall] @ up
    band = np.abs(height - np.median(height)) < SLICE_CM / 200
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), width_ratios=(3, 1))
    colours = plt.get_cmap("tab20")
    for row, (label, pred) in enumerate(aligned.items()):
        points = pred[on_wall]
        views = view_of[on_wall]
        ok = np.isfinite(points).all(1)
        offset = 100 * (points @ n - d)
        means = [offset[ok & (views == v)].mean() for v in np.unique(views[ok])]
        q25, q50, q75 = np.percentile(offset[ok], [25, 50, 75])
        stats = (
            f"median {q50:.2f} cm, IQR {q75 - q25:.2f} cm, "
            f"std of view means {np.std(means):.2f} cm"
        )
        print(f"{label}: {ok.sum()} wall points, {stats}")
        sel = ok & band
        for v in np.unique(views[sel]):
            m = sel & (views == v)
            axes[row, 0].scatter(
                points[m] @ along,
                offset[m],
                s=0.3,
                color=colours(v % 20),
                rasterized=True,
            )
        axes[row, 0].axhline(0, color="black", lw=0.8)
        axes[row, 0].set_ylim(-SLICE_CM, SLICE_CM)
        axes[row, 0].set_ylabel("offset from the GT wall, cm")
        axes[row, 0].set_title(f"{label}: one colour per view; {stats}", fontsize=10)
        axes[row, 1].hist(
            offset[ok], bins=np.linspace(-SLICE_CM, SLICE_CM, 81), color="gray"
        )
        axes[row, 1].set_xlabel("offset, cm")
    axes[1, 0].set_xlabel("along the wall, m")
    fig.suptitle("Bedroom, the door wall seen from above (10 cm high band)")
    fig.tight_layout()
    fig.savefig(OUT / "e123a_bedroom_wall.jpg", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Draw both figures; see the module docstring."""
    context, aligned = outputs()
    error_figure(context["inputs"], aligned)
    wall_figure(context["inputs"], aligned)
    print(f"wrote {OUT}/e123a_bedroom_{{errors,wall}}.jpg")


if __name__ == "__main__":
    main()
