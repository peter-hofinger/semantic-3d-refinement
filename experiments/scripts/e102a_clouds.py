"""E102a: the bedroom's point clouds, ground truth against Déjà View and the adjustment.

Bedroom ai_006_007 (dev), the fused cloud of all 20 views on the pixels with ground
truth (the scored pixels), each point in its pixel's RGB, splatted one pixel each with
a z-buffer from a virtual camera behind view 18, tilted down (the camera and renderer
of E98a's slide figures, `e98a_tum_figures`, restated here).
Panels: the ground truth; Déjà View; Déjà View with the lowest `--drop` of each view's
confidence removed (not dense, shown for reference: it trades completeness for
accuracy); Déjà View after the adjustment (`--arm`). Every cloud is moved onto the
ground truth by its own Umeyama fit on its kept pixels, as `scene_eval` scores, and
its accuracy, completeness and Chamfer are the evaluation's.

  uv run python -m experiments.scripts.e102a_clouds --run runs/e102a_photo_ba-<time>
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from experiments.scripts.e102a_run import BEDROOM, lift, load_scene, score
from src.evaluation.labeled import (
    LabeledCloud,
    align_output,
    ground_truth_cloud,
    umeyama,
)
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import scene_from_geometry

BLUE, CHARCOAL, DARK, MID, GRID = "#0065BD", "#222222", "#444444", "#888888", "#E8E8E8"
FIGURES = Path("experiments/figures")
RENDER_VIEW, TILT_DEG, BACK, HFOV_DEG = 18, 25.0, 2.0, 70.0
CLOUD_PX = (870, 696)
mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]


def virtual_camera(
    points: np.ndarray, rays: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return a camera (centre, rows right/down/forward) behind view 18, tilted down.

    It looks at the cloud's median along view 18's optical axis turned TILT_DEG towards
    the floor, from BACK times view 18's distance to that point.
    """
    h, w = rays.shape[1:3]
    centre = rays[RENDER_VIEW, h // 2, w // 2, :3]
    forward = rays[RENDER_VIEW, h // 2, w // 2, 3:]
    forward = forward / np.linalg.norm(forward)
    down = rays[RENDER_VIEW, -1, w // 2, 3:] - rays[RENDER_VIEW, 0, w // 2, 3:]
    down = down - (down @ forward) * forward
    down = down / np.linalg.norm(down)
    tilt = np.deg2rad(TILT_DEG)
    forward, down = (
        np.cos(tilt) * forward + np.sin(tilt) * down,
        np.cos(tilt) * down - np.sin(tilt) * forward,
    )
    target = np.median(points, 0)
    camera = target - BACK * np.linalg.norm(target - centre) * forward
    rot = np.stack([np.cross(down, forward), down, forward])
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)
    return camera, rot


def render(
    points: np.ndarray, colors: np.ndarray, camera: tuple, size: tuple[int, int]
) -> np.ndarray:
    """Return a (w, h) image of the points, one-pixel splats, nearest on top."""
    w, h = size
    centre, rot = camera
    p = (points - centre) @ rot.T
    front = p[:, 2] > 1e-3
    p, colors = p[front], colors[front]
    f = (w / 2) / np.tan(np.deg2rad(HFOV_DEG) / 2)
    u = np.round(f * p[:, 0] / p[:, 2] + w / 2).astype(int)
    v = np.round(f * p[:, 1] / p[:, 2] + h / 2).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    order = np.argsort(-p[inside, 2])
    image = np.full((h, w, 3), 0xE6 / 255)
    image[v[inside][order], u[inside][order]] = colors[inside][order]
    return image


def cloud_grid(panels: list, out: Path, note: str, iw: float = 2.92) -> None:
    """Draw (title, colour, subtitle, image) panels in one row, headers above, 300 dpi."""
    gap, x0, head = 0.1, 0.07, 0.62
    foot = 0.15 + 0.15 * (note.count("\n") + 1)
    ih = iw * CLOUD_PX[1] / CLOUD_PX[0]
    n = len(panels)
    w, h = 2 * x0 + n * iw + (n - 1) * gap, head + ih + foot
    fig = plt.figure(figsize=(w, h))
    for i, (title, color, sub, image) in enumerate(panels):
        ax = fig.add_axes(((x0 + i * (iw + gap)) / w, foot / h, iw / w, ih / h))
        ax.imshow(image, interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRID)
        kw = {"transform": ax.transAxes, "ha": "center", "va": "bottom"}
        ax.text(
            0.5,
            1.0 + 0.27 / ih,
            title,
            fontsize=12,
            fontweight="bold",
            color=color,
            **kw,
        )
        ax.text(0.5, 1.0 + 0.05 / ih, sub, fontsize=9.5, color="#555555", **kw)
    fig.text(
        x0 / w, 0.06 / h, note, fontsize=8.5, color="#666666", ha="left", va="bottom"
    )
    fig.savefig(out, dpi=300)
    print(out, f"{w:.2f} x {h:.2f} in")


def cut_scores(
    truth: LabeledCloud, points: np.ndarray, kept: np.ndarray
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return the cut's scores, its aligned scored points and which GT pixels have one."""
    cut = np.where(kept[..., None], points, np.nan)
    aligned, _, _ = align_output(truth, cut)
    rows = np.isfinite(aligned).all(1)
    return score(truth, cut), aligned[rows], rows


def main() -> None:
    """Draw the bedroom's four clouds into experiments/figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", default="+ edge term (the method)")
    parser.add_argument("--drop", type=float, default=0.5)
    args = parser.parse_args()
    summary = yaml.safe_load((args.run / "run.yaml").read_text())
    raw = summary["config"]
    results = np.load(args.run / "results.npz")
    folder = Path(raw["root"]) / BEDROOM
    views = Views.load(folder / f"{raw['views']}.npz")
    gt = GroundTruth.load(folder / f"gt_{raw['views']}.npz")
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    inputs, lifted = load_scene(raw, BEDROOM, torch.device("cpu"))
    valid = truth.pixels
    rgb = views.images[valid] / 255.0
    key = f"{BEDROOM}/{args.arm}"
    ba = lift(
        torch.from_numpy(results[f"{key}/depth"]),
        torch.from_numpy(results[f"{key}/k"]),
        torch.from_numpy(results[f"{key}/cam_to_world"]),
    )
    raw_points = lifted["points"]
    confidence = inputs.confidence.numpy()
    floor = np.quantile(confidence.reshape(len(confidence), -1), args.drop, axis=1)
    thresholded = confidence >= floor[:, None, None]
    everything = np.ones(valid.shape, bool)

    geometry = scene_from_geometry(
        Geometry.load(folder / f"{raw['backbone']}_{raw['views']}.npz")
    )
    rays = geometry.rays.double().numpy()
    pred = raw_points[valid]
    centre, rot = virtual_camera(pred, rays)
    scale, rotation, translation = umeyama(pred, truth.points)
    camera = (scale * rotation @ centre + translation, rot @ rotation.T)

    panels = [
        (
            "Ground truth",
            CHARCOAL,
            "Hypersim, same pixels",
            render(truth.points, rgb, camera, CLOUD_PX),
        )
    ]
    cuts = [
        ("Déjà View", MID, raw_points, everything),
        (
            f"Déjà View, confidence ≥ {args.drop:.0%} quantile",
            DARK,
            raw_points,
            thresholded,
        ),
        ("Déjà View + photometric BA", BLUE, ba, everything),
    ]
    for title, color, points, kept in cuts:
        scores, aligned, rows = cut_scores(truth, points, kept)
        share = kept[valid].mean()
        sub = (
            f"{scores['chamfer_cm']:.2f} cm (acc {scores['accuracy_cm']:.2f}, "
            f"comp {scores['completeness_cm']:.2f}) · kept {share:.0%}"
        )
        panels.append((title, color, sub, render(aligned, rgb[rows], camera, CLOUD_PX)))
        print(f"{title}: {sub}")
    cloud_grid(
        panels,
        FIGURES / "e102a_bedroom_clouds.jpg",
        "Bedroom ai_006_007 (dev), 20 views fused, point colour = pixel RGB; each cloud aligned to the "
        "ground truth by its own Umeyama fit,\nscores as `scene_eval`. Confidence panel: lowest "
        f"{args.drop:.0%} of each view's Déjà View confidence removed, not dense. BA: E102a's method, "
        "one run (seed 0).",
    )


if __name__ == "__main__":
    main()
