"""E102g: compare DSINE, MoGe-3, PPD, and Déjà View normals against GT on the bedroom.

For bedroom ai_006_007_cam_00 (20 views at 378 x 504):
  - GT normals: `closer_neighbor_normals` of `gt.depth` lifted through GT pinhole `views.intrinsics`.
  - Déjà View normals: `closer_neighbor_normals` of `dejaview_k16` lifted through its pinhole-fit rays.
  - PPD normals: `closer_neighbor_normals` of Pixel-Perfect Depth (per-view RANSAC `log(d + 1) = a p + b`
    fitted onto Déjà View's metric depth, and an oracle row fitted onto GT depth) lifted through
    Déjà View's pinhole-fit rays.
  - DSINE & MoGe-3 normals: rotated into the ray frame via `to_world` (axis signs fitted per view
    against Déjà View's depth normals) and back to the OpenCV camera frame (x right, y down, z forward).

Outputs:
  - `experiments/figures/e102g_normals_ai_006_007.jpg`: views 18, 0, 12, 6; RGB, GT, Déjà View,
    DSINE, MoGe-3, PPD (fitted to Déjà View).
  - `experiments/figures/e102g_normals_err_ai_006_007.jpg`: views 18, 0, 12, 6; angle to GT (0-60 deg)
    for Déjà View, DSINE, MoGe-3, PPD.
  - `experiments/results/e102g_normals.md`: angle quantiles (median, 75%, 90%, > 30 deg) over all
    20 views and views 18, 0, 12, 6.

  uv run python -m experiments.scripts.e102g_normals
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import Normalize
from sklearn.linear_model import RANSACRegressor

from src.analysis.scene_figures import (
    PRESENTATION_SCENE,
    PRESENTATION_VIEWS,
    SEQUENTIAL,
)
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry
from src.refinement.normals import closer_neighbor_normals, to_world

ANGLE_MAX = 60.0
FIT_PIXELS = 20_000
MIN_DEPTH = 1e-3
DEFAULT_PPD = Path("../../runs/e102c/ai_006_007_cam_00/ppd_raw.npz")
DEFAULT_SIM = Path("../../runs/e102b/ai_006_007_cam_00/similarity.npz")
OUT_NORMALS = Path("experiments/figures/e102g_normals_ai_006_007.jpg")
OUT_ERROR = Path("experiments/figures/e102g_normals_err_ai_006_007.jpg")
OUT_TABLE = Path("experiments/results/e102g_normals.md")


def ransac_line(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, float] | None:
    """Return (a, b) of RANSAC line y = a x + b (1000 trials), or None on failure."""
    assert x.shape == y.shape
    assert x.ndim == 1
    assert len(x) >= 2
    try:
        fit = RANSACRegressor(max_trials=1000, random_state=seed).fit(
            x[:, None], y[:, None]
        )
    except ValueError:
        return None
    line = fit.estimator_
    return float(line.coef_.item()), float(line.intercept_.item())


def fit_ppd_view(
    pred: np.ndarray, ref: np.ndarray, mask: np.ndarray, seed: int
) -> np.ndarray:
    """Fit raw PPD depth (H, W) onto metric reference depth via log(d + 1) = a p + b."""
    assert pred.shape == ref.shape
    assert pred.shape == mask.shape
    assert pred.ndim == 2
    assert mask.sum() >= 2
    assert np.isfinite(pred).all()
    assert (ref[mask] > 0).all()
    index = np.flatnonzero(mask)
    pick = np.random.default_rng(seed).choice(
        index, min(FIT_PIXELS, len(index)), replace=False
    )
    p = pred.ravel()[pick].astype(np.float64)
    target = np.log(ref.ravel()[pick].astype(np.float64) + 1.0)
    line = ransac_line(p, target, seed)
    a, b = line if line is not None and line[0] > 0 else (target.mean() / p.mean(), 0.0)
    out = np.exp(a * pred.astype(np.float64) + b) - 1.0
    out = np.clip(out, MIN_DEPTH, float(ref[mask].max()))
    assert np.isfinite(out).all()
    assert (out > 0).all()
    return out


def gt_camera_normals(
    depth: np.ndarray, intrinsics: np.ndarray
) -> tuple[torch.Tensor, np.ndarray]:
    """Return GT camera-frame unit normals (V, H, W, 3) and interior-valid pixel mask."""
    assert depth.ndim == 3
    assert intrinsics.shape == (len(depth), 3, 3)
    v_cnt, h, w = depth.shape
    valid = depth > 0
    safe_depth = np.where(valid, depth.astype(np.float64), 1e6)
    v_grid, u_grid = np.mgrid[0:h, 0:w] + 0.5
    hom = np.stack([u_grid, v_grid, np.ones_like(u_grid)], axis=-1)
    cam_pts = np.empty((v_cnt, h, w, 3), dtype=np.float64)
    for i in range(v_cnt):
        rays_cam = hom @ np.linalg.inv(intrinsics[i].astype(np.float64)).T
        cam_pts[i] = safe_depth[i, ..., None] * rays_cam
    normals = closer_neighbor_normals(torch.from_numpy(cam_pts))
    has_x = np.zeros_like(valid)
    has_x[:, :, 1:] |= valid[:, :, :-1]
    has_x[:, :, :-1] |= valid[:, :, 1:]
    has_y = np.zeros_like(valid)
    has_y[:, 1:, :] |= valid[:, :-1, :]
    has_y[:, :-1, :] |= valid[:, 1:, :]
    usable = valid & has_x & has_y
    assert normals.isfinite().all()
    return normals, usable


def align_predicted_normals(
    raw_cam: np.ndarray,
    c2w: np.ndarray,
    depth: torch.Tensor,
    rays: torch.Tensor,
    rot: torch.Tensor,
) -> tuple[torch.Tensor, list[str]]:
    """Orient predicted camera-frame normals to OpenCV camera frame via `to_world`."""
    assert raw_cam.shape[:3] == depth.shape
    assert raw_cam.shape[-1] == 3
    assert np.isfinite(raw_cam).all()
    worlds, signs = [], []
    for c, pose, d, r in zip(raw_cam, c2w, depth, rays, strict=True):
        w_n, sign = to_world(c, pose, d, r)
        worlds.append(w_n)
        signs.append(sign)
    world_n = torch.stack(worlds)
    cam_n = torch.einsum("vhwi,vij->vhwj", world_n, rot)
    cam_n = cam_n / cam_n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    assert cam_n.isfinite().all()
    return cam_n, signs


def normal_angles_deg(n: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """Return angular error in degrees (V, H, W) between unit normal fields."""
    assert n.shape == gt.shape
    assert n.shape[-1] == 3
    cross = torch.linalg.cross(n, gt, dim=-1).norm(dim=-1)
    dot = (n * gt).sum(-1)
    deg = torch.rad2deg(torch.atan2(cross, dot)).numpy()
    assert np.isfinite(deg).all()
    return deg


def colours(n: np.ndarray) -> np.ndarray:
    """RGB of camera-frame normals (x right, y down, z forward): right, up, toward."""
    return np.clip((n * np.array([1.0, -1.0, -1.0]) + 1.0) / 2.0, 0.0, 1.0)


def summary_stats(angle: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Return median, 75%, 90% angle (deg) and share > 30 deg on masked pixels."""
    vals = angle[mask]
    q50, q75, q90 = np.quantile(vals, [0.5, 0.75, 0.9])
    return {
        "median": float(q50),
        "p75": float(q75),
        "p90": float(q90),
        "gt30": float((vals > 30.0).mean()),
    }


def main() -> None:
    """Visualize and quantitatively score bedroom normals against GT depth normals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs/eval_hypersim.yaml"))
    parser.add_argument("--scene", default=PRESENTATION_SCENE)
    parser.add_argument("--ppd", type=Path, default=DEFAULT_PPD)
    parser.add_argument("--similarity", type=Path, default=DEFAULT_SIM)
    parser.add_argument("--seed", type=int, default=666)
    args = parser.parse_args()

    raw = yaml.safe_load(args.cfg.read_text())
    folder = Path(raw["root"]) / args.scene
    views_name = raw["views"]
    backbone = raw["backbone"]
    views = Views.load(folder / f"{views_name}.npz")
    gt = GroundTruth.load(folder / f"gt_{views_name}.npz")
    geometry = Geometry.load(folder / f"{backbone}_{views_name}.npz")
    scene = scene_from_geometry(geometry)
    rot = scene.rotation.double()
    rays = scene.rays.double()
    depth = scene.depth.double()

    gt_normals, usable = gt_camera_normals(gt.depth, views.intrinsics)
    valid_gt = gt.depth > 0

    world_deja = points_from_rays(depth, rays)
    cam_deja = torch.einsum(
        "vhwi,vij->vhwj", world_deja - scene.center.double()[:, None, None], rot
    )
    n_deja = closer_neighbor_normals(cam_deja)

    dsine_raw = np.load(folder / f"dsine_{views_name}.npz")["normals"]
    moge_raw = np.load(folder / f"moge3_{views_name}.npz")["normals"]
    n_dsine, dsine_signs = align_predicted_normals(
        dsine_raw, geometry.cam_to_world, depth, rays, rot
    )
    n_moge, moge_signs = align_predicted_normals(
        moge_raw, geometry.cam_to_world, depth, rays, rot
    )

    assert args.ppd.exists(), f"missing PPD raw output: {args.ppd}"
    ppd_raw = np.load(args.ppd)["depth"]
    assert ppd_raw.shape == depth.shape
    to_metre = float(np.load(args.similarity)["scale"])
    deja_np = depth.numpy()
    gt_np = gt.depth.astype(np.float64)
    ppd_deja = np.stack(
        [
            fit_ppd_view(ppd_raw[v], to_metre * deja_np[v], valid_gt[v], args.seed + v)
            for v in range(len(deja_np))
        ]
    )
    ppd_gt = np.stack(
        [
            fit_ppd_view(
                ppd_raw[v],
                np.where(valid_gt[v], gt_np[v], 1.0),
                valid_gt[v],
                args.seed + v,
            )
            for v in range(len(deja_np))
        ]
    )
    world_ppd_deja = points_from_rays(torch.from_numpy(ppd_deja / to_metre), rays)
    cam_ppd_deja = torch.einsum(
        "vhwi,vij->vhwj", world_ppd_deja - scene.center.double()[:, None, None], rot
    )
    n_ppd_deja = closer_neighbor_normals(cam_ppd_deja)

    world_ppd_gt = points_from_rays(torch.from_numpy(ppd_gt / to_metre), rays)
    cam_ppd_gt = torch.einsum(
        "vhwi,vij->vhwj", world_ppd_gt - scene.center.double()[:, None, None], rot
    )
    n_ppd_gt = closer_neighbor_normals(cam_ppd_gt)

    methods = {
        "Déjà View (closer-neighbor)": n_deja,
        "DSINE": n_dsine,
        "MoGe-3": n_moge,
        "PPD (fitted to Déjà View)": n_ppd_deja,
        "PPD (fitted to GT, oracle)": n_ppd_gt,
    }
    angles = {k: normal_angles_deg(v, gt_normals) for k, v in methods.items()}
    for name, ang in angles.items():
        s = summary_stats(ang, usable)
        assert s["median"] < 45.0, f"{name} median angle {s['median']:.1f} deg too high"

    print(f"DSINE signs picked: {sorted(set(dsine_signs))}")
    print(f"MoGe-3 signs picked: {sorted(set(moge_signs))}")

    lines = [
        f"# E102g: Normals vs GT depth (`{args.scene}`, 20 views, interior valid pixels)",
        "",
        f"- DSINE `to_world` signs: `{sorted(set(dsine_signs))}`",
        f"- MoGe-3 `to_world` signs: `{sorted(set(moge_signs))}`",
        f"- PPD scale reference (`to_metre`): `{to_metre:.6f}`",
        "",
        "| Method | Views | Median (deg) | 75% (deg) | 90% (deg) | Share > 30 deg |",
        "|---|---|---|---|---|---|",
    ]
    for name, ang in angles.items():
        all_s = summary_stats(ang, usable)
        lines.append(
            f"| {name} | all 20 | {all_s['median']:.2f} | {all_s['p75']:.2f} | "
            f"{all_s['p90']:.2f} | {all_s['gt30']:.3f} |"
        )
        pres_mask = np.zeros_like(usable)
        pres_mask[list(PRESENTATION_VIEWS)] = usable[list(PRESENTATION_VIEWS)]
        pres_s = summary_stats(ang, pres_mask)
        lines.append(
            f"| {name} | 18, 0, 12, 6 | {pres_s['median']:.2f} | {pres_s['p75']:.2f} | "
            f"{pres_s['p90']:.2f} | {pres_s['gt30']:.3f} |"
        )
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Figure 1: side-by-side normal maps
    cols = [
        ("image", None),
        ("GT depth\n(closer neighbor)", gt_normals),
        ("Déjà View depth\n(closer neighbor)", n_deja),
        ("DSINE", n_dsine),
        ("MoGe-3", n_moge),
        ("PPD depth\n(closer neighbor)", n_ppd_deja),
    ]
    views_idx = PRESENTATION_VIEWS
    fig, axes = plt.subplots(
        len(views_idx),
        len(cols),
        figsize=(14.5, 1.95 * len(views_idx) + 1.0),
        layout="constrained",
    )
    for row, v in zip(axes, views_idx, strict=True):
        row[0].imshow(views.images[v])
        for ax, (_title, field) in zip(row[1:], cols[1:], strict=True):
            assert field is not None
            ax.imshow(colours(field[v].numpy()))
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"view {v}", fontsize=9)
    for ax, (title, _field) in zip(axes[0], cols, strict=True):
        ax.set_title(title, fontsize=9)
    fig.suptitle(
        f"Bedroom {args.scene}: camera-frame normals (red right, green up, blue toward camera)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    OUT_NORMALS.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_NORMALS, dpi=140)
    plt.close(fig)
    print(f"wrote {OUT_NORMALS}")

    # Figure 2: angular error to GT normals (0-60 deg)
    err_cols = [
        ("Déjà View", "Déjà View (closer-neighbor)"),
        ("DSINE", "DSINE"),
        ("MoGe-3", "MoGe-3"),
        ("PPD", "PPD (fitted to Déjà View)"),
    ]
    fig, axes = plt.subplots(
        len(views_idx),
        len(err_cols) + 1,
        figsize=(12.2, 1.95 * len(views_idx) + 1.2),
        layout="constrained",
    )
    im = None
    for row, v in zip(axes, views_idx, strict=True):
        row[0].imshow(views.images[v])
        for ax, (_short, key) in zip(row[1:], err_cols, strict=True):
            im = ax.imshow(
                angles[key][v], cmap=SEQUENTIAL, norm=Normalize(0, ANGLE_MAX)
            )
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"view {v}", fontsize=9)
    axes[0, 0].set_title("image", fontsize=9)
    for ax, (short, key) in zip(axes[0, 1:], err_cols, strict=True):
        s = summary_stats(angles[key], usable)
        ax.set_title(
            f"{short} vs GT\nmed {s['median']:.1f}° / 90% {s['p90']:.1f}°", fontsize=9
        )
    assert im is not None
    fig.colorbar(
        im,
        ax=axes[:, 1:],
        location="bottom",
        shrink=0.5,
        label=f"angle to GT depth normals (deg, capped at {ANGLE_MAX:g}°)",
    )
    fig.suptitle(
        f"Bedroom {args.scene}: normal angle error against GT depth normals (all-20-view stats in titles)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.savefig(OUT_ERROR, dpi=140)
    plt.close(fig)
    print(f"wrote {OUT_ERROR}")


if __name__ == "__main__":
    main()
