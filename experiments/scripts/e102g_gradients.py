"""E102g: visualize tangent and pixel-perfect multi-view gradients on the bedroom.

For bedroom ai_006_007_cam_00 (20 views at 378 x 504, depth scaled to metres by Déjà View's
Umeyama fit onto GT), using GT `closer_neighbor_normals` as the target normal field:
  1. Horizontal tangent gradient: ∂(0.5 * sum c_x^2) / ∂D  (m^-1),
     where c_x = n_GT . t_x / |t_x| and t_x is the closer horizontal neighbor tangent.
  2. Vertical tangent gradient: ∂(0.5 * sum c_y^2) / ∂D  (m^-1),
     where c_y = n_GT . t_y / |t_y| and t_y is the closer vertical neighbor tangent.
  3. Multi-view gradient: start from NaN, reproject every view s into every view t != s
     at rounded pixel centres (pixel-perfect, no splat radius), compute (D_t - z_reproj),
     keep the entry with smallest |D_t - z_reproj| per target pixel, then fill NaN with 0 (m).
  4. Combined gradient: g_mv + lambda_t * (g_x + g_y) with top 50% confidence pixels pinned to 0.

Sign convention throughout: > 0 means depth is too large (decrease D), < 0 means increase D.

  uv run python -m experiments.scripts.e102g_gradients
"""

import argparse
import time
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import TwoSlopeNorm

from experiments.scripts.e102g_normals import gt_camera_normals
from src.analysis.filters import keep_top, ranks
from src.analysis.scene_figures import (
    DIVERGING,
    PRESENTATION_SCENE,
    PRESENTATION_VIEWS,
)
from src.evaluation.labeled import align_output, ground_truth_cloud
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry
from src.refinement.normals import closer_tangents

OUT_FIG = Path("experiments/figures/e102g_gradients_ai_006_007.jpg")
OUT_MD = Path("experiments/results/e102g_gradients.md")


def tangent_gradients(
    depth: torch.Tensor, rays_cam: torch.Tensor, target_normals: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (gx, gy) = ∂(0.5 * sum c_x^2)/∂D and ∂(0.5 * sum c_y^2)/∂D in depth units^-1."""
    assert depth.ndim == 3
    assert rays_cam.shape == (*depth.shape, 3)
    assert target_normals.shape == (*depth.shape, 3)
    assert depth.dtype == rays_cam.dtype == target_normals.dtype == torch.float64
    assert torch.isfinite(depth).all()
    assert (depth > 0).all()

    d_var = depth.detach().clone()
    d_var.requires_grad = True
    pts = d_var[..., None] * rays_cam
    tx, ty = closer_tangents(pts)
    cx = (target_normals * tx).sum(-1) / tx.norm(dim=-1).clamp_min(1e-12)
    cy = (target_normals * ty).sum(-1) / ty.norm(dim=-1).clamp_min(1e-12)
    gx = torch.autograd.grad(0.5 * (cx**2).sum(), d_var, retain_graph=True)[0].detach()
    gy = torch.autograd.grad(0.5 * (cy**2).sum(), d_var)[0].detach()
    assert torch.isfinite(gx).all()
    assert torch.isfinite(gy).all()
    return gx, gy


def multiview_gradient(
    depth: torch.Tensor,
    rays_world_dir: torch.Tensor,
    center: torch.Tensor,
    rotation: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (g_mv, hit_mask) via exact pixel-perfect all-pairs reprojection (min |D - z_reproj|)."""
    assert depth.ndim == 3
    v_cnt, h, w = depth.shape
    assert rays_world_dir.shape == (v_cnt, h, w, 3)
    assert center.shape == (v_cnt, 3)
    assert rotation.shape == (v_cnt, 3, 3)
    assert k.shape == (v_cnt, 3, 3)
    assert depth.dtype == torch.float64
    assert torch.isfinite(depth).all()
    assert (depth > 0).all()

    device = depth.device
    x_w = (center[:, None, None, :] + depth[..., None] * rays_world_dir).reshape(
        v_cnt, h * w, 3
    )
    best_abs = torch.full(
        (v_cnt, h * w), float("inf"), dtype=torch.float64, device=device
    )
    best_diff = torch.full(
        (v_cnt, h * w), float("nan"), dtype=torch.float64, device=device
    )

    for s in range(v_cnt):
        pts_s = x_w[s]
        for t in range(v_cnt):
            if s == t:
                continue
            pc = (pts_s - center[t]) @ rotation[t]
            z = pc[:, 2]
            valid = z > 1e-4
            if not valid.any():
                continue
            pc, z = pc[valid], z[valid]
            u = torch.round(k[t, 0, 0] * pc[:, 0] / z + k[t, 0, 2]).long()
            v = torch.round(k[t, 1, 1] * pc[:, 1] / z + k[t, 1, 2]).long()
            inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if not inb.any():
                continue
            u, v, z = u[inb], v[inb], z[inb]
            idx = v * w + u
            diff = depth[t, v, u] - z
            adiff = diff.abs()
            cur_min = best_abs[t].clone()
            cur_min.scatter_reduce_(0, idx, adiff, reduce="amin", include_self=True)
            is_min = (adiff < best_abs[t, idx]) & (adiff == cur_min[idx])
            best_abs[t] = cur_min
            best_diff[t, idx[is_min]] = diff[is_min]

    hit_mask = (~torch.isnan(best_diff)).reshape(v_cnt, h, w).cpu()
    g_mv = torch.nan_to_num(best_diff.reshape(v_cnt, h, w), nan=0.0).cpu()
    assert torch.isfinite(g_mv).all()
    return g_mv, hit_mask


def combined_gradient(
    gx: np.ndarray,
    gy: np.ndarray,
    g_mv: np.ndarray,
    conf: np.ndarray,
    hit_mask: np.ndarray,
    pin_fraction: float = 0.5,
    lambda_t: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Combine multi-view and tangent gradients, zeroing the top `pin_fraction` confidence pixels."""
    assert gx.shape == gy.shape == g_mv.shape == conf.shape == hit_mask.shape
    assert 0.0 <= pin_fraction <= 1.0
    pinned = keep_top(ranks(conf), pin_fraction)
    g_tan = gx + gy
    if lambda_t is None:
        unpinned_hit = ~pinned & hit_mask
        assert unpinned_hit.any()
        tan_med = float(np.median(np.abs(g_tan[~pinned])))
        assert tan_med > 0
        lambda_t = float(np.median(np.abs(g_mv[unpinned_hit]))) / tan_med
    assert np.isfinite(lambda_t)
    assert lambda_t >= 0.0
    g_comb = np.where(pinned, 0.0, g_mv + lambda_t * g_tan)
    assert np.isfinite(g_comb).all()
    return g_comb, pinned, lambda_t


def _quantiles_str(arr: np.ndarray, mask: np.ndarray | None = None) -> str:
    vals = np.abs(arr if mask is None else arr[mask]).ravel()
    qs = np.quantile(vals, [0.5, 0.75, 0.9, 0.95, 0.99])
    return " | ".join(f"{q:.4f}" for q in qs)


def _round_scale(val: float) -> float:
    for step in (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0):
        if val <= step * 5:
            return float(np.ceil(val / step) * step)
    return float(np.ceil(val / 50.0) * 50.0)


def main() -> None:
    """Compute and plot tangent, multi-view, and combined gradients on the bedroom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs/eval_hypersim.yaml"))
    parser.add_argument("--scene", default=PRESENTATION_SCENE)
    parser.add_argument("--pin-fraction", type=float, default=0.5)
    parser.add_argument("--lambda-t", type=float, default=None)
    args = parser.parse_args()

    raw = yaml.safe_load(args.cfg.read_text())
    folder = Path(raw["root"]) / args.scene
    views_name, backbone = raw["views"], raw["backbone"]
    views = Views.load(folder / f"{views_name}.npz")
    gt = GroundTruth.load(folder / f"gt_{views_name}.npz")
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    scene = scene_from_geometry(Geometry.load(folder / f"{backbone}_{views_name}.npz"))

    deja_w = points_from_rays(scene.depth.double(), scene.rays.double()).numpy()
    _, _, sim = align_output(truth, deja_w)
    s_m = float(np.cbrt(np.linalg.det(sim[:3, :3])))
    depth_m = scene.depth.double() * s_m

    gt_n, _ = gt_camera_normals(gt.depth, views.intrinsics)
    rot = scene.rotation.double()
    rays_cam = torch.einsum("vhwi,vij->vhwj", scene.rays.double()[..., 3:], rot)

    t0 = time.perf_counter()
    gx_t, gy_t = tangent_gradients(depth_m, rays_cam, gt_n)
    t_tan = time.perf_counter() - t0

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    g_mv_t, hit_t = multiview_gradient(
        depth_m.to(dev),
        scene.rays.double()[..., 3:].to(dev),
        (scene.center.double() * s_m).to(dev),
        rot.to(dev),
        scene.k.double().to(dev),
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_mv = time.perf_counter() - t0

    gx = gx_t.numpy()
    gy = gy_t.numpy()
    g_mv = g_mv_t.numpy()
    hit_mask = hit_t.numpy()
    conf = scene.conf.double().numpy()
    g_comb, pinned, lambda_t = combined_gradient(
        gx, gy, g_mv, conf, hit_mask, args.pin_fraction, args.lambda_t
    )

    err_gt = depth_m.numpy() - gt.depth.astype(np.float64)
    unpinned = ~pinned
    hit_share = float(hit_mask.mean())

    lines = [
        f"# E102g: Tangent & multi-view gradients (`{args.scene}`, 20 views, 378 x 504)",
        "",
        f"- Depth scale to metres (`Umeyama`): `{s_m:.6f}`",
        f"- Tangent gradients runtime (CPU autograd): `{t_tan:.3f} s`",
        f"- Multi-view gradient runtime ({dev.type}): `{t_mv:.3f} s`",
        f"- Multi-view hit share (non-NaN pixels): `{hit_share:.4f}` (`{1 - hit_share:.4f}` NaN -> 0)",
        f"- Confidence pin fraction: `{args.pin_fraction:.2f}` (exact share `{pinned.mean():.4f}`)",
        f"- Balance weight `lambda_t`: `{lambda_t:.6e} m^2`",
        "",
        "| Gradient | Subset | p50 | p75 | p90 | p95 | p99 | Sign agree w/ (D - D_gt) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, arr, subset in [
        ("g_x (m^-1)", gx, None),
        ("g_y (m^-1)", gy, None),
        ("g_x + g_y (m^-1)", gx + gy, unpinned),
        ("g_mv (cm)", g_mv * 100.0, hit_mask),
        ("g_mv (cm, unpinned & hit)", g_mv * 100.0, unpinned & hit_mask),
        ("g_comb (cm, unpinned)", g_comb * 100.0, unpinned),
    ]:
        m = np.ones_like(hit_mask) if subset is None else subset
        nz = m & (np.abs(arr) > 1e-9)
        agree = float((np.sign(arr[nz]) == np.sign(err_gt[nz])).mean())
        lines.append(
            f"| {label} | {m.mean():.3f} | {_quantiles_str(arr, m)} | {agree:.4f} |"
        )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    vmax_t = _round_scale(
        float(np.quantile(np.abs(np.concatenate([gx.ravel(), gy.ravel()])), 0.95))
    )
    vmax_mv = _round_scale(float(np.quantile(np.abs(g_mv * 100.0), 0.95)))
    norm_t = TwoSlopeNorm(vmin=-vmax_t, vcenter=0.0, vmax=vmax_t)
    norm_mv = TwoSlopeNorm(vmin=-vmax_mv, vcenter=0.0, vmax=vmax_mv)

    views_idx = PRESENTATION_VIEWS
    cols = [
        ("image", None, None),
        ("horizontal tangent grad\n∂(0.5 c_x²)/∂D (m⁻¹)", gx, norm_t),
        ("vertical tangent grad\n∂(0.5 c_y²)/∂D (m⁻¹)", gy, norm_t),
        ("multi-view grad\nD - z_reproj (cm)", g_mv * 100.0, norm_mv),
        (
            f"combined grad (cm)\ntop {args.pin_fraction:.0%} conf = 0 (λ_t={lambda_t:.1e})",
            g_comb * 100.0,
            norm_mv,
        ),
    ]
    fig, axes = plt.subplots(
        len(views_idx),
        len(cols),
        figsize=(14.5, 1.95 * len(views_idx) + 1.4),
        layout="constrained",
    )
    im_t = im_mv = None
    for row, v in zip(axes, views_idx, strict=True):
        row[0].imshow(views.images[v])
        for j, (ax, (_title, field, norm)) in enumerate(
            zip(row[1:], cols[1:], strict=True), start=1
        ):
            assert field is not None
            assert norm is not None
            im = ax.imshow(field[v], cmap=DIVERGING, norm=norm, interpolation="nearest")
            if j <= 2:
                im_t = im
            else:
                im_mv = im
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"view {v}", fontsize=9)

    for ax, (title, _field, _norm) in zip(axes[0], cols, strict=True):
        ax.set_title(title, fontsize=8.5)

    assert im_t is not None
    assert im_mv is not None
    fig.colorbar(
        im_t,
        ax=axes[:, 1:3],
        location="bottom",
        shrink=0.75,
        label=f"tangent gradient (m⁻¹, ±{vmax_t:g}; red > 0: decrease D, blue < 0: increase D)",
    )
    fig.colorbar(
        im_mv,
        ax=axes[:, 3:5],
        location="bottom",
        shrink=0.75,
        label=f"depth nudge (cm, ±{vmax_mv:g}; MV hit {hit_share:.1%}, NaN -> 0; red > 0: decrease D)",
    )
    fig.suptitle(
        f"Bedroom {args.scene}: GT-normal tangent gradients, pixel-perfect multi-view gradient, and combined gradient (top 50% conf pinned to 0)",
        x=0.01,
        ha="left",
        fontsize=9.5,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=140)
    plt.close(fig)
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
