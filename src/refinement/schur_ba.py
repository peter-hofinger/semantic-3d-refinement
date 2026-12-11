"""Precision-weighted Schur-complement joint BA and dense depth solve (E102s).

Backbone-independent two-stage 2nd-order refinement on cycle-checked, 2x2 precision-
weighted RoMa v2 correspondences (`GridMatches`), using no backbone confidence and no
shared-camera assumption:

1. Joint pose and matched-pixel log-depth Levenberg-Marquardt with Schur elimination of
   depths (Triggs et al. 2000):

     E_1 = sum_m rho_c(r_m^T L_m r_m) + sum_p rho_c((d_p - d_p^0)^2 / sigma_a^2)

   with view 0's pose fixed as the gauge and exact analytic SE(3) / depth Jacobians.
2. Full-resolution dense depth solve at fixed Stage-1 cameras by IRLS Gauss-Newton
   with Jacobi-preconditioned Conjugate Gradients:

     E_2(delta) = sum_m rho_c(r_m^T L_m r_m) + sum_u rho_c(delta_u^2 / sigma_a^2)
                  + sum_(u,v) w_uv (delta_u - delta_v)^2 / (2 sigma_g^2)

   where log D = d^0 + delta and w_uv = exp(-|I_u - I_v|^2 / (2 sigma_I^2)).
"""

import dataclasses
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.refinement.cameras import (
    Cameras,
    covisibility,
    covisible_pairs,
    pixels,
    se3_exp,
)
from src.refinement.map_ba import cauchy, prune_matches
from src.refinement.roma_matches import GridMatches, cached_grid_matches

NEAR = 1e-3
BEHIND_MAX = 0.01
REL_TOL = 1e-5


@dataclasses.dataclass(frozen=True)
class SchurBAConfig:
    """Hyperparameters for two-stage precision-weighted Schur BA."""

    covis_min: float = 0.10
    covis_depth: float = 0.10
    stride: int = 2
    overlap_min: float = 0.5
    cycle_px: float = 1.5
    precision_min: float = 0.1
    precision_max: float = 10.0
    max_neighbors: int = 0
    c_reproj: float = 3.0
    sigma_anchor: float = 0.08
    anchor_kind: str = "cauchy"
    sigma_smooth: float = 0.005
    sigma_image: float = 0.05
    lm_iters: int = 20
    gn_iters: int = 10
    cg_iters: int = 50
    cg_tol: float = 1e-4
    step_max: float = 0.5
    delta_max: float = 2.0
    use_stage1: bool = True
    use_precision: bool = True
    use_anchor: bool = True
    use_smooth: bool = True
    use_edge_weight: bool = True


class ViewMatches(NamedTuple):
    """Outgoing matches of one source view, grouped by source pixel and target."""

    source_view: int
    unique_src: Tensor  # (N_i,) int64 flat pixel index in 0..H*W-1
    local_idx: Tensor  # (M_i,) int64 index into unique_src
    target_views: tuple[int, ...]
    slices: tuple[tuple[int, int], ...]
    u_j: Tensor  # (M_i, 2) float32 normalized target coordinates
    precision: Tensor  # (M_i, 3) float32 (p00, p01, p11)


def group_matches(
    matches: GridMatches, views: int, device: torch.device
) -> list[ViewMatches]:
    """Group directed GridMatches by source view and target view on `device`."""
    counts = matches.counts.tolist()
    pairs = matches.pairs.tolist()
    offsets = np.cumsum([0, *counts])
    by_src: dict[int, list[tuple[int, int, int]]] = {v: [] for v in range(views)}
    for idx, (i, j) in enumerate(pairs):
        by_src[i].append((j, int(offsets[idx]), int(offsets[idx + 1])))

    grouped: list[ViewMatches] = []
    for i in range(views):
        entries = by_src[i]
        if not entries:
            empty_l = torch.empty(0, dtype=torch.int64, device=device)
            grouped.append(
                ViewMatches(
                    i,
                    empty_l,
                    empty_l,
                    (),
                    (),
                    torch.empty(0, 2, dtype=torch.float32, device=device),
                    torch.empty(0, 3, dtype=torch.float32, device=device),
                )
            )
            continue
        src_parts = [matches.source[a:b] for _, a, b in entries]
        uj_parts = [matches.u_j[a:b] for _, a, b in entries]
        pr_parts = [matches.precision[a:b] for _, a, b in entries]
        all_src = torch.cat(src_parts).long().to(device)
        unique_src, local_idx = torch.unique(all_src, sorted=True, return_inverse=True)
        slices: list[tuple[int, int]] = []
        cursor = 0
        for part in src_parts:
            n = len(part)
            slices.append((cursor, cursor + n))
            cursor += n
        grouped.append(
            ViewMatches(
                i,
                unique_src,
                local_idx,
                tuple(j for j, _, _ in entries),
                tuple(slices),
                torch.cat(uj_parts).float().to(device),
                torch.cat(pr_parts).float().to(device),
            )
        )
    return grouped


def hat(v: Tensor) -> Tensor:
    """Return skew-symmetric matrices (..., 3, 3) of vectors (..., 3)."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(
        *v.shape[:-1], 3, 3
    )


def anchor_cost_and_weight(gap: Tensor, cfg: SchurBAConfig) -> tuple[Tensor, Tensor]:
    """Return per-pixel anchor energy and IRLS diagonal weight for `gap`."""
    if not cfg.use_anchor:
        zeros = torch.zeros_like(gap)
        return zeros, zeros
    assert cfg.anchor_kind in {"cauchy", "l2"}, cfg.anchor_kind
    assert cfg.sigma_anchor > 0, cfg.sigma_anchor
    inv_s2 = 1.0 / (cfg.sigma_anchor * cfg.sigma_anchor)
    if cfg.anchor_kind == "l2":
        return 0.5 * inv_s2 * gap * gap, torch.full_like(gap, inv_s2)
    q = (gap * gap) * inv_s2
    c = cfg.c_reproj
    return cauchy(q, c), inv_s2 / (1.0 + q / (c * c))


def reproj_residuals_and_jacs(  # noqa: PLR0913, PLR0917 - analytic pose-depth match kernel
    cameras: Cameras,
    i: int,
    j: int,
    src_flat: Tensor,
    d_src: Tensor,
    u_j: Tensor,
    height: int,
    width: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return residual r (M,2), Jacobians (J_d, J_i, J_j), and front mask (M,)."""
    dtype = d_src.dtype
    k_i = cameras.k[i].to(dtype)
    k_j = cameras.k[j].to(dtype)
    pose_i = cameras.world_to_cam[i].to(dtype)
    pose_j = cameras.world_to_cam[j].to(dtype)

    u = (src_flat % width).to(dtype)
    v = (src_flat // width).to(dtype)
    fx_i, fy_i = k_i[0, 0], k_i[1, 1]
    cx_i, cy_i = k_i[0, 2], k_i[1, 2]
    rays_i = torch.stack(((u - cx_i) / fx_i, (v - cy_i) / fy_i, torch.ones_like(u)), -1)
    p_cam = rays_i * d_src.exp()[:, None]

    r_i, t_i = pose_i[:3, :3], pose_i[:3, 3]
    r_j, t_j = pose_j[:3, :3], pose_j[:3, 3]
    r_ij = r_j @ r_i.T
    t_ij = t_j - r_ij @ t_i

    p_moved = p_cam @ r_ij.T
    p_j = p_moved + t_ij
    front = p_j[:, 2] > NEAR
    z = p_j[:, 2].clamp_min(NEAR)

    fx, fy = k_j[0, 0], k_j[1, 1]
    cx, cy = k_j[0, 2], k_j[1, 2]
    proj_x = fx * (p_j[:, 0] / z) + cx
    proj_y = fy * (p_j[:, 1] / z) + cy
    target_px = pixels(u_j.to(dtype), height, width)
    r = torch.stack((proj_x, proj_y), -1) - target_px

    inv_z = torch.where(front, 1.0 / z, torch.zeros_like(z))
    inv_z2 = inv_z * inv_z
    zero = torch.zeros_like(z)
    row0 = torch.stack((fx * inv_z, zero, -fx * p_j[:, 0] * inv_z2), -1)
    row1 = torch.stack((zero, fy * inv_z, -fy * p_j[:, 1] * inv_z2), -1)
    j_proj = torch.stack((row0, row1), 1)  # (M, 2, 3)

    j_d = torch.einsum("mab,mb->ma", j_proj, p_moved)
    j_j = torch.cat((-j_proj @ hat(p_j), j_proj), dim=-1)
    jr = j_proj @ r_ij
    j_i = torch.cat((jr @ hat(p_cam), -jr), dim=-1)
    return r, j_d, j_i, j_j, front


def precision_weighted_terms(
    r: Tensor, prec: Tensor, c_reproj: float, *, use_precision: bool = True
) -> tuple[Tensor, Tensor]:
    """Return per-match Cauchy cost (M,) and 2x2 IRLS weight matrices w*L (M, 2, 2)."""
    rx, ry = r[:, 0], r[:, 1]
    if not use_precision:
        p00 = torch.ones_like(rx)
        p01 = torch.zeros_like(rx)
        p11 = torch.ones_like(rx)
    else:
        p00, p01, p11 = prec[:, 0], prec[:, 1], prec[:, 2]
    q = (p00 * rx * rx + 2.0 * p01 * rx * ry + p11 * ry * ry).clamp_min(0.0)
    cost = cauchy(q, c_reproj)
    w = 1.0 / (1.0 + q / (c_reproj * c_reproj))
    wl00 = w * p00
    wl01 = w * p01
    wl11 = w * p11
    wl = torch.stack(
        (torch.stack((wl00, wl01), -1), torch.stack((wl01, wl11), -1)), dim=1
    )
    return cost, wl


def _stage1_cost(  # noqa: PLR0913, PLR0917 - Stage-1 nonlinear energy inputs
    cameras: Cameras,
    depths: list[Tensor],
    d0_list: list[Tensor],
    grouped: list[ViewMatches],
    size: tuple[int, int],
    cfg: SchurBAConfig,
) -> tuple[float, float]:
    """Return total Stage-1 cost and behind-camera match fraction."""
    height, width = size
    total = 0.0
    behind, count = 0, 0
    for i, vm in enumerate(grouped):
        if len(vm.unique_src) == 0:
            continue
        a_cost, _ = anchor_cost_and_weight(depths[i] - d0_list[i], cfg)
        total += float(a_cost.sum(dtype=torch.float64))
        d_all = depths[i][vm.local_idx]
        src_all = vm.unique_src[vm.local_idx]
        for j, (a, b) in zip(vm.target_views, vm.slices, strict=True):
            r, _, _, _, front = reproj_residuals_and_jacs(
                cameras,
                i,
                j,
                src_all[a:b],
                d_all[a:b],
                vm.u_j[a:b],
                height,
                width,
            )
            cost, _ = precision_weighted_terms(
                r,
                vm.precision[a:b],
                cfg.c_reproj,
                use_precision=cfg.use_precision,
            )
            total += float(cost.sum(dtype=torch.float64))
            count += b - a
            behind += int((~front).sum())
    return total, behind / max(count, 1)


def _stage1_system(  # noqa: PLR0913, PLR0917 - Stage-1 normal-equation inputs
    cameras: Cameras,
    depths: list[Tensor],
    d0_list: list[Tensor],
    grouped: list[ViewMatches],
    size: tuple[int, int],
    cfg: SchurBAConfig,
) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor, Tensor]]]:
    """Assemble Stage-1 normal equations (H_cc, g_c, per-view depth blocks)."""
    height, width = size
    views = len(grouped)
    cam_dim = 6 * views
    device = cameras.world_to_cam.device
    h_cc = torch.zeros(cam_dim, cam_dim, dtype=torch.float64, device=device)
    g_c = torch.zeros(cam_dim, dtype=torch.float64, device=device)
    depth_blocks: list[tuple[Tensor, Tensor, Tensor]] = []

    for i, vm in enumerate(grouped):
        n_pix = len(vm.unique_src)
        if n_pix == 0:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            depth_blocks.append((empty.reshape(0, cam_dim), empty, empty))
            continue

        h_cd = torch.zeros(n_pix, cam_dim, dtype=torch.float32, device=device)
        h_dd = torch.zeros(n_pix, dtype=torch.float64, device=device)
        g_d = torch.zeros(n_pix, dtype=torch.float64, device=device)
        own = slice(6 * i, 6 * i + 6)
        d_all = depths[i][vm.local_idx]
        src_all = vm.unique_src[vm.local_idx]

        for j, (a, b) in zip(vm.target_views, vm.slices, strict=True):
            r, j_d, j_i, j_j, _ = reproj_residuals_and_jacs(
                cameras,
                i,
                j,
                src_all[a:b],
                d_all[a:b],
                vm.u_j[a:b],
                height,
                width,
            )
            _, wl = precision_weighted_terms(
                r,
                vm.precision[a:b],
                cfg.c_reproj,
                use_precision=cfg.use_precision,
            )
            wl_r = torch.einsum("mab,mb->ma", wl, r)
            wl_jd = torch.einsum("mab,mb->ma", wl, j_d)
            wl_ji = torch.einsum("mab,mbc->mac", wl, j_i)
            wl_jj = torch.einsum("mab,mbc->mac", wl, j_j)

            other = slice(6 * j, 6 * j + 6)
            h_cc[own, own] += torch.einsum("mab,mac->bc", wl_ji, j_i).double()
            h_cc[other, other] += torch.einsum("mab,mac->bc", wl_jj, j_j).double()
            cross = torch.einsum("mab,mac->bc", wl_ji, j_j).double()
            h_cc[own, other] += cross
            h_cc[other, own] += cross.T

            g_c[own] += torch.einsum("mab,ma->b", j_i, wl_r).double()
            g_c[other] += torch.einsum("mab,ma->b", j_j, wl_r).double()

            loc = vm.local_idx[a:b]
            h_dd.index_add_(0, loc, (wl_jd * j_d).sum(-1).double())
            g_d.index_add_(0, loc, (j_d * wl_r).sum(-1).double())
            h_cd[:, own].index_add_(
                0, loc, torch.einsum("ma,mab->mb", wl_jd, j_i).float()
            )
            h_cd[:, other].index_add_(
                0, loc, torch.einsum("ma,mab->mb", wl_jd, j_j).float()
            )

        gap = depths[i] - d0_list[i]
        _, wa = anchor_cost_and_weight(gap, cfg)
        h_dd += wa.double()
        g_d += (wa * gap).double()
        depth_blocks.append((h_cd, h_dd, g_d))

    return h_cc, g_c, depth_blocks


def _schur_solve(
    h_cc: Tensor,
    g_c: Tensor,
    depth_blocks: list[tuple[Tensor, Tensor, Tensor]],
    damping: float,
    cfg: SchurBAConfig,
) -> tuple[Tensor, list[Tensor]]:
    """Eliminate per-pixel depths via Schur complement; view 0 pose is the gauge."""
    diag = h_cc.diagonal()
    system = h_cc + torch.diag(damping * diag + 1e-6)
    rhs = g_c.clone()
    damped_pivots: list[Tensor] = []

    for h_cd, h_dd, g_d in depth_blocks:
        if len(h_dd) == 0:
            damped_pivots.append(h_dd)
            continue
        pivot = h_dd * (1.0 + damping) + 1e-6
        damped_pivots.append(pivot)
        scaled = h_cd.double() / pivot[:, None]
        system -= scaled.T @ h_cd.double()
        rhs -= scaled.T @ g_d

    free = slice(6, len(g_c))
    reduced = system[free, free] + 1e-9 * torch.eye(
        len(g_c) - 6, dtype=torch.float64, device=g_c.device
    )
    d_xi = torch.zeros_like(g_c)
    d_xi[free] = -torch.linalg.solve(reduced.cpu(), rhs[free].cpu()).to(g_c.device)

    d_depths = []
    for (h_cd, _, g_d), pivot in zip(depth_blocks, damped_pivots, strict=True):
        if len(pivot) == 0:
            d_depths.append(pivot)
            continue
        step = -(g_d + h_cd.double() @ d_xi) / pivot
        d_depths.append(step.clamp(-cfg.step_max, cfg.step_max))
    return d_xi, d_depths


@torch.no_grad()
def schur_pose_ba(
    cameras: Cameras,
    d0: Tensor,
    grouped: list[ViewMatches],
    cfg: SchurBAConfig,
) -> tuple[Cameras, list[Tensor], dict]:
    """Refine poses and matched-pixel log-depths jointly by Schur-complement LM."""
    views, height, width = d0.shape
    assert len(grouped) == views, len(grouped)
    dtype = d0.dtype
    d0_list = [d0[i].flatten()[vm.unique_src] for i, vm in enumerate(grouped)]
    depths = [x.clone() for x in d0_list]
    poses = cameras.world_to_cam.clone()
    cur_cams = Cameras(cameras.k, poses)

    damping = 1e-3
    cost, _ = _stage1_cost(cur_cams, depths, d0_list, grouped, (height, width), cfg)
    cost_start = cost
    accepted = 0

    for _ in range(cfg.lm_iters):
        h_cc, g_c, blocks = _stage1_system(
            cur_cams, depths, d0_list, grouped, (height, width), cfg
        )
        d_xi, d_depths = _schur_solve(h_cc, g_c, blocks, damping, cfg)
        twists = d_xi.reshape(views, 6).to(poses.dtype)
        twists[0] = 0
        trial_poses = se3_exp(twists) @ poses
        trial_cams = Cameras(cameras.k, trial_poses)
        trial_depths = [
            (d + dd.to(dtype)).clamp(d0_i - cfg.delta_max, d0_i + cfg.delta_max)
            for d, dd, d0_i in zip(depths, d_depths, d0_list, strict=True)
        ]
        new_cost, behind_frac = _stage1_cost(
            trial_cams, trial_depths, d0_list, grouped, (height, width), cfg
        )
        if np.isfinite(new_cost) and behind_frac <= BEHIND_MAX and new_cost < cost:
            rel_drop = (cost - new_cost) / max(abs(cost), 1e-12)
            poses, cur_cams, depths, cost = (
                trial_poses,
                trial_cams,
                trial_depths,
                new_cost,
            )
            damping = max(damping / 10.0, 1e-7)
            accepted += 1
            if rel_drop < REL_TOL:
                break
        else:
            damping = min(damping * 10.0, 1e6)

    return (
        cur_cams,
        depths,
        {
            "stage1_accepted": accepted,
            "stage1_cost_start": cost_start,
            "stage1_cost_end": cost,
        },
    )


def laplacian_mv(x: Tensor, weight_x: Tensor, weight_y: Tensor) -> Tensor:
    """Apply the 4-neighbour edge-weighted graph Laplacian L to x (V, H, W)."""
    out = torch.zeros_like(x)
    dx = (x[:, :, 1:] - x[:, :, :-1]) * weight_x
    dy = (x[:, 1:] - x[:, :-1]) * weight_y
    out[:, :, :-1] -= dx
    out[:, :, 1:] += dx
    out[:, :-1] -= dy
    out[:, 1:] += dy
    return out


def laplacian_diag(weight_x: Tensor, weight_y: Tensor) -> Tensor:
    """Return the diagonal of the edge-weighted graph Laplacian (V, H, W)."""
    diag = weight_x.new_zeros(
        weight_x.shape[0], weight_x.shape[1], weight_x.shape[2] + 1
    )
    diag[:, :, :-1] += weight_x
    diag[:, :, 1:] += weight_x
    diag[:, :-1] += weight_y
    diag[:, 1:] += weight_y
    return diag


def smooth_energy(delta: Tensor, weight_x: Tensor, weight_y: Tensor) -> Tensor:
    """Return 0.5 * sum w_uv (delta_u - delta_v)^2."""
    dx = delta[:, :, 1:] - delta[:, :, :-1]
    dy = delta[:, 1:] - delta[:, :-1]
    return 0.5 * (
        (weight_x * dx * dx).sum(dtype=torch.float64)
        + (weight_y * dy * dy).sum(dtype=torch.float64)
    )


def _stage2_data_terms(  # noqa: PLR0913 - Stage-2 data energy/grad inputs
    cameras: Cameras,
    d0: Tensor,
    delta: Tensor,
    grouped: list[ViewMatches],
    cfg: SchurBAConfig,
    *,
    need_grad: bool,
) -> tuple[float, float, Tensor, Tensor]:
    """Return data cost, behind fraction, per-pixel gradient and diagonal Hessian."""
    views, height, width = d0.shape
    depth_log = d0 + delta
    cost = 0.0
    behind, count = 0, 0
    g_data = torch.zeros(views, height * width, dtype=torch.float64, device=d0.device)
    h_data = torch.zeros(views, height * width, dtype=torch.float64, device=d0.device)

    for i, vm in enumerate(grouped):
        if len(vm.unique_src) == 0:
            continue
        src_all = vm.unique_src[vm.local_idx]
        d_all = depth_log[i].flatten()[src_all]
        for j, (a, b) in zip(vm.target_views, vm.slices, strict=True):
            r, j_d, _, _, front = reproj_residuals_and_jacs(
                cameras,
                i,
                j,
                src_all[a:b],
                d_all[a:b],
                vm.u_j[a:b],
                height,
                width,
            )
            c, wl = precision_weighted_terms(
                r,
                vm.precision[a:b],
                cfg.c_reproj,
                use_precision=cfg.use_precision,
            )
            cost += float(c.sum(dtype=torch.float64))
            count += b - a
            behind += int((~front).sum())
            if need_grad:
                wl_r = torch.einsum("mab,mb->ma", wl, r)
                wl_jd = torch.einsum("mab,mb->ma", wl, j_d)
                pix = src_all[a:b]
                g_data[i].index_add_(0, pix, (j_d * wl_r).sum(-1).double())
                h_data[i].index_add_(0, pix, (wl_jd * j_d).sum(-1).double())

    a_cost, wa = anchor_cost_and_weight(delta, cfg)
    cost += float(a_cost.sum(dtype=torch.float64))
    if need_grad:
        g_flat = g_data.reshape_as(delta) + (wa * delta).double()
        h_flat = h_data.reshape_as(delta) + wa.double()
        return cost, behind / max(count, 1), g_flat, h_flat
    return cost, behind / max(count, 1), g_data, h_data


def _cg_solve(  # noqa: PLR0913, PLR0917 - Jacobi-PCG linear system arguments
    h_data: Tensor,
    weight_x: Tensor,
    weight_y: Tensor,
    lap_diag: Tensor,
    rhs: Tensor,
    max_iters: int,
    tol: float,
) -> Tensor:
    """Solve (diag(h_data) + L_smooth) x = rhs via Jacobi-preconditioned CG."""
    h_damped = h_data + 1e-6
    inv_diag = 1.0 / (h_damped + lap_diag)
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = inv_diag * r
    p = z.clone()
    rz = float((r * z).sum())
    r0_norm = float(r.norm())
    if r0_norm == 0.0:
        return x

    for _ in range(max_iters):
        ap = h_damped * p + laplacian_mv(p, weight_x, weight_y)
        denom = float((p * ap).sum())
        if denom <= 0.0:
            break
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * ap
        if float(r.norm()) <= tol * r0_norm:
            break
        z = inv_diag * r
        rz_new = float((r * z).sum())
        p = z + (rz_new / max(rz, 1e-30)) * p
        rz = rz_new
    return x


@torch.no_grad()
def dense_depth_gn(
    cameras: Cameras,
    d0: Tensor,
    images: Tensor,
    grouped: list[ViewMatches],
    cfg: SchurBAConfig,
) -> tuple[Tensor, dict]:
    """Refine full-resolution log-depth with fixed poses via IRLS Gauss-Newton + CG."""
    assert images.shape == (*d0.shape, 3), images.shape
    views, height, width = d0.shape
    if not cfg.use_smooth:
        weight_x = d0.new_zeros(views, height, width - 1, dtype=torch.float64)
        weight_y = d0.new_zeros(views, height - 1, width, dtype=torch.float64)
    else:
        inv_s2 = 1.0 / (cfg.sigma_smooth**2)
        if not cfg.use_edge_weight:
            weight_x = d0.new_full(
                (views, height, width - 1), inv_s2, dtype=torch.float64
            )
            weight_y = d0.new_full(
                (views, height - 1, width), inv_s2, dtype=torch.float64
            )
        else:
            twice = 2.0 * cfg.sigma_image**2
            across = ((images[:, :, 1:] - images[:, :, :-1]) ** 2).sum(-1)
            down = ((images[:, 1:] - images[:, :-1]) ** 2).sum(-1)
            weight_x = (torch.exp(-across / twice) * inv_s2).double()
            weight_y = (torch.exp(-down / twice) * inv_s2).double()
    lap_diag = laplacian_diag(weight_x, weight_y)

    delta = torch.zeros_like(d0)
    data_cost, _, g_data, h_data = _stage2_data_terms(
        cameras, d0, delta, grouped, cfg, need_grad=True
    )
    cost = data_cost + float(smooth_energy(delta, weight_x, weight_y))
    cost_start = cost
    accepted = 0

    for _ in range(cfg.gn_iters):
        grad = g_data + laplacian_mv(delta.double(), weight_x, weight_y)
        step = _cg_solve(
            h_data,
            weight_x,
            weight_y,
            lap_diag,
            -grad,
            cfg.cg_iters,
            cfg.cg_tol,
        )
        step = step.to(delta.dtype).clamp(-cfg.step_max, cfg.step_max)
        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial = (delta + alpha * step).clamp(-cfg.delta_max, cfg.delta_max)
            d_cost, behind, _, _ = _stage2_data_terms(
                cameras, d0, trial, grouped, cfg, need_grad=False
            )
            new_cost = d_cost + float(smooth_energy(trial, weight_x, weight_y))
            if np.isfinite(new_cost) and behind <= BEHIND_MAX and new_cost < cost:
                rel_drop = (cost - new_cost) / max(abs(cost), 1e-12)
                delta, cost = trial, new_cost
                accepted += 1
                improved = True
                if rel_drop < REL_TOL:
                    return (d0 + delta).exp(), {
                        "stage2_accepted": accepted,
                        "stage2_cost_start": cost_start,
                        "stage2_cost_end": cost,
                    }
                break
        if not improved:
            break
        _, _, g_data, h_data = _stage2_data_terms(
            cameras, d0, delta, grouped, cfg, need_grad=True
        )

    return (d0 + delta).exp(), {
        "stage2_accepted": accepted,
        "stage2_cost_start": cost_start,
        "stage2_cost_end": cost,
    }


class SchurScene:
    """One scene's matches and cached Stage-1 state for backbone-independent BA."""

    def __init__(
        self,
        cfg: SchurBAConfig,
        depth: Tensor,
        images: np.ndarray,
        cameras: Cameras,
        cache: Path,
    ) -> None:
        """Load cached RoMa v2 matches (or match covisible pairs) for this scene."""
        assert depth.ndim == 3 and depth.isfinite().all() and (depth > 0).all()  # noqa: PLR2004
        assert images.shape == (*depth.shape, 3), images.shape
        overlap = covisibility(depth, cameras, cfg.covis_depth)
        pairs = covisible_pairs(overlap, cfg.covis_min)
        settings = {
            "stride": cfg.stride,
            "overlap_min": cfg.overlap_min,
            "cycle_px": cfg.cycle_px,
            "precision_min": cfg.precision_min,
            "precision_max": cfg.precision_max,
        }
        matches, seconds = cached_grid_matches(cache, images, pairs, settings)
        self.cfg = cfg
        self.matches = matches
        self.overlap = overlap
        self.device = depth.device
        self.d0 = depth.log()
        self.images = torch.from_numpy(images).to(depth.device) / 255.0
        self.cameras = cameras
        self.record = {
            "pairs": len(pairs),
            "matches": len(matches.source),
            "match_s": seconds,
        }
        self.grouped_by_k: dict[int, list[ViewMatches]] = {}
        self.pair_counts: dict[int, int] = {0: len(pairs)}
        self.first: dict[SchurBAConfig, tuple[Cameras, dict, float]] = {}

    def _grouped(self, max_neighbors: int) -> list[ViewMatches]:
        if max_neighbors not in self.grouped_by_k:
            if max_neighbors > 0:
                pruned = prune_matches(self.matches, self.overlap, max_neighbors)
                self.pair_counts[max_neighbors] = len(
                    {(min(u, v), max(u, v)) for u, v in pruned.pairs.tolist()}
                )
            else:
                pruned = self.matches
            self.grouped_by_k[max_neighbors] = group_matches(
                pruned, len(self.d0), self.device
            )
        return self.grouped_by_k[max_neighbors]

    def run(self, stage: int, cfg: SchurBAConfig) -> tuple[Tensor, Cameras, dict]:
        """Solve up to `stage` (1 or 2) and return depth, cameras, diagnostics."""
        assert stage in {1, 2}, stage
        grouped = self._grouped(cfg.max_neighbors)
        if not cfg.use_stage1:
            cams = self.cameras
            log1 = {
                "stage1_accepted": 0,
                "stage1_cost_start": 0.0,
                "stage1_cost_end": 0.0,
            }
            s1_time = 0.0
        else:
            key = dataclasses.replace(
                cfg,
                sigma_smooth=0.005,
                sigma_image=0.05,
                use_smooth=True,
                use_edge_weight=True,
                gn_iters=1,
                cg_iters=1,
                cg_tol=1e-4,
            )
            if key not in self.first:
                t0 = time.perf_counter()
                cams, _, log1 = schur_pose_ba(self.cameras, self.d0, grouped, cfg)
                self.first[key] = (cams, log1, time.perf_counter() - t0)
            cams, log1, s1_time = self.first[key]
        record = (
            dict(self.record)
            | log1
            | {
                "stage1_s": s1_time,
                "kept_pairs": self.pair_counts[cfg.max_neighbors],
                "kept_matches": sum(len(vm.local_idx) for vm in grouped),
            }
        )
        if stage == 1:
            depth = self.d0.exp()
            assert depth.isfinite().all() and (depth > 0).all()
            return depth, cams, record
        t0 = time.perf_counter()
        depth, log2 = dense_depth_gn(cams, self.d0, self.images, grouped, cfg)
        record |= log2 | {"stage2_s": time.perf_counter() - t0}
        assert depth.isfinite().all() and (depth > 0).all()
        return depth, cams, record
