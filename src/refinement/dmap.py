"""DMap's dense bundle adjustment and depth fusion on given dense matches (E102m).

"DMap: Efficient Dense Matching and Bundle Adjustment for Accurate 3D Reconstruction"
(anonymous, under review at ICLR 2027). Its matcher is unreleased; RoMa v2's warp and
overlap stand in for the correspondences P_ij and confidences W_ij.

1. Pose BA on every `stride`-th pixel (Sec. 3.3), by Levenberg-Marquardt with the
   depths eliminated by the Schur complement (Triggs et al. 2000):

     E = sum W_ij rho_2px(|pi(T_ij D_i pi^-1(P_i)) - P_ij|^2)
         + sum lambda c rho_0.3((log D_i - log D^_i - s_i)^2),

   rho_c(q) = c^2 log(1 + q / c^2) (Cauchy), D^ the feed-forward depth, c its
   confidence, s_i a per-view log-scale; one camera (f, c_x, c_y, k_1) for all views.
2. The same E for every pixel's depth alone, with the cameras fixed.
3. Calibrated log-depth uncertainty from the depth Hessian (App. B).
4. Fusion (App. C): blend with the prior, projective weighted-median fusion across
   views, a line search for unsupported pixels and a visibility check.

Poses are world to camera, pixel centres at integers, depth is the camera's z.
"""

import dataclasses
import time
from functools import partial
from typing import NamedTuple

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from src.refinement.cameras import Cameras, se3_exp

NEAR = 1e-3  # a point behind this z gives no Jacobian
CHUNK = 20_000  # source pixels of one view handled at once
DEEP = 1e30  # an unobserved pixel's uncertainty before calibration
STAGES = ("pose", "direct", "fused")


@dataclasses.dataclass(frozen=True)
class DMapConfig:
    """Settings; `configs/dmap.yaml` says which are the paper's."""

    edges: int
    seed: int
    confidence_min: float
    stride: int
    cauchy_px: float
    prior_weight: float
    prior_scale: float
    iterations: int
    candidate_share: float
    candidate_gate: float
    edge_gate: float
    grazing_cos: float
    newton_steps: int
    converged: float
    gate_sigmas: float
    gate_floor: float
    gate_min: float
    gate_max: float
    votes: int
    sigma_ratio: float
    sigma_fuse: float
    rescue_steps: int
    rescue_factor: float
    rescue_gate: float
    rescue_max: float
    visibility_gate: float
    reliable_sigma: float


class Rig(NamedTuple):
    """One shared camera (f, cx, cy, k1) and V world-to-camera poses."""

    intr: Tensor  # (4,)
    poses: Tensor  # (V, 4, 4)

    def check(self) -> "Rig":
        """Assert shapes, a positive focal length and finiteness; return self."""
        assert self.intr.shape == (4,) and float(self.intr[0]) > 0, self.intr
        assert self.poses.ndim == 3 and self.poses.shape[1:] == (4, 4)  # noqa: PLR2004
        assert self.intr.isfinite().all() and self.poses.isfinite().all()
        return self


class Matches(NamedTuple):
    """Directed edges i -> j with every pixel's target in j and its confidence."""

    edges: Tensor  # (E, 2) int64
    target: Tensor  # (E, H, W, 2) pixel indices in view j
    weight: Tensor  # (E, H, W) W in [0, 1]


def shared_camera(cameras: Cameras) -> Rig:
    """Return one camera for all views: the median focal length and centre, k1 = 0."""
    k = cameras.k
    focal = (k[:, 0, 0].median() + k[:, 1, 1].median()) / 2
    intr = torch.stack(
        [focal, k[:, 0, 2].median(), k[:, 1, 2].median(), focal.new_zeros(())]
    )
    return Rig(intr, cameras.world_to_cam.clone()).check()


def pixel_grid(height: int, width: int, like: Tensor) -> Tensor:
    """Return the pixel indices (H, W, 2), x then y."""
    y = torch.arange(height, dtype=like.dtype, device=like.device)
    x = torch.arange(width, dtype=like.dtype, device=like.device)
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)


def undistort(pixels: Tensor, intr: Tensor) -> Tensor:
    """Return x with x (1 + k1 |x|^2) = (p - c) / f, by fixed-point iteration."""
    distorted = (pixels - intr[1:3]) / intr[0]
    x = distorted
    for _ in range(10):
        x = distorted / (1 + intr[3] * (x**2).sum(-1, keepdim=True))
    return x


def rays(pixels: Tensor, intr: Tensor) -> Tensor:
    """Return camera-frame ray directions with z = 1 of pixels (..., 2)."""
    x = undistort(pixels, intr)
    return torch.cat([x, torch.ones_like(x[..., :1])], -1)


def project(point: Tensor, intr: Tensor) -> Tensor:
    """Return the distorted pixel of camera-frame points (..., 3); z clamped at NEAR."""
    x = point[..., :2] / point[..., 2:].clamp_min(NEAR)
    m = 1 + intr[3] * (x**2).sum(-1, keepdim=True)
    return intr[0] * m * x + intr[1:3]


def relative(poses: Tensor, i: int, j: Tensor | int) -> tuple[Tensor, Tensor]:
    """Return R, t of T_ij = T_j T_i^-1."""
    r_i, t_i = poses[i, :3, :3], poses[i, :3, 3]
    rotation = poses[j, :3, :3] @ r_i.T
    return rotation, poses[j, :3, 3] - rotation @ t_i


def world_points(rig: Rig, depth: Tensor) -> Tensor:
    """Return the world points (V, H, W, 3) of z-depth maps."""
    ray = rays(pixel_grid(*depth.shape[1:], depth), rig.intr)
    camera = ray[None] * depth[..., None] - rig.poses[:, None, None, :3, 3]
    return torch.einsum("vba,vhwb->vhwa", rig.poses[:, :3, :3], camera)


def hat(v: Tensor) -> Tensor:
    """Return [v]x (..., 3, 3) of vectors (..., 3)."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(
        *v.shape[:-1], 3, 3
    )


def residuals(  # noqa: PLR0913, PLR0917 - one source view's pixels and edges
    rig: Rig,
    i: int,
    targets: Tensor,
    source: Tensor,
    log_depth: Tensor,
    observed: Tensor,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    """Return r (K, E, 2) pixels, its Jacobians and which points are in front.

    Source pixels (K, 2) of view i at `log_depth` (K,), seen at `observed` (K, E, 2) in
    the `targets` (E,). Jacobians: "depth" (K, E, 2) by log D, "own" and "other"
    (K, E, 2, 6) by left twists (rotation first) of T_i and T_j, "intr" (K, E, 2, 4).
    """
    f, k1 = rig.intr[0], rig.intr[3]
    ray = rays(source, rig.intr)
    x = ray[:, :2]
    point = ray * log_depth.exp()[:, None]
    rotation, shift = relative(rig.poses, i, targets)
    moved = torch.einsum("eab,kb->kea", rotation, point)
    there = moved + shift
    front = there[..., 2] > NEAR
    z = there[..., 2].clamp_min(NEAR)
    y = there[..., :2] / z[..., None]
    radius = (y**2).sum(-1)
    m = 1 + k1 * radius
    r = f * m[..., None] * y + rig.intr[1:3] - observed

    # pixel by normalized point, normalized point by 3D point
    eye = torch.eye(2, dtype=r.dtype, device=r.device)
    by_y = f * (m[..., None, None] * eye + 2 * k1 * y[..., :, None] * y[..., None, :])
    plane = torch.cat([eye.expand(*y.shape[:-1], 2, 2), -y[..., None]], -1)
    by_point = by_y @ (plane / z[..., None, None])
    by_point = by_point * front[..., None, None]

    depth = torch.einsum("keab,keb->kea", by_point, moved)
    other = torch.cat([-by_point @ hat(there), by_point], -1)
    own = torch.einsum("keab,ebc->keac", by_point, rotation)
    own = torch.cat([own @ hat(point)[:, None], -own], -1)

    # the source ray by (f, cx, cy, k1), from x (1 + k1 |x|^2) = (p - c) / f
    squared = (x**2).sum(-1)
    inner = (1 + k1 * squared)[:, None, None] * eye
    inner = inner + 2 * k1 * x[:, :, None] * x[:, None, :]
    rhs = torch.zeros(len(x), 2, 4, dtype=r.dtype, device=r.device)
    rhs[:, :, 0] = -(source - rig.intr[1:3]) / f**2
    rhs[:, 0, 1] = rhs[:, 1, 2] = -1 / f
    rhs[:, :, 3] = -x * squared[:, None]
    ray_by = torch.linalg.solve(inner, rhs) * log_depth.exp()[:, None, None]
    intr = torch.einsum("keab,ebc,kcd->kead", by_point, rotation[:, :, :2], ray_by)
    direct = torch.zeros_like(intr)
    direct[..., 0] = m[..., None] * y
    direct[..., 0, 1] = direct[..., 1, 2] = 1
    direct[..., 3] = f * radius[..., None] * y
    jacobians = {
        "depth": depth,
        "own": own,
        "other": other,
        "intr": intr + direct * front[..., None, None],
    }
    return r, jacobians, front


def cauchy(squared: Tensor, c: float) -> Tensor:
    """Return rho_c(q) = c^2 log(1 + q / c^2)."""
    return c**2 * torch.log1p(squared / c**2)


def cauchy_weight(squared: Tensor, c: float) -> Tensor:
    """Return d rho_c / dq = 1 / (1 + q / c^2), the IRLS weight."""
    return 1 / (1 + squared / c**2)


def select_edges(rig: Rig, depth: Tensor, cfg: DMapConfig) -> Tensor:
    """Return directed edges (E, 2): per view <= `edges` targets by Laplacian leverage.

    A pair's weight is the larger share of one view's subsampled pixels falling inside
    the other's frustum. Per source, targets are drawn without replacement in
    proportion to w_e R_eff(e) (Spielman and Srivastava 2011), R_eff from L^+.
    """
    views, height, width = depth.shape
    world = world_points(rig, depth)[:, ::8, ::8].reshape(views, -1, 3)
    size = torch.tensor([width, height], device=depth.device)
    overlap = torch.zeros(views, views, dtype=torch.float64)
    for j in range(views):
        cam = world @ rig.poses[j, :3, :3].T + rig.poses[j, :3, 3]
        pixel = project(cam, rig.intr)
        within = ((pixel + 0.5 >= 0) & (pixel + 0.5 <= size)).all(-1)
        inside = (cam[..., 2] > NEAR) & within
        overlap[:, j] = inside.double().mean(-1).cpu()
    overlap.fill_diagonal_(0)
    weight = torch.maximum(overlap, overlap.T)
    inverse = torch.linalg.pinv(torch.diag(weight.sum(1)) - weight, hermitian=True)
    diagonal = inverse.diagonal()
    leverage = (weight * (diagonal[:, None] + diagonal[None] - 2 * inverse)).clamp_min(
        0
    )
    rng = np.random.default_rng(cfg.seed)
    edges = []
    for i in range(views):
        candidates = leverage[i].nonzero()[:, 0].numpy()
        assert len(candidates) > 0, f"view {i} overlaps no other view"
        p = leverage[i, candidates].numpy()
        take = min(cfg.edges, len(candidates))
        chosen = rng.choice(candidates, take, replace=False, p=p / p.sum())
        edges += [(i, int(j)) for j in sorted(chosen)]
    return torch.tensor(edges)


def reprojection_cost(r: Tensor, weight: Tensor, cfg: DMapConfig) -> Tensor:
    """Return sum_j W rho(|r|^2) per source pixel."""
    return (weight * cauchy((r**2).sum(-1), cfg.cauchy_px)).sum(-1)


class Data(NamedTuple):
    """One problem: matches, the prior's log-depth and its confidence (V, H, W)."""

    matches: Matches
    prior: Tensor
    confidence: Tensor
    stride: int

    def of(self, i: int) -> tuple[Tensor, ...]:
        """Return view i's targets, source pixels, observations and weights."""
        edge = (self.matches.edges[:, 0] == i).nonzero()[:, 0]
        step = self.stride
        height, width = self.prior.shape[1:]
        source = pixel_grid(height, width, self.prior)[::step, ::step].reshape(-1, 2)
        target = self.matches.target[edge][:, ::step, ::step].to(self.prior)
        weight = self.matches.weight[edge][:, ::step, ::step].to(self.prior)
        return (
            self.matches.edges[edge, 1],
            source,
            target.flatten(1, 2).transpose(0, 1),
            weight.flatten(1).T,
        )

    def prior_of(self, i: int) -> tuple[Tensor, Tensor]:
        """Return view i's prior log-depth and confidence at the solved pixels."""
        step = self.stride
        return (
            self.prior[i, ::step, ::step].flatten(),
            self.confidence[i, ::step, ::step].flatten(),
        )


def pose_system(
    rig: Rig, data: Data, depth: list[Tensor], scale: Tensor, cfg: DMapConfig
) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor, Tensor]], float]:
    """Return Hcc, gc, per view (Hcd (K, C), Hdd (K,), gd (K,)) and the cost.

    Camera unknowns: per view (twist, log-scale), then the four intrinsics.
    """
    views = len(rig.poses)
    size = 7 * views + 4
    h_cc = torch.zeros(size, size, dtype=torch.float64, device=scale.device)
    g_c = torch.zeros(size, dtype=torch.float64, device=scale.device)
    intr = torch.arange(7 * views, size, device=scale.device)
    depths, cost = [], 0.0
    for i in range(views):
        targets, source, observed, confidence = data.of(i)
        r, jac, _ = residuals(rig, i, targets, source, depth[i], observed)
        squared = (r**2).sum(-1)
        w = confidence * cauchy_weight(squared, cfg.cauchy_px)
        cost += float(reprojection_cost(r, confidence, cfg).sum(dtype=torch.float64))
        h_dd = (w * (jac["depth"] ** 2).sum(-1)).sum(1)
        g_d = (w * (jac["depth"] * r).sum(-1)).sum(1)
        h_cd = r.new_zeros(len(source), size)
        own = torch.arange(7 * i, 7 * i + 6, device=scale.device)
        for e, j in enumerate(targets.tolist()):
            other = torch.arange(7 * j, 7 * j + 6, device=scale.device)
            index = torch.cat([own, other, intr])
            block = torch.cat(
                [jac["own"][:, e], jac["other"][:, e], jac["intr"][:, e]], -1
            )
            weighted = (block * w[:, e, None, None]).flatten(0, 1)
            h_cc[index[:, None], index] += (weighted.T @ block.flatten(0, 1)).double()
            g_c[index] += (weighted.T @ r[:, e].flatten()).double()
            h_cd[:, index] += torch.einsum(
                "kab,ka->kb", block, jac["depth"][:, e] * w[:, e, None]
            )

        prior, prior_confidence = data.prior_of(i)
        gap = depth[i] - prior - scale[i]
        strength = cfg.prior_weight * prior_confidence
        wp = strength * cauchy_weight(gap**2, cfg.prior_scale)
        cost += float(
            (strength * cauchy(gap**2, cfg.prior_scale)).sum(dtype=torch.float64)
        )
        s = 7 * i + 6
        h_cc[s, s] += wp.sum(dtype=torch.float64)
        g_c[s] -= (wp * gap).sum(dtype=torch.float64)
        h_cd[:, s] -= wp
        depths.append((h_cd, h_dd + wp, g_d + wp * gap))
    return h_cc, g_c, depths, cost


def pose_cost(
    rig: Rig, data: Data, depth: list[Tensor], scale: Tensor, cfg: DMapConfig
) -> float:
    """Return E of the pose problem."""
    total = 0.0
    for i in range(len(rig.poses)):
        targets, source, observed, confidence = data.of(i)
        r, _, _ = residuals(rig, i, targets, source, depth[i], observed)
        prior, prior_confidence = data.prior_of(i)
        gap = depth[i] - prior - scale[i]
        total += float(reprojection_cost(r, confidence, cfg).sum(dtype=torch.float64))
        strength = cfg.prior_weight * prior_confidence
        total += float(
            (strength * cauchy(gap**2, cfg.prior_scale)).sum(dtype=torch.float64)
        )
    return total


def schur_step(
    h_cc: Tensor,
    g_c: Tensor,
    depths: list[tuple[Tensor, Tensor, Tensor]],
    damping: float,
) -> tuple[Tensor, list[Tensor]]:
    """Solve the damped normal equations by eliminating the depths.

    View 0's twist and log-scale are the gauge and stay zero.
    """
    system = h_cc + damping * torch.diag(h_cc.diagonal())
    rhs = g_c.clone()
    damped = []
    for h_cd, h_dd, g_d in depths:
        pivot = h_dd * (1 + damping) + 1e-6
        damped.append(pivot)
        scaled = h_cd / pivot[:, None]
        system -= (scaled.T @ h_cd).double()
        rhs -= (scaled.T @ g_d).double()
    free = torch.arange(7, len(g_c), device=g_c.device)
    reduced = system[free[:, None], free]
    reduced += 1e-9 * torch.eye(len(free), dtype=reduced.dtype, device=g_c.device)
    camera = torch.zeros_like(g_c)
    camera[free] = -torch.linalg.solve(reduced, rhs[free])
    depth = [
        -(g_d + h_cd @ camera.to(h_cd)) / pivot
        for (h_cd, _, g_d), pivot in zip(depths, damped, strict=True)
    ]
    return camera, depth


def pose_ba(rig: Rig, data: Data, cfg: DMapConfig) -> tuple[Rig, Tensor, dict]:
    """Refine cameras, depths and scales for at most `iterations` LM steps."""
    views = len(rig.poses)
    depth = [data.prior_of(i)[0].clone() for i in range(views)]
    scale = data.prior.new_zeros(views)
    damping, costs, accepted = 1e-4, [], 0
    system = pose_system(rig, data, depth, scale, cfg)
    costs.append(system[3])
    for _ in range(cfg.iterations):
        h_cc, g_c, depths, cost = system
        camera, step = schur_step(h_cc, g_c, depths, damping)
        camera = camera.to(scale)
        per_view = camera[: 7 * views].reshape(views, 7)
        trial = Rig(
            rig.intr + camera[7 * views :], se3_exp(per_view[:, :6]) @ rig.poses
        )
        deeper = [d + s for d, s in zip(depth, step, strict=True)]
        new_scale = scale + per_view[:, 6]
        new = pose_cost(trial, data, deeper, new_scale, cfg)
        if new < cost:
            rig, depth, scale = trial.check(), deeper, new_scale
            damping, accepted = max(damping / 10, 1e-7), accepted + 1
            system = pose_system(rig, data, depth, scale, cfg)
            costs.append(system[3])
            if cost - new < 1e-6 * cost:
                break
        else:
            damping *= 10
    return rig, scale, {"accepted": accepted, "cost": [costs[0], costs[-1]]}


class Dense(NamedTuple):
    """The fixed-camera solve: depth and the statistics App. B reads, (V, H, W)."""

    log_depth: Tensor
    information: Tensor  # eq. (3): sum w |dr / dlog D|^2, w = W rho'
    squares: Tensor  # sum w |r|^2
    weights: Tensor  # sum w


def depth_terms(  # noqa: PLR0913, PLR0917 - one chunk of one view's pixels
    rig: Rig,
    i: int,
    targets: Tensor,
    pixels: tuple[Tensor, ...],
    log_depth: Tensor,
    cfg: DMapConfig,
) -> tuple[Tensor, ...]:
    """Return per pixel the cost, gradient, Hessian and App. B's three sums."""
    source, observed, confidence, prior, prior_confidence = pixels
    r, jac, front = residuals(rig, i, targets, source, log_depth, observed)
    squared = (r**2).sum(-1)
    seen = confidence * front
    w = seen * cauchy_weight(squared, cfg.cauchy_px)
    norm = (jac["depth"] ** 2).sum(-1)
    gap = log_depth - prior
    strength = cfg.prior_weight * prior_confidence
    wp = strength * cauchy_weight(gap**2, cfg.prior_scale)
    cost = reprojection_cost(r, confidence, cfg) + strength * cauchy(
        gap**2, cfg.prior_scale
    )
    return (
        cost,
        (w * (jac["depth"] * r).sum(-1)).sum(1) + wp * gap,
        (w * norm).sum(1) + wp,
        (w * norm).sum(1),
        (w * squared).sum(1),
        w.sum(1),
    )


def dense_ba(rig: Rig, data: Data, scale: Tensor, cfg: DMapConfig) -> Dense:
    """Solve each pixel's depth alone, from the scaled prior, with the cameras fixed."""
    views, height, width = data.prior.shape
    out = Dense(*(data.prior.new_zeros(views, height * width) for _ in range(4)))
    full = data._replace(stride=1)
    for i in range(views):
        targets, source, observed, confidence = full.of(i)
        prior, prior_confidence = full.prior_of(i)
        prior = prior + scale[i]
        for start in range(0, len(source), CHUNK):
            part = slice(start, start + CHUNK)
            pixels = tuple(
                a[part] for a in (source, observed, confidence, prior, prior_confidence)
            )
            x = pixels[3].clone()
            damping = torch.full_like(x, 1e-4)
            terms = depth_terms(rig, i, targets, pixels, x, cfg)
            for _ in range(cfg.iterations):
                step = -terms[1] / (terms[2] * (1 + damping) + 1e-6)
                trial = x + step.clamp(-0.5, 0.5)
                new = depth_terms(rig, i, targets, pixels, trial, cfg)
                better = new[0] < terms[0]
                x = torch.where(better, trial, x)
                terms = tuple(
                    torch.where(better, a, b) for a, b in zip(new, terms, strict=True)
                )
                damping = torch.where(better, damping / 10, damping * 10).clamp(
                    1e-7, 1e7
                )
            out.log_depth[i, part] = x
            out.information[i, part] = terms[3]
            out.squares[i, part] = terms[4]
            out.weights[i, part] = terms[5]
    shaped = Dense(*(a.reshape(views, height, width) for a in out))
    assert shaped.log_depth.isfinite().all()
    return shaped


class Lookup(NamedTuple):
    """Where points of view i's rays fall in view j, per pixel."""

    ok: Tensor  # in front, inside, not grazing, not at a depth edge
    residual: Tensor  # l = log(D_j / z_j)
    gain: Tensor  # g = dlog z_j / dlog d
    sigma: Tensor  # view j's uncertainty there

    def along(self) -> Tensor:
        """Return l / |g|: the gap as a fraction of view i's depth, > 0 behind."""
        return self.residual / self.gain.abs().clamp_min(1e-3)


def lookup(  # noqa: PLR0913, PLR0917 - a pair of views and its maps
    rig: Rig,
    i: int,
    j: int,
    ray: Tensor,
    log_depth: Tensor,
    maps: tuple[Tensor, Tensor],
    cfg: DMapConfig,
) -> Lookup:
    """Look up view i's points (rays (K, 3) at `log_depth` (K,)) in view j's maps."""
    depth_j, sigma_j = maps
    height, width = depth_j.shape
    rotation, shift = relative(rig.poses, i, j)
    moved = (ray @ rotation.T) * log_depth.exp()[:, None]
    there = moved + shift
    z = there[:, 2]
    pixel = project(there, rig.intr)
    size = pixel.new_tensor([width, height])
    inside = (z > NEAR) & ((pixel >= 0) & (pixel <= size - 1)).all(-1)
    grid = ((pixel + 0.5) / size * 2 - 1)[None, None]
    bilinear = F.grid_sample(
        depth_j[None, None], grid, padding_mode="border", align_corners=False
    )[0, 0, 0]
    index = pixel.round().long()
    index = index.clamp(index.new_zeros(2), size.long() - 1)
    nearest = depth_j[index[:, 1], index[:, 0]]
    safe = z.clamp_min(NEAR)
    ok = (
        inside
        & (moved[:, 2].abs() > cfg.grazing_cos * moved.norm(dim=-1))
        & ((bilinear / nearest - 1).abs() <= cfg.edge_gate)
    )
    return Lookup(
        ok,
        (bilinear / safe).log(),
        moved[:, 2] / safe,
        sigma_j[index[:, 1], index[:, 0]],
    )


def candidate_views(rig: Rig, depth: Tensor, cfg: DMapConfig) -> list[list[int]]:
    """Return per view i the views j whose surface a share of i's pixels lands on."""
    views, height, width = depth.shape
    ray = rays(pixel_grid(height, width, depth), rig.intr)[::16, ::16].reshape(-1, 3)
    out = []
    for i in range(views):
        log_depth = depth[i, ::16, ::16].flatten().log()
        near = []
        for j in range(views):
            if i == j:
                continue
            hit = lookup(rig, i, j, ray, log_depth, (depth[j], depth[j]), cfg)
            lands = hit.ok & (hit.residual.abs() < cfg.candidate_gate)
            if float(lands.float().mean()) > cfg.candidate_share:
                near.append(j)
        out.append(near)
    return out


def calibrate(
    rig: Rig, dense: Dense, near: list[list[int]], cfg: DMapConfig
) -> tuple[Tensor, dict]:
    """Return sigma_cal (V, H, W) of log-depth, inf where unobserved (App. B).

    The weights are the Hessian's, w = W rho'(|r|^2), where the paper writes W: RoMa
    leaves occluded pixels a small W, and their residuals of 10^3 px and more made
    the W-weighted variance 5e5 px^2 (E102m).
    """
    kappa = float(dense.squares.sum(dtype=torch.float64)) / (
        2 * float(dense.weights.sum(dtype=torch.float64))
    )
    observed = dense.information > 0
    sigma = torch.where(observed, dense.information.clamp_min(1e-30) ** -0.5, DEEP)
    s = ((2 * kappa + dense.squares) / (2 * dense.weights + 1)).sqrt()
    tilde = sigma * s / kappa**0.5
    median = float(tilde[observed].median())

    depth = dense.log_depth.exp()
    views, height, width = depth.shape
    ray = rays(pixel_grid(height, width, depth), rig.intr)[::8, ::8].reshape(-1, 3)
    pairs = []
    for i in range(views):
        for j in near[i]:
            hit = lookup(
                rig,
                i,
                j,
                ray,
                dense.log_depth[i, ::8, ::8].flatten(),
                (depth[j], tilde[j]),
                cfg,
            )
            own = tilde[i, ::8, ::8].flatten()
            keep = (
                hit.ok
                & (hit.residual.abs() < cfg.candidate_gate)
                & observed[i, ::8, ::8].flatten()
                & (hit.sigma < DEEP / 2)
            )
            pairs.append(
                torch.stack([hit.residual, hit.gain, own, hit.sigma], -1)[keep]
            )
    table = torch.cat(pairs).double().cpu().numpy()
    gap, a, own, other = table[np.argsort(table[:, 2])].T
    deciles = np.array_split(np.arange(len(gap)), 10)

    def misfit(p: np.ndarray) -> float:
        predicted = np.exp(p[0]) * np.sqrt((a * own ** p[1]) ** 2 + other ** (2 * p[1]))
        z = gap / predicted
        spread = [1.4826 * np.median(np.abs(z[d] - np.median(z[d]))) for d in deciles]
        return float((np.log(spread) ** 2).sum())

    start = np.array([np.log(np.std(gap) / np.median(own)), 1.0])
    beta = float(
        minimize(misfit, start, method="Nelder-Mead", options={"maxiter": 400}).x[1]
    )
    cal = kappa**0.5 * median * (tilde / median) ** beta
    cal = torch.where(observed, cal, torch.inf)
    return cal, {
        "kappa_px2": kappa,
        "beta": beta,
        "reliable_share": float((cal < cfg.reliable_sigma).float().mean()),
        "sigma_median": float(cal[observed].median()),
    }


def blend(  # noqa: PLR0913, PLR0917 - the dense solve, its prior and App. B's scale
    dense: Dense,
    sigma: Tensor,
    data: Data,
    scale: Tensor,
    kappa: float,
    cfg: DMapConfig,
) -> Tensor:
    """Replace the BA's fixed-weight prior by one weighted by its accuracy per view.

    Per pixel, five reweighted closed-form steps on (x - x0)^2 / (2 sigma^2) - g0 x +
    c / sigma_p^2 rho_0.3(x - p) / 2, with g0 = lambda c rho'(x0 - p) (x0 - p) / kappa
    the old prior's gradient.
    """
    x0 = dense.log_depth
    prior = data.prior + scale[:, None, None]
    gap0 = x0 - prior
    out = prior.clone()
    for i in range(len(x0)):
        reliable = sigma[i] < cfg.reliable_sigma
        assert reliable.any(), f"view {i}: no pixel below {cfg.reliable_sigma}"
        spread = gap0[i][reliable]
        spread = 1.4826 * (spread - spread.median()).abs().median()
        weight = data.confidence[i] / spread.clamp_min(1e-4) ** 2
        precision = sigma[i] ** -2
        g0 = (
            cfg.prior_weight
            * data.confidence[i]
            * cauchy_weight(gap0[i] ** 2, cfg.prior_scale)
            * gap0[i]
            / kappa
        )
        x = x0[i]
        for _ in range(5):
            w = weight * cauchy_weight((x - prior[i]) ** 2, cfg.prior_scale)
            x = (x0[i] * precision + g0 + w * prior[i]) / (precision + w)
        out[i] = torch.where(sigma[i].isfinite(), x, prior[i])
    assert out.isfinite().all()
    return out


def vote(
    values: Tensor, sigmas: Tensor, cfg: DMapConfig
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the weighted median of (C, K) candidates, its sigma and any finite one.

    The `votes` most certain are kept and those within `sigma_ratio` of the best vote,
    with weights 1 / (sigma^2 + sigma_f^2) (eq. 6).
    """
    sigmas, order = sigmas.sort(0)
    keep = min(cfg.votes, len(sigmas))
    sigmas, values = sigmas[:keep], values.gather(0, order[:keep])
    best = sigmas[0]
    voting = sigmas.isfinite() & (sigmas <= cfg.sigma_ratio * best)
    weight = torch.where(voting, 1 / (sigmas**2 + cfg.sigma_fuse**2), 0.0)
    values, order = values.sort(0)
    cumulative = weight.gather(0, order).cumsum(0)
    first = (cumulative >= cumulative[-1] / 2).int().argmax(0)
    median = values.gather(0, first[None])[0]
    total = weight.sum(0)
    fused = torch.maximum(total.clamp_min(1e-30) ** -0.5, best / 2**0.5)
    return median, fused, best.isfinite()


def hits(  # noqa: PLR0913, PLR0917 - one view's pixels against its candidates
    rig: Rig,
    i: int,
    near: list[int],
    ray: Tensor,
    start: tuple[Tensor, Tensor],
    maps: tuple[Tensor, Tensor],
    cfg: DMapConfig,
) -> tuple[Tensor, Tensor]:
    """Return each candidate view's estimate and sigma (J, K), inf where no support."""
    x, sigma = start
    depth, sigmas = maps
    values, certainty = [], []
    for j in near:
        gap = partial(lookup, rig, i, j, ray, maps=(depth[j], sigmas[j]), cfg=cfg)
        first = gap(x)
        at = x
        for _ in range(cfg.newton_steps):
            now, ahead = gap(at), gap(at + 1e-3)
            slope = (ahead.residual - now.residual) / 1e-3
            slope = torch.where(slope.abs() > 0.1, slope, -first.gain)  # noqa: PLR2004
            at = at - (now.residual / slope).nan_to_num().clamp(-0.1, 0.1)
        last = gap(at)
        own = last.sigma / last.gain.abs().clamp_min(1e-3)
        tau = cfg.gate_sigmas * (sigma**2 + own**2 + cfg.gate_floor**2).sqrt()
        tau = tau.clamp(cfg.gate_min, cfg.gate_max)
        support = (
            first.ok
            & last.ok
            & (last.residual.abs() < cfg.converged)
            & (first.along().abs() < tau)
        )
        values.append(torch.where(support, at, 0.0))
        certainty.append(torch.where(support, own, torch.inf))
    return torch.stack(values), torch.stack(certainty)


def line_search(  # noqa: PLR0913, PLR0917 - one view's unsupported pixels
    rig: Rig,
    i: int,
    near: list[int],
    ray: Tensor,
    x: Tensor,
    maps: tuple[Tensor, Tensor],
    cfg: DMapConfig,
) -> tuple[Tensor, Tensor]:
    """Return the best of `rescue_steps` depths around x and whether it is accepted."""
    depth, sigmas = maps
    span = np.log(cfg.rescue_factor)
    best = torch.zeros_like(x)
    chosen, support_of = x.clone(), torch.zeros_like(x)
    for offset in torch.linspace(-span, span, cfg.rescue_steps).tolist():
        support, through = torch.zeros_like(x), torch.zeros_like(x)
        for j in near:
            hit = lookup(rig, i, j, ray, x + offset, (depth[j], sigmas[j]), cfg)
            ok = hit.ok & hit.sigma.isfinite()
            support += ok & (hit.along().abs() < cfg.rescue_gate)
            through += ok & (hit.along() >= cfg.rescue_gate)
        score = support - through
        better = score > best
        best = torch.where(better, score, best)
        chosen = torch.where(better, x + offset, chosen)
        support_of = torch.where(better, support, support_of)
    return chosen, (support_of >= 2) & (best > 0)  # noqa: PLR2004 - two views


def fuse(
    rig: Rig, log_depth: Tensor, sigma: Tensor, near: list[list[int]], cfg: DMapConfig
) -> tuple[Tensor, Tensor, dict]:
    """Fuse the views' depths with fixed cameras: log-depth, sigma and what happened."""
    views, height, width = log_depth.shape
    ray = rays(pixel_grid(height, width, log_depth), rig.intr).reshape(-1, 3)
    maps = (log_depth.exp(), sigma)
    fused, certainty = log_depth.clone(), sigma.clone()
    unsupported_total, rescued = 0, 0
    for i in range(views):
        if not near[i]:
            continue
        x, own = log_depth[i].flatten(), sigma[i].flatten()
        values, sigmas = hits(rig, i, near[i], ray, (x, own), maps, cfg)
        unsupported = ~sigmas.isfinite().any(0)
        median, out, any_vote = vote(
            torch.cat([x[None], values]), torch.cat([own[None], sigmas]), cfg
        )
        median = torch.where(any_vote, median, x)
        out = torch.where(any_vote, out, own)

        index = unsupported.nonzero()[:, 0]
        unsupported_total += len(index)
        if len(index):
            depth, accept = line_search(
                rig, i, near[i], ray[index], x[index], maps, cfg
            )
            again, sigmas = hits(
                rig, i, near[i], ray[index], (depth, own[index]), maps, cfg
            )
            moved, _, found = vote(again, sigmas, cfg)
            accept &= found & ((moved - x[index]).abs() <= cfg.rescue_max)
            median[index] = torch.where(accept, moved, x[index])
            out[index] = own[index]
            rescued += int(accept.sum())
        fused[i] = median.reshape(height, width)
        certainty[i] = out.reshape(height, width)

    # a point that another view looks through is kept but marked uncertain
    seen_through = torch.zeros_like(certainty, dtype=torch.bool)
    final = (fused.exp(), certainty)
    for i in range(views):
        through = torch.zeros(height * width, dtype=torch.bool, device=fused.device)
        for j in near[i]:
            hit = lookup(
                rig, i, j, ray, fused[i].flatten(), (final[0][j], final[1][j]), cfg
            )
            through |= hit.ok & (hit.along() >= cfg.visibility_gate)
        seen_through[i] = through.reshape(height, width)
    certainty = torch.where(seen_through, torch.inf, certainty)
    assert fused.isfinite().all()
    total = views * height * width
    return (
        fused,
        certainty,
        {
            "unsupported_share": unsupported_total / total,
            "rescued_share": rescued / total,
            "finite_share": float(certainty.isfinite().float().mean()),
        },
    )


class DMapScene:
    """One scene's problem; the solves run once and every stage is read from them."""

    def __init__(
        self,
        cfg: DMapConfig,
        depth: Tensor,
        confidence: Tensor,
        cameras: Cameras,
        matches: tuple[Tensor, Tensor, Tensor],
    ) -> None:
        """Pick the edges among `matches`: pairs (P, 2), targets, W (P, H, W)."""
        assert depth.ndim == 3 and depth.shape == confidence.shape, depth.shape  # noqa: PLR2004
        assert depth.isfinite().all() and (depth > 0).all()
        assert confidence.isfinite().all() and (confidence >= 0).all()
        pairs, target, weight = matches
        rig = shared_camera(cameras)
        edges = select_edges(rig, depth, cfg)
        position = {tuple(p): n for n, p in enumerate(pairs.tolist())}
        index = torch.tensor([position[tuple(e)] for e in edges.tolist()])
        self.cfg = cfg
        self.initial = rig
        self.data = Data(
            Matches(
                edges,
                target[index],
                weight[index] * (weight[index] >= cfg.confidence_min),
            ),
            depth.log(),
            confidence / confidence.mean((1, 2), keepdim=True),
            cfg.stride,
        )
        self.solved: dict[str, tuple[Tensor, Tensor | None]] = {}
        self.record: dict = {"edges": len(edges)}

    def solve(self) -> None:
        """Run the pose BA, the dense BA, the calibration and the fusion."""
        cfg, record = self.cfg, self.record
        clock = time.perf_counter()
        rig, scale, record["pose_ba"] = pose_ba(self.initial, self.data, cfg)
        record["pose_s"] = time.perf_counter() - clock
        record["intrinsics"] = [self.initial.intr.tolist(), rig.intr.tolist()]
        self.rig = rig
        self.solved["pose"] = ((self.data.prior + scale[:, None, None]).exp(), None)
        clock = time.perf_counter()
        dense = dense_ba(rig, self.data, scale, cfg)
        record["dense_s"] = time.perf_counter() - clock
        depth = dense.log_depth.exp()
        self.solved["direct"] = (depth, None)
        clock = time.perf_counter()
        near = candidate_views(rig, depth, cfg)
        sigma, record["calibration"] = calibrate(rig, dense, near, cfg)
        start = blend(
            dense, sigma, self.data, scale, record["calibration"]["kappa_px2"], cfg
        )
        near = candidate_views(rig, start.exp(), cfg)
        fused, certainty, record["fusion"] = fuse(rig, start, sigma, near, cfg)
        record["fusion_s"] = time.perf_counter() - clock
        self.solved["fused"] = (fused.exp(), certainty.isfinite())

    def run(self, stage: str) -> tuple[Tensor, Rig, Tensor | None, dict]:
        """Return the stage's depth, cameras, finite-sigma mask (fused) and record."""
        assert stage in STAGES, stage
        if not self.solved:
            self.solve()
        depth, certain = self.solved[stage]
        return depth, self.rig, certain, self.record
