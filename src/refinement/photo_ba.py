"""Edge-aware dense photometric bundle adjustment of a frozen backbone (E102a, #102).

Idea: a feed-forward model's depth, poses and focal length are consistent with the
images only up to its own errors, so the images themselves can correct them. Every
pixel of every view is lifted with the current depth, projected into its 4 most
overlapping views and compared in gray; depth, poses and focal length move together to
lower that cost, anchored to the prediction (all unknowns start at zero = the backbone).
Found by an autoresearch run (Neon / Opus, SAGE-10k, K = 16; protocol in issue #102).

  E = E_photo + w_prior E_prior + w_tan E_tan + w_edge E_edge

  depth     D_L = avgpool_L(D0) exp(c_L + avgpool_L(M e)),
            c_L = up(g) + s[segment] + up(r)   (view grid + per-(view, segment) scale
            + dense residual), M the edge mask, e a free full-resolution residual
  E_photo   mean_p min_j rho(10 |gray_j(pi_j(X_p)) - gray_i(p)|), rho = c / (c + tau),
            j over the view's sources; out of view costs 1 (no gating, so the overlap
            cannot shrink to lower the energy), no texture weighting
  E_prior   mean c_L^2 (the edge residual is free)
  E_tan     mean over smooth neighbour pairs of (v . n)^2 / |v|^2: lifted neighbour
            vectors lie in the tangent plane of a monocular normal n (shape up to scale)
  E_edge    sum_M (log D0 + c + e - log D_snap)^2 / (2 sigma^2) / (N H W): a soft pull
            of depth-edge pixels to a snapped depth D_snap, which the photometric and
            tangent terms may override (a joint optimum, not "adjust, then snap")

D_snap re-extrapolates each ramp pixel (the blurred pixels at a depth edge, where a
feed-forward model averages the two surfaces) from the inverse-depth tangent plane of
its best interior neighbour, the neighbour chosen by a spatial kernel, how clean its
surface is and how close a monocular depth (DepthPro) says it lies to the pixel.
Coarse to fine over `levels`, one Adam over all unknowns, state carried across levels.

Intrinsics use integer pixel centres (`scene_from_geometry`'s convention). The code
follows the reference `train_cd.py::photo_ba` at commit ce70e8b of
peter-hofinger/autoresearch-3d-post-hoc; where it and the protocol text differ, the
code is the reference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

MIN_DEPTH = 0.05  # m, a depth or a source's z below it is invalid
INVERSE_RANGE = (0.08, 15.0)  # valid snapped inverse depth, 1 / m
MIN_WEIGHT = 1e-6  # total affinity below which a ramp pixel has no interior neighbour


@dataclass(frozen=True)
class PhotoBAConfig:
    """Every setting of the method; the defaults are the protocol's."""

    levels: tuple[int, ...] = (2, 1)  # pyramid levels, coarse to fine
    steps: int = 75  # Adam steps per level
    n_src: int = 4
    tau: float = 0.5  # photometric robustifier c / (c + tau)
    grid: int = 2  # per-view log-depth grid resolution
    res_down: int = 4  # the dense residual lives at 1 / res_down
    min_segment: int = 200  # px a segment needs for its own scale
    lr_pose: float = 3e-4
    lr_focal: float = 1e-3
    lr_depth: float = 1e-3  # grid and segment scales
    lr_dense: float = 1e-3
    lr_edge: float = 1e-2
    w_prior: float = 100.0
    w_tan: float = 1.0
    w_edge: float = 0.3
    edge_sigma: float = 0.02
    tan_edge: float = 0.05  # log-depth jump above which a pair is no smooth pair
    depth_range: tuple[float, float] = (0.06, 9.9)  # m, the output's clamp
    edge: bool = True  # False: no edge mask, residual or term (the ladder's rung below)
    snap_radius: int = 7
    snap_sigma_space: float = 4.0
    snap_sigma_prior: float = 0.025  # DepthPro log-depth similarity of a candidate
    snap_ramp: float = 0.03  # a ramp pixel's 3 x 3 log-depth range
    snap_ramp_ring: float = 0.018  # ... within the ring of a DepthPro edge
    snap_prior_ring: float = 0.08  # DepthPro range that makes the ring
    snap_prior_ramp: float = 0.12  # DepthPro range that makes a ramp by itself
    snap_ring: int = 5  # ring (dilation) size
    snap_interior: float = 0.015  # scale of a neighbour's own log-depth range
    snap_prior_clean: float = 0.03  # DepthPro range below which a neighbour is clean
    snap_coherent: float = 0.03  # relative spread of the averaged candidates


@dataclass(frozen=True)
class BAInputs:
    """One scene's predictions, no ground truth; OpenCV cameras, integer centres."""

    depth: Tensor  # (N, H, W) z-depth
    confidence: Tensor  # (N, H, W), the backbone's, > 0
    k: Tensor  # (N, 3, 3) pinhole
    cam_to_world: Tensor  # (N, 4, 4)
    gray: Tensor  # (N, H, W) in [0, 1]
    normals: Tensor  # (N, H, W, 3) unit, camera frame, facing the camera (n_z < 0)
    prior_depth: Tensor  # (N, H, W) monocular depth, any scale
    segments: Tensor  # (N, H, W) int64 instance ids of the view, 0 or any id = none

    def __post_init__(self) -> None:
        """Assert shapes, dtypes, ranges and finiteness."""
        n, h, w = self.depth.shape
        shapes = {
            "confidence": (n, h, w),
            "k": (n, 3, 3),
            "cam_to_world": (n, 4, 4),
            "gray": (n, h, w),
            "normals": (n, h, w, 3),
            "prior_depth": (n, h, w),
            "segments": (n, h, w),
        }
        for name, shape in shapes.items():
            assert getattr(self, name).shape == shape, (name, getattr(self, name).shape)
        assert self.segments.dtype == torch.int64, self.segments.dtype
        for name in ("depth", "confidence", "k", "cam_to_world", "gray", "normals"):
            tensor = getattr(self, name)
            assert tensor.dtype == torch.float32, (name, tensor.dtype)
            assert torch.isfinite(tensor).all(), name
        assert (self.depth > 0).all() and (self.confidence > 0).all()
        assert (self.gray >= 0).all() and (self.gray <= 1).all()
        assert torch.isfinite(self.prior_depth).all() and (self.prior_depth > 0).all()
        norms = self.normals.norm(dim=-1)
        assert ((norms - 1).abs() < 1e-3).all(), "normals must be unit"  # noqa: PLR2004

    def to(self, device: torch.device) -> BAInputs:
        """Return the inputs on `device`."""
        return BAInputs(
            **{f.name: getattr(self, f.name).to(device) for f in fields(self)}
        )


@dataclass(frozen=True)
class BAResult:
    """Refined depth (N, H, W), cameras and what the run measured."""

    depth: Tensor
    cam_to_world: Tensor
    k: Tensor
    log: dict[str, float]


def confidence_weight(confidence: Tensor) -> Tensor:
    """Return clamp(1 - 1 / max(C, 1), 0.05, 1): small where the backbone doubts."""
    return (1.0 - 1.0 / confidence.clamp_min(1.0)).clamp(0.05, 1.0)


def log_range(x: Tensor) -> Tensor:
    """Return the 3 x 3 range (max - min) of log max(x, 0.05), (N, H, W)."""
    log = x.clamp_min(MIN_DEPTH).log()[:, None]
    return (F.max_pool2d(log, 3, 1, 1) + F.max_pool2d(-log, 3, 1, 1))[:, 0]


def inverse_depth_planes(depth: Tensor) -> Tensor:
    """Return (su, sv, rho) (N, 3, H, W): inverse depth, central-difference slopes."""
    rho = 1.0 / depth.clamp_min(MIN_DEPTH)
    su = 0.5 * F.pad(rho[:, :, 2:] - rho[:, :, :-2], (1, 1, 0, 0), mode="replicate")
    sv = 0.5 * F.pad(rho[:, 2:, :] - rho[:, :-2, :], (0, 0, 1, 1), mode="replicate")
    return torch.stack([su, sv, rho], dim=1)


def snap_edges(
    depth: Tensor, prior: Tensor, confidence: Tensor, cfg: PhotoBAConfig
) -> Tensor:
    """Return `depth` with its ramp pixels re-extrapolated from interior neighbours.

    A ramp pixel takes the inverse-depth plane of the neighbour (within `snap_radius`)
    of highest affinity (spatial kernel x cleanliness x prior-depth similarity),
    averaged with the candidates that agree with it within `snap_coherent`; the other
    pixels are unchanged.
    """
    assert depth.ndim == 3 and prior.shape == depth.shape == confidence.shape  # noqa: PLR2004
    n, h, w = depth.shape
    r = cfg.snap_radius
    size, pad = 2 * r + 1, (r,) * 4
    offsets = torch.arange(-r, r + 1, device=depth.device, dtype=depth.dtype)
    dv, du = torch.meshgrid(offsets, offsets, indexing="ij")
    spatial = torch.exp(-(du**2 + dv**2) / (2 * cfg.snap_sigma_space**2))
    spatial = spatial.reshape(1, -1, 1)
    log_prior = prior.clamp(MIN_DEPTH, 50.0).log()
    range_prior = log_range(prior)
    own = log_range(depth)
    edge_prior = (range_prior > cfg.snap_prior_ring).float()[:, None]
    ring = F.max_pool2d(edge_prior, cfg.snap_ring, 1, cfg.snap_ring // 2)[:, 0].bool()
    ramp = (
        (own > cfg.snap_ramp)
        | (ring & (own > cfg.snap_ramp_ring))
        | (range_prior > cfg.snap_prior_ramp)
    )
    clean = (
        torch.exp(-own / cfg.snap_interior)
        * confidence_weight(confidence)
        * torch.exp(-(range_prior - cfg.snap_prior_clean).clamp_min(0) / 0.03)
    )
    planes = inverse_depth_planes(depth)
    out = depth.clone()
    for v in range(n):
        if not ramp[v].any():
            continue
        p = F.unfold(F.pad(planes[v : v + 1], pad, mode="replicate"), size)
        p = p.view(3, size * size, h * w)
        affinity = spatial * F.unfold(
            F.pad(clean[v : v + 1, None], pad, mode="replicate"), size
        )
        centre = log_prior[v : v + 1, None]
        around = F.unfold(F.pad(centre, pad, mode="replicate"), size)
        affinity = affinity * torch.exp(
            -(around - centre.view(1, 1, -1)).abs() / cfg.snap_sigma_prior
        )
        # a neighbour's plane evaluated at the pixel: rho - su du - sv dv, du = q - p
        rho = p[2] - p[0] * du.reshape(-1, 1) - p[1] * dv.reshape(-1, 1)
        low, high = INVERSE_RANGE
        valid = torch.isfinite(rho) & (rho > low) & (rho < high)
        affinity = affinity[0] * valid
        best = torch.gather(rho, 0, affinity.argmax(0, keepdim=True))
        near = ((rho - best).abs() / best.clamp_min(1e-3)) < cfg.snap_coherent
        weight = affinity * near
        total = weight.sum(0)
        candidates = torch.where(valid, rho, torch.zeros_like(rho))
        mean = (weight * candidates).sum(0) / total.clamp_min(1e-8)
        snapped = (1.0 / mean.clamp_min(low)).clamp(MIN_DEPTH, 12.0).view(h, w)
        out[v] = torch.where(
            (total.view(h, w) > MIN_WEIGHT) & ramp[v], snapped, depth[v]
        )
    return out


def scale_intrinsics(k: Tensor, factor: int) -> Tensor:
    """Return the pinholes of an image shrunk by `factor` (pooling), integer centres."""
    out = k.clone()
    out[:, :2] /= factor
    out[:, :2, 2] = (k[:, :2, 2] + 0.5) / factor - 0.5
    return out


def scale_focal(k: Tensor, kappa: Tensor) -> Tensor:
    """Return k with fx and fy times exp(kappa), the principal point fixed."""
    out = k.clone()
    out[:, 0, 0] = k[:, 0, 0] * kappa.exp()
    out[:, 1, 1] = k[:, 1, 1] * kappa.exp()
    return out


def rodrigues(omega: Tensor) -> Tensor:
    """Return Exp(omega) (N, 3, 3) of axis-angle vectors (N, 3); finite at omega = 0."""
    theta = omega.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    axis = omega / theta
    cross = torch.zeros(len(omega), 3, 3, dtype=omega.dtype, device=omega.device)
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = (
        -axis[:, 2],
        axis[:, 1],
        -axis[:, 0],
    )
    cross = cross - cross.transpose(1, 2)
    theta = theta[..., None]
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    return eye + theta.sin() * cross + (1 - theta.cos()) * cross @ cross


def apply_pose_update(cam_to_world: Tensor, xi: Tensor) -> Tensor:
    """Return P [Exp(omega) tau; 0 1], right-multiplied, xi = (omega, tau)."""
    update = torch.eye(4, dtype=xi.dtype, device=xi.device).repeat(len(xi), 1, 1)
    update[:, :3, :3] = rodrigues(xi[:, :3])
    update[:, :3, 3] = xi[:, 3:]
    return cam_to_world @ update


def camera_points(depth: Tensor, k: Tensor) -> Tensor:
    """Lift (N, H, W) z-depth with pinholes (N, 3, 3) to camera points (N, H, W, 3)."""
    n, h, w = depth.shape
    v, u = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    fx, fy = k[:, 0, 0].view(n, 1, 1), k[:, 1, 1].view(n, 1, 1)
    x = (u[None] - k[:, 0, 2].view(n, 1, 1)) / fx
    y = (v[None] - k[:, 1, 2].view(n, 1, 1)) / fy
    return torch.stack([x * depth, y * depth, depth], dim=-1)


def world_points(depth: Tensor, k: Tensor, cam_to_world: Tensor) -> Tensor:
    """Lift (N, H, W) z-depth to world points (N, H, W, 3)."""
    cam = camera_points(depth, k)
    rot, trans = cam_to_world[:, :3, :3], cam_to_world[:, :3, 3]
    return torch.einsum("nij,nhwj->nhwi", rot, cam) + trans[:, None, None]


def source_views(depth: Tensor, k: Tensor, cam_to_world: Tensor, n_src: int) -> Tensor:
    """Return (N, n_src): per view the other views that see most of its points.

    Every 8th pixel is lifted; a view's score is the share of those that land inside
    its image with z > 0.05.
    """
    n, h, w = depth.shape
    assert 0 < n_src < n, (n_src, n)
    points = world_points(depth[:, ::8, ::8], scale_intrinsics(k, 8), cam_to_world)
    points = points.reshape(n, -1, 3)
    w2c = torch.linalg.inv(cam_to_world)
    seen = torch.zeros(n, n, device=depth.device)
    for j in range(n):
        cam = torch.einsum("ij,nkj->nki", w2c[j, :3, :3], points) + w2c[j, :3, 3]
        z = cam[..., 2].clamp_min(1e-3)
        u = cam[..., 0] / z * k[j, 0, 0] + k[j, 0, 2]
        v = cam[..., 1] / z * k[j, 1, 1] + k[j, 1, 2]
        inside = (
            (cam[..., 2] > MIN_DEPTH)
            & (u >= 0)
            & (u <= w - 1)
            & (v >= 0)
            & (v <= h - 1)
        )
        seen[:, j] = inside.float().mean(1)
    seen.fill_diagonal_(-1)
    return seen.topk(n_src, dim=1).indices


def segment_table(segments: Tensor, min_px: int) -> Tensor:
    """Return (N, H, W) unknown indices: one per (view, segment of >= min_px px).

    Within a view every id, including 0, with at least `min_px` pixels gets its own
    index; its smaller segments share one extra "rest" index. Indices run across views.
    """
    out, offset = torch.zeros_like(segments), 0
    for v, view in enumerate(segments):
        _, inverse, counts = torch.unique(view, return_inverse=True, return_counts=True)
        big = counts >= min_px
        lut = torch.where(big, torch.cumsum(big.long(), 0), torch.zeros_like(counts))
        out[v] = lut[inverse] + offset
        offset += int(big.sum()) + 1
    return out


def photometric_energy(  # noqa: PLR0913, PLR0917 - six distinct tensors, one contract
    depth: Tensor,
    k: Tensor,
    cam_to_world: Tensor,
    gray: Tensor,
    src: Tensor,
    tau: float,
) -> Tensor:
    """Return the mean robustified min-over-sources gray cost of the views (scalar)."""
    _, h, w = depth.shape
    cam = camera_points(depth, k)
    rel = torch.linalg.inv(cam_to_world)[src] @ cam_to_world[:, None]  # (N, S, 4, 4)
    costs = []
    for s in range(src.shape[1]):
        j = src[:, s]
        moved = (
            torch.einsum("nij,nhwj->nhwi", rel[:, s, :3, :3], cam)
            + rel[:, s, None, None, :3, 3]
        )
        z = moved[..., 2]
        zc = z.clamp_min(1e-3)
        u = moved[..., 0] / zc * k[j, 0, 0].view(-1, 1, 1) + k[j, 0, 2].view(-1, 1, 1)
        v = moved[..., 1] / zc * k[j, 1, 1].view(-1, 1, 1) + k[j, 1, 2].view(-1, 1, 1)
        grid = torch.stack([2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1], dim=-1)
        warped = F.grid_sample(
            gray[j][:, None],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]
        cost = 10 * (warped - gray).abs()
        robust = cost / (cost + tau)
        inside = (grid.abs() <= 1).all(-1) & (z > MIN_DEPTH)
        costs.append(torch.where(inside, robust, torch.ones_like(robust)))
    return torch.stack(costs).min(0).values.mean()


def tangent_energy(
    depth: Tensor, k: Tensor, normals: Tensor, smooth_u: Tensor, smooth_v: Tensor
) -> Tensor:
    """Return the squared sine between lifted neighbour vectors and the normal's plane.

    Right and down neighbours, the normal taken at the far pixel; each direction is
    averaged over the pairs `smooth_u` / `smooth_v` (1 = no depth discontinuity). The
    sine uses the vector's own length, so depth scale does not matter.
    """
    cam = camera_points(depth, k)
    vx, vy = cam[:, :, 1:] - cam[:, :, :-1], cam[:, 1:] - cam[:, :-1]
    tx = (vx * normals[:, :, 1:]).sum(-1).pow(2) / vx.pow(2).sum(-1).clamp_min(1e-10)
    ty = (vy * normals[:, 1:]).sum(-1).pow(2) / vy.pow(2).sum(-1).clamp_min(1e-10)
    return (smooth_u * tx).sum() / smooth_u.sum() + (
        smooth_v * ty
    ).sum() / smooth_v.sum()


def edge_energy(
    log_depth: Tensor, log_target: Tensor, mask: Tensor, sigma: float
) -> Tensor:
    """Return sum_M (log D - log D_snap)^2 / (2 sigma^2) over all N H W pixels."""
    return (mask * (log_depth - log_target) ** 2 / (2 * sigma**2)).sum() / mask.numel()


class Unknowns(torch.nn.Module):
    """The adjustment's parameters, all zero = the backbone's prediction."""

    def __init__(
        self, n: int, h: int, w: int, n_segments: int, cfg: PhotoBAConfig
    ) -> None:
        """Allocate poses, focal, grid, segment scales, dense and edge residuals."""
        super().__init__()
        self.xi = torch.nn.Parameter(torch.zeros(n, 6))
        self.kappa = torch.nn.Parameter(torch.zeros(1))
        self.grid = torch.nn.Parameter(torch.zeros(n, 1, cfg.grid, cfg.grid))
        self.segment = torch.nn.Parameter(torch.zeros(n_segments))
        self.dense = torch.nn.Parameter(
            torch.zeros(n, 1, h // cfg.res_down, w // cfg.res_down)
        )
        self.edge = torch.nn.Parameter(torch.zeros(n, h, w))

    def log_correction(self, ids: Tensor) -> Tensor:
        """Return c = up(g) + s[ids] + up(r) at the resolution of `ids` (N, h, w)."""
        size = tuple(ids.shape[1:])
        grid = F.interpolate(self.grid, size=size, mode="bilinear", align_corners=True)
        dense = F.interpolate(
            self.dense, size=size, mode="bilinear", align_corners=False
        )
        return grid[:, 0] + self.segment[ids] + dense[:, 0]


def pooled(x: Tensor, level: int) -> Tensor:
    """Return (N, H, W) average-pooled by `level` (identity at 1)."""
    return F.avg_pool2d(x[:, None], level)[:, 0] if level > 1 else x


def refine(inputs: BAInputs, cfg: PhotoBAConfig) -> BAResult:
    """Run the adjustment from the backbone's prediction; see the module docstring."""
    d0, k0, p0 = inputs.depth, inputs.k, inputs.cam_to_world
    n, h, w = d0.shape
    device = d0.device
    src = source_views(d0, k0, p0, cfg.n_src)
    ids = segment_table(inputs.segments, cfg.min_segment)
    snapped = (
        snap_edges(d0, inputs.prior_depth, inputs.confidence, cfg) if cfg.edge else d0
    )
    mask = (snapped != d0).float()
    log_snapped, log_d0 = snapped.log(), d0.log()
    unknowns = Unknowns(n, h, w, int(ids.max()) + 1, cfg).to(device)
    groups = [
        {"params": [unknowns.xi], "lr": cfg.lr_pose},
        {"params": [unknowns.kappa], "lr": cfg.lr_focal},
        {"params": [unknowns.grid, unknowns.segment], "lr": cfg.lr_depth},
        {"params": [unknowns.dense], "lr": cfg.lr_dense},
        {"params": [unknowns.edge], "lr": cfg.lr_edge},
    ]
    optimizer = torch.optim.Adam(groups)
    log = {"edge_share": float(mask.mean()), "segments": float(ids.max() + 1)}
    t0 = time.perf_counter()
    for level in cfg.levels:
        gray, dl = pooled(inputs.gray, level), pooled(d0, level)
        k_level = scale_intrinsics(k0, level) if level > 1 else k0
        ids_l = (
            ids
            if level == 1
            else F.interpolate(
                ids[:, None].float(), size=tuple(dl.shape[1:]), mode="nearest"
            )[:, 0].long()
        )
        normals = inputs.normals
        if level > 1:
            normals = F.normalize(
                F.avg_pool2d(normals.permute(0, 3, 1, 2), level).permute(0, 2, 3, 1),
                dim=-1,
            )
        log_dl = dl.log()
        smooth_u = ((log_dl[:, :, 1:] - log_dl[:, :, :-1]).abs() < cfg.tan_edge).float()
        smooth_v = ((log_dl[:, 1:] - log_dl[:, :-1]).abs() < cfg.tan_edge).float()
        for step in range(cfg.steps):
            c = unknowns.log_correction(ids_l)
            free = pooled(mask * unknowns.edge, level)
            depth = dl * (c + free).exp()
            poses = apply_pose_update(p0, unknowns.xi)
            k = scale_focal(k_level, unknowns.kappa)
            e_photo = photometric_energy(depth, k, poses, gray, src, cfg.tau)
            e_prior = c.pow(2).mean()
            full = (
                c
                if level == 1
                else F.interpolate(
                    c[:, None], size=(h, w), mode="bilinear", align_corners=False
                )[:, 0]
            )
            e_edge = edge_energy(
                log_d0 + full + unknowns.edge, log_snapped, mask, cfg.edge_sigma
            )
            e_tan = tangent_energy(depth, k, normals, smooth_u, smooth_v)
            loss = (
                e_photo
                + cfg.w_prior * e_prior
                + cfg.w_tan * e_tan
                + cfg.w_edge * e_edge
            )
            assert torch.isfinite(loss), (level, step)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        full = unknowns.log_correction(ids) + mask * unknowns.edge
        low, high = cfg.depth_range
        depth = (d0 * full.exp()).clamp(low, high)
        poses, k = apply_pose_update(p0, unknowns.xi), scale_focal(k0, unknowns.kappa)
        if device.type == "cuda":
            torch.cuda.synchronize()
        log["seconds"] = time.perf_counter() - t0
        log["focal_scale"] = float(unknowns.kappa.exp())
        for name, d, kk, pp in (("raw", d0, k0, p0), ("final", depth, k, poses)):
            log[f"photo_{name}"] = float(
                photometric_energy(d, kk, pp, inputs.gray, src, cfg.tau)
            )
    assert depth.shape == d0.shape and torch.isfinite(depth).all()
    assert torch.isfinite(poses).all() and torch.isfinite(k).all()
    return BAResult(depth.detach(), poses.detach(), k.detach(), log)
