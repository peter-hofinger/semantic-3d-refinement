"""Which pixels of posed depth maps hang in the air, and smooth normals for the rest.

Networks blur depth at silhouettes, and those pixels hang between two surfaces. A pixel
goes if

- it lies next to a relative depth step over 5 %;
- two other views see through it: z_j(X) < min_{3 x 3} D_j - max(2 h, 0.01 z), h the
  median footprint of a pixel. Depth alone cannot say which view is wrong, the images
  can: a conflict is excused if the 7 x 7 patch at p, warped into j by the homography of
  p's plane, correlates by at least 0.5 (as in PatchMatch stereo, Schoenberger et al.
  2016). On a flat patch the correlation is undefined and excuses nothing;
- it is a speck: no view confirms it and under 4 of its 8 neighbours continue its plane.

Nothing is added or moved, so the filter only trades coverage for cleanliness. Labels
came out worse when it ran before them (LOG.md, E158j), so it runs last, on request.

**Normals.** On a plane, inverse depth is linear in the pixel: the normal at p is
K^T (a, b, c - a u - b v) of the least-squares fit z_p / z_q = a du + b dv + c over a
5 x 5 window. It is averaged three times over the pixels q around p's projections in all
views (as Keller et al. 2013 find neighbours, without a tree),

    n <- sum_q w_q n_q,   w_q = cos theta_q exp(-2 |x_q - x|^2 / r^2)
                                [n . n_q > cos 30][|n . (x_q - x)| < d],

the weights of a moving least squares projection (Alexa et al. 2003) with a bilateral
cut-off, so that creases stay (Fleishman et al. 2003). Points stay: moving them where
views disagree by a bias puts them on none of the layers (E158f).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from src.refinement.cameras import Cameras, lift, normalized, project

LUMA = (0.299, 0.587, 0.114)
LEAST_CONTRAST = 0.02  # standard deviation of gray in a patch that correlation needs
PATCHES = 1 << 17  # warped at once, for memory


@dataclass(frozen=True, kw_only=True)
class PointConfig:
    """Set in `configs/panoptic_surface.yaml`; h is the median footprint of a pixel."""

    window: int  # pixels to each side that a normal is fitted to
    passes: int  # of the averaging
    stride: int  # pixels between the 3 x 3 neighbours taken in every view
    reach: float  # r, in h
    offset: float  # d, in h, at least; else `slack` of the depth
    bend_deg: float  # between neighbours' normals
    jump: float  # relative depth step
    conflicts: int  # unexcused ones that drop a pixel
    slack: float  # of the depth
    least_slack: float  # in h
    support: float  # correlation that excuses a conflict
    patch: int  # pixels to each side of the patch
    company: int  # of 8 image neighbours, for a point no other view confirms


def footprint(depth: Tensor, cameras: Cameras) -> float:
    """Median size of a pixel on the surfaces, median depth / f."""
    return float(depth.median() / cameras.k[:, 0, 0].median())


def near_jump(depth: Tensor, jump: float) -> Tensor:
    """Pixels (V, H, W) within one pixel of a relative depth step over `jump`."""
    edge = torch.zeros_like(depth)
    for axis in (1, 2):
        size = depth.shape[axis] - 1
        a, b = depth.narrow(axis, 0, size), depth.narrow(axis, 1, size)
        step = ((a - b).abs() > jump * torch.minimum(a, b)).to(depth)
        for start in (0, 1):
            part = edge.narrow(axis, start, size)
            part.copy_(torch.maximum(part, step))
    return functional.max_pool2d(edge[:, None], 3, 1, 1)[:, 0] > 0


def facing_normals(
    depth: Tensor, cameras: Cameras, radius: int, jump: float
) -> tuple[Tensor, Tensor]:
    """Fitted normals (V, H, W, 3) towards each pixel's camera, and cos theta >= 0.

    Window pixels behind a step over `jump` per pixel do not enter the fit.
    """
    ata = torch.zeros((*depth.shape, 3, 3), dtype=depth.dtype, device=depth.device)
    atb = ata[..., 0].clone()
    padded = functional.pad(depth[:, None], (radius,) * 4)[:, 0]
    height, width = depth.shape[1:]
    offsets = range(-radius, radius + 1)
    for dv in offsets:
        for du in offsets:
            top, left = radius + dv, radius + du
            other = padded[:, top : top + height, left : left + width]
            far = jump * max(abs(du), abs(dv), 1)
            near = (other - depth).abs() <= far * torch.minimum(other, depth)
            row = depth.new_tensor([du, dv, 1.0])
            ata += near[..., None, None] * torch.outer(row, row)
            ratio = torch.where(near, depth / other.clamp_min(1e-12), 0.0)
            atb += ratio[..., None] * row
    ata[..., [0, 1], [0, 1]] += 1e-6
    a, b, c = torch.linalg.solve(ata, atb).unbind(-1)
    v, u = torch.meshgrid(
        torch.arange(height, dtype=depth.dtype, device=depth.device),
        torch.arange(width, dtype=depth.dtype, device=depth.device),
        indexing="ij",
    )
    plane = torch.stack((a, b, c - a * u - b * v), -1)
    rotation, centre = cameras.rotation_centre()
    normal = torch.einsum("vab,vcb,vhwc->vhwa", rotation, cameras.k, plane)
    normal = functional.normalize(normal, dim=-1)
    ray = functional.normalize(lift(depth, cameras) - centre[:, None, None], dim=-1)
    cosine = -(ray * normal).sum(-1)
    return torch.where(cosine[..., None] < 0, -normal, normal), cosine.abs()


def correlation(  # noqa: PLR0913, PLR0917 - two images, a plane per point, a patch
    gray: Tensor, cameras: Cameras, view: int, other: int,
    pixel: Tensor, plane: tuple[Tensor, Tensor], radius: int,
) -> Tensor:  # fmt: skip
    """Correlation (N,) of patches around pixels (N, 2) of `view` with those in `other`.

    plane: the points and normals (N, 3) at the pixels; nan where a patch is flat,
    leaves either image or its plane turns away.
    """
    height, width = gray.shape[1:]
    step = torch.arange(-radius, radius + 1, device=pixel.device)
    dv, du = (t.flatten() for t in torch.meshgrid(step, step, indexing="ij"))
    u, v = pixel[:, :1] + du, pixel[:, 1:] + dv
    inside = ((u >= 0) & (u < width) & (v >= 0) & (v < height)).all(1)
    here = gray[view, v.clamp(0, height - 1), u.clamp(0, width - 1)]
    rotation, centre = cameras.rotation_centre()
    image = torch.stack((u, v, torch.ones_like(u)), -1).to(gray)
    ray = image @ torch.linalg.inv(cameras.k[view]).T @ rotation[view].T
    points, normals = plane
    along = ((points - centre[view]) * normals).sum(-1)[:, None]
    slope = torch.einsum("npa,na->np", ray, normals)
    reach = along / torch.where(slope < 0, slope, -1.0)
    world = centre[view] + reach[..., None] * ray
    at, z = project(world, cameras, other)
    ok = inside & ((slope < 0) & (reach > 0) & (z > 0)).all(1)
    ok &= ((at >= 0) & (at <= at.new_tensor([width - 1, height - 1]))).all(-1).all(1)
    grid = normalized(at, height, width)[None]
    there = functional.grid_sample(
        gray[other][None, None], grid, padding_mode="border", align_corners=False
    )[0, 0]
    x, y = (t - t.mean(1, keepdim=True) for t in (here, there))
    sx, sy = x.square().mean(1).sqrt(), y.square().mean(1).sqrt()
    ok &= (sx > LEAST_CONTRAST) & (sy > LEAST_CONTRAST)
    return torch.where(ok, (x * y).mean(1) / (sx * sy).clamp_min(1e-12), torch.nan)


def judged(  # noqa: PLR0913, PLR0917 - the maps of all views, their rig, the settings
    gray: Tensor, depth: Tensor, points: Tensor, normals: Tensor,
    cameras: Cameras, trusted: Tensor, cell: float, cfg: PointConfig,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """Count, per pixel (V, H, W), its unexcused conflicts and the views that agree."""
    views, height, width = depth.shape
    far = torch.where(trusted, depth, torch.inf)
    nearest = -functional.max_pool2d(-far[:, None], 3, 1, 1)[:, 0]
    against = torch.zeros(depth.shape, dtype=torch.int64, device=depth.device)
    agree = torch.zeros_like(against)
    slack = (cfg.slack * depth).clamp_min(cfg.least_slack * cell)
    for other in range(views):
        image, z = project(points, cameras, other)
        spot = image.round()
        inside = (z > 0) & (spot >= 0).all(-1)
        inside &= (spot[..., 0] < width) & (spot[..., 1] < height)
        inside &= trusted
        inside[other] = False
        u = spot[..., 0].clamp(0, width - 1).long()
        v = spot[..., 1].clamp(0, height - 1).long()
        wall = nearest[other, v, u]
        front = inside & torch.isfinite(wall) & (z < wall - slack)
        agree += inside & ((z - far[other, v, u]).abs() < slack)
        i, row, col = front.nonzero(as_tuple=True)
        for some in torch.arange(len(i), device=i.device).split(PATCHES):
            for view in i[some].unique().tolist():
                mine = some[i[some] == view]
                r, s = row[mine], col[mine]
                alike = correlation(
                    gray, cameras, view, other, torch.stack((s, r), -1),
                    (points[view, r, s], normals[view, r, s]), cfg.patch,
                )  # fmt: skip
                front[view, r, s] = ~(alike >= cfg.support)
        against += front
    return against, agree


def company(
    points: Tensor, normals: Tensor, keep: Tensor, cell: float, cfg: PointConfig
) -> Tensor:
    """Count, per pixel (V, H, W), the kept 8-neighbours that continue its plane."""
    out = torch.zeros(keep.shape, dtype=torch.int64, device=keep.device)
    height, width = keep.shape[1:]
    for dv, du in ((0, 1), (1, -1), (1, 0), (1, 1)):
        a = (slice(None), slice(0, height - dv), slice(max(-du, 0), width - max(du, 0)))
        b = (slice(None), slice(dv, height), slice(max(du, 0), width - max(-du, 0)))
        gap = points[b] - points[a]
        fits = keep[a] & keep[b]
        fits &= (normals[a] * normals[b]).sum(-1) > np.cos(np.radians(cfg.bend_deg))
        for normal in (normals[a], normals[b]):
            fits &= (gap * normal).sum(-1).abs() < cfg.offset * cell
        out[a] += fits
        out[b] += fits
    return out


def averaged(  # noqa: PLR0913, PLR0917 - the maps of all views, their rig, the settings
    points: Tensor, normals: Tensor, weight: Tensor, depth: Tensor,
    cameras: Cameras, cell: float, cfg: PointConfig,
) -> Tensor:  # fmt: skip
    """One pass over the normals (V, H, W, 3); a pixel of weight 0 takes no part."""
    views, height, width = depth.shape
    level = np.cos(np.radians(cfg.bend_deg))
    limit = (cfg.slack * depth).clamp_min(cfg.offset * cell)
    turned = weight[..., None] * normals
    steps = (-cfg.stride, 0, cfg.stride)
    for other in range(views):
        image, z = project(points, cameras, other)
        spot = image.round().long()
        for dv in steps:
            for du in steps:
                u, v = spot[..., 0] + du, spot[..., 1] + dv
                ok = (z > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
                u, v = u.clamp(0, width - 1), v.clamp(0, height - 1)
                gap, near = points[other, v, u] - points, normals[other, v, u]
                ok &= (near * normals).sum(-1) > level
                ok &= (gap * normals).sum(-1).abs() < limit
                ok[other] &= du != 0 or dv != 0
                apart = gap.square().sum(-1) / (cfg.reach * cell) ** 2
                share = weight[other, v, u] * torch.exp(-2 * apart) * ok
                turned += share[..., None] * near
    return torch.where(
        (weight > 0)[..., None], functional.normalize(turned, dim=-1), normals
    )


@torch.no_grad()
def visible_points(
    images: Tensor, depth: Tensor, cameras: Cameras, cfg: PointConfig
) -> tuple[Tensor, Tensor]:
    """Pixels (V, H, W) that pass the filter, and all normals (V, H, W, 3).

    images: (V, H, W, 3) in [0, 1]. A dropped pixel keeps its fitted normal.
    """
    assert images.shape == (*depth.shape, 3), images.shape
    assert (depth > 0).all() and torch.isfinite(depth).all(), "depth must be positive"
    cell, points = footprint(depth, cameras), lift(depth, cameras)
    normals, cosine = facing_normals(depth, cameras, cfg.window, cfg.jump)
    gray = images.to(depth) @ depth.new_tensor(LUMA)
    steady = ~near_jump(depth, cfg.jump)
    against, agree = judged(gray, depth, points, normals, cameras, steady, cell, cfg)
    solid = steady & (against < cfg.conflicts)
    keep = solid & (
        (agree > 0) | (company(points, normals, solid, cell, cfg) >= cfg.company)
    )
    weight = torch.where(keep, cosine.clamp_min(0.05), 0.0)
    for _ in range(cfg.passes):
        normals = averaged(points, normals, weight, depth, cameras, cell, cfg)
    assert torch.isfinite(normals).all(), "a normal is not finite"
    return keep, normals
