"""Pinhole cameras as bundle adjustment needs them: lift, project, move, overlap.

Pixel centres are at integers, poses are world to camera and move by
T = exp(xi^) T^0 on SE(3). Two views are covisible by the share of one's pixels that the
other sees at an agreeing depth.
"""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812


class Cameras(NamedTuple):
    """Pinholes (pixel centres at integers) and world-to-camera poses of V views."""

    k: Tensor  # (V, 3, 3)
    world_to_cam: Tensor  # (V, 4, 4)

    @classmethod
    def from_centres(cls, k: Tensor, rotation: Tensor, centre: Tensor) -> "Cameras":
        """Build from camera-to-world rotations (V, 3, 3) and centres (V, 3)."""
        pose = torch.eye(4, dtype=k.dtype, device=k.device).repeat(len(k), 1, 1)
        pose[:, :3, :3] = rotation.mT
        pose[:, :3, 3] = -(rotation.mT @ centre[..., None])[..., 0]
        return cls(k, pose)

    def rotation_centre(self) -> tuple[Tensor, Tensor]:
        """Return the camera-to-world rotations and the centres."""
        rotation = self.world_to_cam[:, :3, :3].mT
        centre = -(rotation @ self.world_to_cam[:, :3, 3:])[..., 0]
        return rotation, centre


def se3_exp(xi: Tensor) -> Tensor:
    """Return exp(xi^) (V, 4, 4) of twists (V, 6): rotation part first."""
    assert xi.ndim == 2 and xi.shape[1] == 6, xi.shape  # noqa: PLR2004
    wx, wy, wz = xi[:, 0], xi[:, 1], xi[:, 2]
    zero = torch.zeros_like(wx)
    hat = torch.stack(
        [
            torch.stack([zero, -wz, wy, xi[:, 3]], -1),
            torch.stack([wz, zero, -wx, xi[:, 4]], -1),
            torch.stack([-wy, wx, zero, xi[:, 5]], -1),
            torch.stack([zero, zero, zero, zero], -1),
        ],
        dim=1,
    )
    return torch.linalg.matrix_exp(hat)


def pixels(u: Tensor, height: int, width: int) -> Tensor:
    """Return pixel indices (centres at integers) of normalized points (..., 2)."""
    size = torch.tensor([width, height], dtype=u.dtype, device=u.device)
    return (u + 1) / 2 * size - 0.5


def normalized(p: Tensor, height: int, width: int) -> Tensor:
    """Return the normalized [-1, 1] points of pixel indices (..., 2)."""
    size = torch.tensor([width, height], dtype=p.dtype, device=p.device)
    return (p + 0.5) / size * 2 - 1


def sample(maps: Tensor, view: Tensor, u: Tensor) -> Tensor:
    """Sample maps (V, H, W) bilinearly at u (M, 2) of view (M,); border padded.

    The views are the slices of one volume, queried exactly at their centres, so one
    `grid_sample` serves every match.
    """
    z = (2 * view + 1).to(u.dtype) / len(maps) - 1
    grid = torch.cat([u, z[:, None]], dim=-1)
    out = F.grid_sample(
        maps[None, None],
        grid[None, None, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return out[0, 0, 0, 0]


def lift(depth: Tensor, cameras: Cameras) -> Tensor:
    """Return the world points (V, H, W, 3) of z-depth maps."""
    views, height, width = depth.shape
    v, u = torch.meshgrid(
        torch.arange(height, dtype=depth.dtype, device=depth.device),
        torch.arange(width, dtype=depth.dtype, device=depth.device),
        indexing="ij",
    )
    grid = torch.stack([u, v, torch.ones_like(u)], -1)
    rays = torch.einsum("vab,hwb->vhwa", torch.linalg.inv(cameras.k), grid)
    rotation, centre = cameras.rotation_centre()
    point = torch.einsum("vab,vhwb->vhwa", rotation, rays * depth[..., None])
    assert point.shape == (views, height, width, 3), point.shape
    return point + centre[:, None, None]


def project(world: Tensor, cameras: Cameras, view: int) -> tuple[Tensor, Tensor]:
    """Return pixel indices (..., 2) and z (...,) of world points in one view."""
    pose = cameras.world_to_cam[view]
    cam = world @ pose[:3, :3].T + pose[:3, 3]
    z = cam[..., 2]
    image = (cam / z[..., None].clamp_min(1e-6)) @ cameras.k[view, :2].T
    return image, z


def landing(
    world: Tensor, depth: Tensor, cameras: Cameras, view: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return where (N, 3) points fall: u, z, the view's depth there, inside."""
    height, width = depth.shape[1:]
    image, z = project(world, cameras, view)
    u = normalized(image, height, width)
    inside = (z > 0) & (u.abs() <= 1).all(-1)
    index = torch.full((len(u),), view, device=u.device)
    return u, z, sample(depth, index, u.clamp(-1, 1)), inside


@torch.no_grad()
def covisibility(depth: Tensor, cameras: Cameras, rel: float) -> Tensor:
    """Return v (V, V): share of view i's pixels seen by j at an agreeing depth."""
    world = lift(depth, cameras)
    views = len(depth)
    out = torch.zeros((views, views), device=depth.device)
    for i in range(views):
        for j in range(views):
            if i == j:
                continue
            _, z, there, inside = landing(world[i].reshape(-1, 3), depth, cameras, j)
            out[i, j] = (inside & ((z - there).abs() < rel * there)).float().mean()
    return out


def covisible_pairs(overlap: Tensor, minimum: float) -> list[tuple[int, int]]:
    """Return the undirected pairs (i < j) with max(v_ij, v_ji) >= minimum."""
    both = torch.maximum(overlap, overlap.T).triu(1)
    return [(int(i), int(j)) for i, j in (both >= minimum).nonzero()]
