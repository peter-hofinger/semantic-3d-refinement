"""Occupancy of the voxel grid from Deja View's points (issue #69, E69f).

The coarse stage of issue #69's generator: it predicts which voxels hold surface, so the
fine stage (`voxel_children`, trained on oracle voxels) can place points inside them
without the ground truth. Frame and grid are the fine stage's (`grid_of` on Deja View's
raw-ray points in its own frame), so the two stages chain voxel for voxel.

Target: a voxel is occupied iff it holds a GT point (every pixel of the 20 views at full
size, in Deja View's frame), exactly the fine stage's oracle parents. It is a fixed
binary label, so BCE reaches 0 at the target.

Input per voxel: the 20 statistics of its Deja View points (`voxel_stats`); a voxel
without a point gets the empty statistics (empty flag 1, the rest 0). Deja View's
voxels alone hold 52-92 % of the GT voxels on dev and val; the rest have no point, and
their inputs equal those of the empty space around them, so no per-voxel model can find
them: only the neighbourhood can. Hence a convolutional net over the grid.

Model: a 3D U-Net (Ronneberger et al. 2015; Cicek et al. 2016) without normalisation:
per level two 3x3x3 convolutions with ReLU, a stride-2 convolution down, a stride-2
transposed convolution up, skip concatenation, a 1x1x1 convolution to one logit per
voxel. Loss: BCE over every voxel of the grid, mean; the logit's bias starts at the
occupancy rate. Probabilities stay calibrated; the threshold that turns them into
parents is chosen on dev.

Image features (E69h): the 20 statistics only describe voxels Deja View put points in.
GenRecon (2026, arXiv 2605.23888) and Pixal3D (Li et al. 2026) instead lift image
features to every voxel by its camera projection, so a voxel Deja View missed still
sees what each view shows along its ray. `project_features` samples the PCA-reduced
DINOv2 patch features (`backbone/dinov2.py`) at the projection pi(K_v, T_v^-1 c) of
each voxel centre c into each view v (Deja View's own pinhole cameras, which put its
raw points within 1 px of their pixels on the bedroom), bilinearly between patch
centres, and averages over the views that see c in front of the camera and inside the
image: f(c) = sum_v m_v(c) F_v(pi_v(c)) / max(1, sum_v m_v(c)). GenRecon learns this
fusion; the mean is its simplest permutation-invariant form. With `spread`, the
per-channel standard deviation over the same views follows the mean: the views agree at
a surface they all see and disagree in free space or behind an occluder, the
photo-consistency that multi-view stereo's cost volumes build on (e.g. MVSNet's
variance cost, Yao et al. 2018); a mean alone discards it. The fraction of views that
see c is the last channel. No occlusion test: whether c lies before, on or behind Deja
View's surface is left to the agreement and the statistics around it.
"""

import dataclasses
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812 - PyTorch's convention
from torch.utils.checkpoint import checkpoint

from src.refinement.voxel_children import (
    STATS,
    child_targets,
    flat,
    grid_of,
    voxel_of,
    voxel_stats,
)


@dataclasses.dataclass(frozen=True)
class ParentScene:
    """One scene's voxel inputs (Deja View's voxels only) and occupied voxels."""

    lo: Tensor  # (3,) float64 grid corner, Deja View's frame
    cell: float  # voxel side
    dims: tuple[int, int, int]
    align: Tensor  # (4, 4) float64 Deja View -> GT frame, s R | t
    voxels: Tensor  # (N,) sorted flat index of every voxel holding a Deja View point
    stats: Tensor  # (N, 20) their statistics
    parents: Tensor  # (G,) sorted flat index of every voxel holding a GT point


def build_parents(  # noqa: PLR0913, PLR0917 - the arrays of one scene, named
    points: np.ndarray, view: np.ndarray, color: np.ndarray, log_conf: np.ndarray,
    rays: np.ndarray, gt: np.ndarray, align: np.ndarray, *, resolution: int,
) -> ParentScene:  # fmt: skip
    """Grid, inputs and target of one scene; points and gt in Deja View's frame."""
    assert points.shape == color.shape == rays.shape and gt.shape[1] == 3  # noqa: PLR2004
    lo, cell, dims = grid_of(points, resolution)
    g = (points - lo) / cell
    conf = (log_conf - log_conf.mean()) / log_conf.std()
    voxels = np.unique(flat(voxel_of(g, dims), dims))
    stats = voxel_stats(g, view, color, conf, rays, voxels, dims, int(view.max()) + 1)
    parents = child_targets((gt - lo) / cell, dims)[0]
    assert not stats[:, 1].any()
    return ParentScene(
        torch.from_numpy(lo),
        cell,
        dims,
        torch.from_numpy(align),
        torch.from_numpy(voxels),
        torch.from_numpy(stats),
        torch.from_numpy(parents),
    )


def save_parents(scene: ParentScene, path: Path) -> None:
    """Write a scene as one npz."""
    np.savez(
        path,
        **{
            f.name: np.asarray(getattr(scene, f.name))
            for f in dataclasses.fields(ParentScene)
        },
    )


def load_parents(path: Path) -> ParentScene:
    """Read a scene written by `save_parents`."""
    with np.load(path) as z:
        return ParentScene(
            **{
                f.name: torch.from_numpy(z[f.name])
                for f in dataclasses.fields(ParentScene)
                if f.name not in {"cell", "dims"}
            },
            cell=float(z["cell"]),
            dims=tuple(int(d) for d in z["dims"]),
        )


def dense_inputs(scene: ParentScene, device: torch.device) -> Tensor:
    """Statistics of every voxel (1, 20, X, Y, Z); empty voxels flag 1, rest 0."""
    x = torch.zeros(STATS, int(np.prod(scene.dims)), device=device)
    x[1] = 1
    x[:, scene.voxels.to(device)] = scene.stats.to(device).T
    return x.view(1, STATS, *scene.dims)


def dense_target(scene: ParentScene, device: torch.device) -> Tensor:
    """Occupancy of every voxel (1, 1, X, Y, Z) as 0. / 1."""
    y = torch.zeros(int(np.prod(scene.dims)), device=device)
    y[scene.parents.to(device)] = 1
    return y.view(1, 1, *scene.dims)


def project_features(  # noqa: PLR0913, PLR0917 - one scene's grid, features, cameras
    lo: Tensor, cell: float, dims: tuple[int, int, int], patches: Tensor,
    intrinsics: Tensor, cam_to_world: Tensor, size: tuple[int, int],
    *, spread: bool = False,
) -> Tensor:  # fmt: skip
    """Mean (and std) feature over the views seeing each voxel centre; their fraction.

    patches (V, C, h, w) float, one per patch of each H x W view, size = (H, W);
    intrinsics (V, 3, 3) and cam_to_world (V, 4, 4) in the grid's frame (OpenCV axes,
    pixel corners at integers). Returns (1, C (+ C) + 1, X, Y, Z) float32 on patches'
    device: mean, the std over the same views if `spread` (0 where under two), fraction.
    """
    views, channels = patches.shape[:2]
    assert intrinsics.shape == (views, 3, 3) and cam_to_world.shape == (views, 4, 4)
    dev = patches.device
    axes = [torch.arange(d, device=dev, dtype=torch.float32) + 0.5 for d in dims]
    centres = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    centres = lo.to(dev, torch.float32) + cell * centres
    height, width = size
    total = torch.zeros(channels, len(centres), device=dev)
    squares = torch.zeros_like(total) if spread else None
    seen = torch.zeros(len(centres), device=dev)
    w2c = torch.linalg.inv(cam_to_world.to(dev, torch.float64)).float()
    k = intrinsics.to(dev, torch.float32)
    for v in range(views):
        p = centres @ w2c[v, :3, :3].T + w2c[v, :3, 3]
        uvw = p @ k[v].T
        z = uvw[:, 2]
        u, w = uvw[:, 0] / z, uvw[:, 1] / z
        mask = (z > 0) & (u >= 0) & (u <= width) & (w >= 0) & (w <= height)
        grid = torch.stack([2 * u / width - 1, 2 * w / height - 1], -1)
        grid = torch.where(mask[:, None], grid, 0.0)
        sampled = F.grid_sample(
            patches[v : v + 1].float(),
            grid.view(1, 1, -1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).view(channels, -1)
        total += sampled * mask
        if squares is not None:
            squares += sampled.square() * mask
        seen += mask
    mean = total / seen.clamp(min=1)
    parts = [mean]
    if squares is not None:
        parts.append((squares / seen.clamp(min=1) - mean.square()).clamp(min=0).sqrt())
    out = torch.cat([*parts, (seen / views)[None]])
    assert out.isfinite().all()
    return out.view(1, len(out), *dims)


def block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3x3 convolutions, each followed by a ReLU."""
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, padding=1),
        nn.ReLU(),
        nn.Conv3d(c_out, c_out, 3, padding=1),
        nn.ReLU(),
    )


class UNet3d(nn.Module):
    """3D U-Net: `levels` downsamplings, widths `width` * 2^level, a logit per voxel."""

    def __init__(
        self, width: int, levels: int, *, recompute: bool = False, inputs: int = STATS
    ) -> None:
        """Width of the first level, downsamplings, checkpointing, input channels."""
        super().__init__()
        w = [width * 2**i for i in range(levels + 1)]
        self.enc = nn.ModuleList(
            [block(inputs, w[0])] + [block(w[i], w[i + 1]) for i in range(levels)]
        )
        self.down = nn.ModuleList(
            [nn.Conv3d(w[i], w[i], 3, stride=2, padding=1) for i in range(levels)]
        )
        self.up = nn.ModuleList(
            [nn.ConvTranspose3d(w[i + 1], w[i], 2, stride=2) for i in range(levels)]
        )
        self.dec = nn.ModuleList([block(2 * w[i], w[i]) for i in range(levels)])
        self.head = nn.Conv3d(w[0], 1, 1)
        self.levels, self.recompute, self.inputs = levels, recompute, inputs

    def run(self, layer: nn.Module, x: Tensor) -> Tensor:
        """Apply a layer, recomputing its activations in the backward pass if asked."""
        if self.recompute and self.training:
            return checkpoint(layer, x, use_reentrant=False)
        return layer(x)

    def forward(self, x: Tensor) -> Tensor:
        """Logits (1, 1, X, Y, Z) of inputs (1, C, X, Y, Z), each side k 2^levels."""
        assert x.ndim == 5 and x.shape[1] == self.inputs  # noqa: PLR2004
        assert all(d % 2**self.levels == 0 for d in x.shape[2:]), x.shape
        skips = []
        for i in range(self.levels):
            x = self.run(self.enc[i], x)
            skips.append(x)
            x = F.relu(self.down[i](x))
        x = self.run(self.enc[self.levels], x)
        for i in reversed(range(self.levels)):
            x = self.run(self.dec[i], torch.cat([F.relu(self.up[i](x)), skips[i]], 1))
        return self.head(x).float()


def init_bias(model: UNet3d, rate: float) -> None:
    """Start the logit at the occupancy rate: the first loss is the target's entropy."""
    assert 0 < rate < 1
    nn.init.constant_(model.head.bias, float(np.log(rate / (1 - rate))))


def scores(logit: Tensor, target: Tensor, threshold: float = 0.0) -> dict[str, float]:
    """BCE (nats) and precision, recall, F1 of the voxels with logit > threshold."""
    assert logit.shape == target.shape
    pred, true = logit > threshold, target > 0.5  # noqa: PLR2004
    tp = float((pred & true).sum())
    n_pred, n_true = float(pred.sum()), float(true.sum())
    return {
        "bce": float(F.binary_cross_entropy_with_logits(logit, target)),
        "precision": tp / max(n_pred, 1),
        "recall": tp / max(n_true, 1),
        "f1": 2 * tp / max(n_pred + n_true, 1),
    }


VECTORS = (
    (2, 3, 4),
    (16, 17, 18),
)  # stat channels that are 3-vectors: mean offset, ray
COVARIANCE = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))  # channels 5-10


def octahedral(
    x: Tensor, y: Tensor, perm: tuple[int, int, int], sign: tuple[int, int, int]
) -> tuple[Tensor, Tensor]:
    """Apply the cube symmetry p'_j = sign_j p_perm[j] to inputs (1, C, ...), target.

    The grid's axes are permuted and flipped; the statistics that are vectors (mean
    offset - 0.5, mean ray) and the covariance transform with them; channels past the
    20 statistics (image features) are scalars and only move. Exact when every
    side of the box is a whole number of voxels; otherwise the rounding to 4 puts the
    padding on the flipped side.
    """
    assert sorted(perm) == [0, 1, 2] and all(s in {-1, 1} for s in sign)
    axes = [2 + p for p in perm]
    flips = [2 + j for j in range(3) if sign[j] < 0]

    def move(t: Tensor) -> Tensor:
        """Permute and flip the grid axes of t (1, C, X, Y, Z)."""
        t = t.permute(0, 1, *axes)
        return t.flip(flips) if flips else t

    x = move(x)
    channels = list(range(x.shape[1]))
    scale = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
    for base in VECTORS:
        for j in range(3):
            channels[base[j]], scale[base[j]] = base[perm[j]], sign[j]
    for i, (a, b) in enumerate(COVARIANCE):
        pa, pb = sorted((perm[a], perm[b]))
        channels[5 + i] = 5 + COVARIANCE.index((pa, pb))
        scale[5 + i] = sign[a] * sign[b]
    return x[:, channels] * scale[None, :, None, None, None], move(y)
