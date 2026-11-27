"""Coarse-to-fine voxel generator (issue #69, E69d): occupancy, then 64 children.

The simplest generator of the issue, one design and nothing else. Every input pixel of
the 20 views is lifted along Deja View's pinhole rays and mapped into the world by the
evaluation's alignment, the Umeyama similarity of Deja View's pixels onto the GT pixels
(`labeled.align_output`), so the model works in metres and is scored in the frame it
was trained in. The grid is 192 cells along the longest side of the box of those
points' 1-99 % percentiles, padded by 5 % per side (`volume.grid_box`, E69a's grid; the
percentiles keep a single floater from setting the cell size).

Features per voxel: the points of a voxel form one sequence of variable length (1 to a
few thousand), each point embedded from its offset in the voxel, colour, standardised
log confidence and ray direction. One self-attention layer runs inside every voxel at
once on the packed sequences (`torch.nn.attention.varlen.varlen_attn`, FlashAttention's
varlen kernel: no padding, no mask, cost sum_v n_v^2), so a voxel's points can compare
their depths across views before they are averaged into its feature (a PointNet with
attention per voxel, as VoxelNet, Zhou and Tuzel 2018, pools points per voxel). With the
log point count this is the grid a small 3D U-Net (Cicek et al. 2016) reads.

Two levels of output, as in SG-NN's coarse-to-fine occupancy (Dai et al. 2020) and
O-CNN's octree split (Wang et al. 2017):
- coarse: one occupancy logit per voxel, binary cross-entropy against "the voxel holds a
  ground-truth point", over every voxel of the grid;
- fine: every parent voxel has 4^3 = 64 children, each with a logit (cross-entropy
  against "the child holds a ground-truth point") and a point x = child_min +
  child_size * sigmoid(o), so a point never leaves its child. The point's target is the
  per-axis median of the child's ground-truth points, which minimises the L1 loss
  sum |x - g| over the child's points exactly; the L1 (in child units) is taken over
  occupied children only. Parents during training: the GT-occupied voxels and the
  voxels the model keeps (logit > 0), so a false voxel's children learn to be empty.

Loss = BCE_coarse + BCE_child + L1, each a mean, weight 1. It is zero exactly at the
oracle (`oracle_points`): GT voxels, GT children, median points. The output is one point
per child with logit > 0 in a voxel with logit > 0.

Ground truth (`full_res_gt`): the 20 input views (E69d's choice after rung 3; first all
public frames of the trajectory, about 100), lifted at Hypersim's full 1024 x 768 and
reduced to the mean point of every occupied 1 cm cube. Full size, not the 504 px the
views are resampled to: at 504 px the pixel spacing on far surfaces nears 1 cm, and 22 %
of the bedroom's surface children are then sampling holes no model can infer.
"""

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812 - PyTorch's convention
from torch.nn.attention.varlen import varlen_attn

from src.evaluation.labeled import lift
from src.loaders.hypersim.prepare import frame_ground_truth
from src.loaders.hypersim.scene import HypersimScene
from src.refinement.volume import grid_box

POINT_FEATURES = 10  # offset in the voxel (3), colour (3), log confidence (1), ray (3)
CHILDREN = 64  # 4^3
MAX_SEQUENCES = (
    65535  # varlen_attn puts sequences on CUDA's grid y axis, 2^16 - 1 at most
)


def voxel_mean(points: np.ndarray, cell: float) -> np.ndarray:
    """Mean point (M, 3) of every occupied cell of side `cell` of points (N, 3)."""
    assert points.ndim == 2 and points.shape[1] == 3 and cell > 0  # noqa: PLR2004
    keys = np.floor(points / cell).astype(np.int64)
    _, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((len(count), 3))
    np.add.at(out, inverse.reshape(-1), points)
    out /= count[:, None]
    assert np.isfinite(out).all()
    return out


def full_res_gt(
    scene: HypersimScene, cell: float | None, names: list[str] | None = None
) -> np.ndarray:
    """World points (M, 3) of the named frames (None: all), full size, 1 per cube."""
    if cell is None:  # every pixel, no reduction
        return np.concatenate(list(frame_points(scene, names)))
    return voxel_mean(
        np.concatenate([voxel_mean(p, cell) for p in frame_points(scene, names)]), cell
    )


def frame_points(scene: HypersimScene, names: list[str] | None) -> Iterator[np.ndarray]:
    """World points of each named frame's GT pixels at full size."""
    k, _ = scene.intrinsics()
    for frame in scene.frames():
        if names is not None and frame.name not in names:
            continue
        _, depth, _ = frame_ground_truth(scene.load_labels(frame.frame_id), k)
        yield lift(depth.astype(np.float64), k, frame.cam_to_world)[depth > 0]


@dataclasses.dataclass(frozen=True)
class GridScene:
    """One scene on its grid, in metres; voxels are flat indices (x ny + y) nz + z."""

    lo: Tensor  # (3,) grid corner
    cell: float  # voxel side
    dims: tuple[int, int, int]  # voxels along x, y, z
    feats: Tensor  # (P, POINT_FEATURES) input points, sorted by voxel
    cu: Tensor  # (K + 1,) int32 boundaries of each occupied voxel's points
    voxels: Tensor  # (K,) flat index of each occupied input voxel
    gt_voxels: Tensor  # (G,) sorted flat index of every GT-occupied voxel
    gt_children: Tensor  # (C,) sorted voxel * 64 + child of every GT-occupied child
    gt_offsets: Tensor  # (C, 3) median GT point in each, child units in [0, 1]
    gt: Tensor  # (M, 3) all-view GT points inside the grid


def flat_index(ijk: Tensor, dims: tuple[int, int, int]) -> Tensor:
    """Flat index (N,) of integer voxel coordinates (N, 3)."""
    return (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]


def unflat(index: Tensor, dims: tuple[int, int, int]) -> Tensor:
    """Integer voxel coordinates (N, 3) of flat indices (N,)."""
    return torch.stack(
        [index // (dims[1] * dims[2]), index // dims[2] % dims[1], index % dims[2]], 1
    )


def child_index(sub: Tensor) -> Tensor:
    """Child number (N,) in 0..63 of child coordinates (N, 3) in 0..3."""
    return (sub[:, 0] * 4 + sub[:, 1]) * 4 + sub[:, 2]


def child_coords(child: Tensor) -> Tensor:
    """Child coordinates (N, 3) in 0..3 of child numbers (N,)."""
    return torch.stack([child // 16, child // 4 % 4, child % 4], 1)


def group_median(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique keys (U,) and the per-axis median (U, 3) of their values (N, 3).

    The median minimises the sum of absolute deviations; for an even count it is the
    mean of the two middle values, the centre of the interval of minimisers.
    """
    assert keys.shape == (len(values),) and values.shape[1] == 3  # noqa: PLR2004
    uniq, start, count = np.unique(np.sort(keys), return_index=True, return_counts=True)
    out = np.empty((len(uniq), 3))
    for axis in range(3):
        v = values[np.lexsort((values[:, axis], keys)), axis]
        out[:, axis] = 0.5 * (v[start + (count - 1) // 2] + v[start + count // 2])
    return uniq, out


def gt_targets(
    gt: np.ndarray, lo: np.ndarray, cell: float, dims: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GT inside the grid (M, 3), its sorted voxels and children, median offsets."""
    g = (gt - lo) / cell
    inside = ((g >= 0) & (g < np.array(dims))).all(1)
    g = g[inside]
    ijk = np.floor(g).astype(np.int64)
    sub = np.minimum(np.floor((g - ijk) * 4).astype(np.int64), 3)
    voxel = flat_index(torch.from_numpy(ijk), dims).numpy()
    child = voxel * CHILDREN + child_index(torch.from_numpy(sub)).numpy()
    within = (g - ijk) * 4 - sub  # position in the child, [0, 1)
    children, offsets = group_median(child, within)
    return gt[inside], np.unique(voxel), children, offsets


def point_features(  # noqa: PLR0913 - the arrays of one scene and its grid, named
    points: np.ndarray, color: np.ndarray, log_conf: np.ndarray, rays: np.ndarray, *,
    lo: np.ndarray, cell: float, dims: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Features (P, 10) of the points inside the grid and their flat voxel (P,)."""
    g = (points - lo) / cell
    inside = ((g >= 0) & (g < np.array(dims))).all(1)
    g = g[inside]
    ijk = np.floor(g).astype(np.int64)
    conf = log_conf[inside]
    feats = np.concatenate(
        [
            g - ijk - 0.5,
            color[inside] - 0.5,
            ((conf - conf.mean()) / conf.std())[:, None],
            rays[inside],
        ],
        1,
    ).astype(np.float32)
    assert feats.shape[1] == POINT_FEATURES and np.isfinite(feats).all()
    return feats, flat_index(torch.from_numpy(ijk), dims).numpy()


def build_scene(  # noqa: PLR0913 - the arrays of one scene, named
    points: np.ndarray, color: np.ndarray, log_conf: np.ndarray, rays: np.ndarray,
    gt: np.ndarray, *, resolution: int, fine: np.ndarray | None = None,
) -> GridScene:  # fmt: skip
    """Return one scene's grid, point features and targets, in world metres.

    The targets come from `fine` if given (e.g. every GT pixel), else from gt.
    """
    assert points.shape == rays.shape == color.shape and points.shape[1] == 3  # noqa: PLR2004
    lo, cell, dims = grid_box(points, resolution)
    feats, voxel = point_features(
        points, color, log_conf, rays, lo=lo, cell=cell, dims=dims
    )
    order = np.argsort(voxel, kind="stable")
    voxels, count = np.unique(voxel[order], return_counts=True)
    cu = np.concatenate([[0], np.cumsum(count)]).astype(np.int32)
    gt_in = gt_targets(gt, lo, cell, dims)[0]
    _, gt_voxels, children, offsets = gt_targets(
        gt if fine is None else fine, lo, cell, dims
    )
    return GridScene(
        torch.from_numpy(lo).float(),
        cell,
        dims,
        torch.from_numpy(feats[order]),
        torch.from_numpy(cu),
        torch.from_numpy(voxels),
        torch.from_numpy(gt_voxels),
        torch.from_numpy(children),
        torch.from_numpy(offsets).float(),
        torch.from_numpy(gt_in).float(),
    )


def save_scene(scene: GridScene, path: Path) -> None:
    """Write a scene as one npz."""
    arrays = {f.name: getattr(scene, f.name) for f in dataclasses.fields(GridScene)}
    np.savez(
        path,
        **{
            k: (v.numpy() if isinstance(v, Tensor) else np.asarray(v))
            for k, v in arrays.items()
        },
    )


def load_scene(path: Path) -> GridScene:
    """Read a scene written by `save_scene`."""
    with np.load(path) as z:
        return GridScene(
            torch.from_numpy(z["lo"]),
            float(z["cell"]),
            tuple(int(d) for d in z["dims"]),
            torch.from_numpy(z["feats"]),
            torch.from_numpy(z["cu"]),
            torch.from_numpy(z["voxels"]),
            torch.from_numpy(z["gt_voxels"]),
            torch.from_numpy(z["gt_children"]),
            torch.from_numpy(z["gt_offsets"]),
            torch.from_numpy(z["gt"]),
        )


def to_device(scene: GridScene, device: torch.device) -> GridScene:
    """Return the scene with its tensors on a device."""
    return dataclasses.replace(
        scene,
        **{
            f.name: getattr(scene, f.name).to(device)
            for f in dataclasses.fields(GridScene)
            if isinstance(getattr(scene, f.name), Tensor)
        },
    )


def segment_mean(x: Tensor, cu: Tensor) -> Tensor:
    """Mean (K, C) of each packed segment of x (P, C), boundaries cu (K + 1,)."""
    count = (cu[1:] - cu[:-1]).long()
    seg = torch.repeat_interleave(torch.arange(len(count), device=x.device), count)
    out = torch.zeros(len(count), x.shape[1], device=x.device, dtype=x.dtype)
    return out.index_add_(0, seg, x) / count[:, None].to(x.dtype)


def packed_attention(q: Tensor, k: Tensor, v: Tensor, cu: Tensor) -> Tensor:
    """Self-attention inside each sequence cu[i]:cu[i + 1] of packed (P, H, D) rows."""
    a, b = int(cu[0]), int(cu[-1])
    local = cu - cu[0]
    longest = int((cu[1:] - cu[:-1]).max())
    return varlen_attn(q[a:b], k[a:b], v[a:b], local, local, longest, longest)


class VoxelEncoder(nn.Module):
    """Embed each point, one self-attention layer inside each voxel, mean per voxel."""

    def __init__(self, width: int, heads: int) -> None:
        """Voxel feature width; attention heads (head dim width / heads)."""
        super().__init__()
        self.heads = heads
        self.embed = nn.Linear(POINT_FEATURES, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, feats: Tensor, cu: Tensor) -> Tensor:
        """Voxel features (K, width) of packed points (P, 10), boundaries (K + 1,)."""
        h = self.embed(feats)
        q, k, v = (
            t.bfloat16().contiguous()
            for t in self.qkv(h).view(len(h), 3, self.heads, -1).unbind(1)
        )
        a = torch.cat(
            [
                packed_attention(q, k, v, cu[s : s + MAX_SEQUENCES + 1])
                for s in range(0, len(cu) - 1, MAX_SEQUENCES)
            ]
        )
        h = h + self.out(a.reshape(len(h), -1).to(h.dtype))
        return segment_mean(F.relu(h), cu)


def conv(c_in: int, c_out: int, stride: int = 1, depth: int = 1) -> nn.Sequential:
    """`depth` 3x3x3 convolutions, each with a ReLU; the first has the stride."""
    layers = []
    for i in range(depth):
        layers += [
            nn.Conv3d(c_in if i == 0 else c_out, c_out, 3, stride if i == 0 else 1, 1),
            nn.ReLU(),
        ]
    return nn.Sequential(*layers)


class CoarseFine(nn.Module):
    """Voxel encoder, 3-level 3D U-Net, coarse logit per voxel, fine head per parent."""

    def __init__(
        self, width: int, widths: tuple[int, int, int], heads: int, depth: int = 1
    ) -> None:
        """Voxel feature width, U-Net widths per level, heads, convs per block."""
        super().__init__()
        w0, w1, w2 = widths
        self.encoder = VoxelEncoder(width, heads)
        self.enc0 = conv(width + 1, w0, 1, depth)
        self.down1, self.down2 = conv(w0, w1, 2, depth), conv(w1, w2, 2, depth)
        self.mid = conv(w2, w2, 1, depth)
        self.up2, self.up1 = (
            nn.ConvTranspose3d(w2, w1, 2, 2),
            nn.ConvTranspose3d(w1, w0, 2, 2),
        )
        self.dec1, self.dec0 = conv(2 * w1, w1, 1, depth), conv(2 * w0, w0, 1, depth)
        self.coarse = nn.Conv3d(w0, 1, 1)
        self.fine = nn.Sequential(
            nn.Linear(w0, 4 * w0), nn.ReLU(), nn.Linear(4 * w0, CHILDREN * 4)
        )

    def grid(self, scene: GridScene) -> Tensor:
        """Input grid (1, width + 1, X, Y, Z): voxel features and log point count."""
        feat = self.encoder(scene.feats, scene.cu)
        count = (scene.cu[1:] - scene.cu[:-1]).float().log1p()[:, None]
        rows = torch.cat([feat, count], 1)
        n = math.prod(scene.dims)
        dense = torch.zeros(n, rows.shape[1], device=rows.device, dtype=rows.dtype)
        dense = dense.index_copy(0, scene.voxels, rows)
        return dense.T.reshape(1, -1, *scene.dims)

    def forward(self, scene: GridScene) -> tuple[Tensor, Tensor]:
        """Coarse logits (V,) over every flat voxel and decoder features (V, w0)."""
        with torch.autocast(scene.feats.device.type, dtype=torch.bfloat16):
            x0 = self.enc0(self.grid(scene))
            x1 = self.down1(x0)
            x2 = self.mid(self.down2(x1))
            y1 = self.dec1(torch.cat([self.up2(x2), x1], 1))
            y0 = self.dec0(torch.cat([self.up1(y1), x0], 1))
            logit = self.coarse(y0)
        feats = y0[0].flatten(1).T
        return logit.float().reshape(-1), feats

    def subdivide(self, feats: Tensor, parents: Tensor) -> tuple[Tensor, Tensor]:
        """Child logits (N, 64) and positions in them (N, 64, 3) of parents (N,)."""
        with torch.autocast(feats.device.type, dtype=torch.bfloat16):
            out = self.fine(feats[parents]).float().view(len(parents), CHILDREN, 4)
        return out[..., 0], torch.sigmoid(out[..., 1:])


def init_bias(model: CoarseFine, coarse_rate: float, child_rate: float) -> None:
    """Start both logits at their base rate (RetinaNet's prior, Lin et al. 2017)."""
    assert 0 < coarse_rate < 1 and 0 < child_rate < 1
    nn.init.constant_(model.coarse.bias, math.log(coarse_rate / (1 - coarse_rate)))
    last = model.fine[-1]
    with torch.no_grad():
        last.bias.view(CHILDREN, 4)[:, 0] = math.log(child_rate / (1 - child_rate))
        last.bias.view(CHILDREN, 4)[:, 1:] = 0


def member(keys: Tensor, sorted_set: Tensor) -> tuple[Tensor, Tensor]:
    """Whether each key (N,) is in a sorted set (M,), and its (clamped) position."""
    pos = torch.searchsorted(sorted_set, keys).clamp(max=len(sorted_set) - 1)
    return sorted_set[pos] == keys, pos


def losses(model: CoarseFine, scene: GridScene) -> dict[str, Tensor]:
    """Return the three loss terms of one scene and their sum."""
    logit, feats = model(scene)
    target = torch.zeros_like(logit)
    target[scene.gt_voxels] = 1
    coarse = F.binary_cross_entropy_with_logits(logit, target)
    kept = torch.nonzero(logit.detach() > 0).squeeze(1)
    parents = torch.unique(torch.cat([scene.gt_voxels, kept]))
    child_logit, pos = model.subdivide(feats, parents)
    keys = parents[:, None] * CHILDREN + torch.arange(CHILDREN, device=logit.device)
    occupied, where = member(keys.reshape(-1), scene.gt_children)
    child = F.binary_cross_entropy_with_logits(
        child_logit.reshape(-1), occupied.float()
    )
    l1 = (pos.reshape(-1, 3)[occupied] - scene.gt_offsets[where[occupied]]).abs().mean()
    return {"coarse": coarse, "child": child, "l1": l1, "total": coarse + child + l1}


def cloud(
    scene: GridScene, parents: Tensor, child_logit: Tensor, pos: Tensor
) -> Tensor:
    """World points (N, 3) of the children with logit > 0 of the given parents."""
    p, c = torch.nonzero(child_logit > 0, as_tuple=True)
    ijk = unflat(parents[p], scene.dims).float()
    sub = child_coords(c).float()
    return scene.lo + scene.cell * (ijk + (sub + pos[p, c]) / 4)


@torch.no_grad()
def generate(model: CoarseFine, scene: GridScene) -> Tensor:
    """Return the model's cloud (N, 3) in world metres."""
    logit, feats = model(scene)
    parents = torch.nonzero(logit > 0).squeeze(1)
    if len(parents) == 0:
        return torch.zeros(0, 3, device=logit.device)
    child_logit, pos = model.subdivide(feats, parents)
    return cloud(scene, parents, child_logit, pos)


def oracle_points(scene: GridScene) -> Tensor:
    """Return the zero-loss cloud: the median GT point of each GT child (C, 3)."""
    voxel, child = scene.gt_children // CHILDREN, scene.gt_children % CHILDREN
    ijk = unflat(voxel, scene.dims).float()
    sub = child_coords(child).float()
    return scene.lo + scene.cell * (ijk + (sub + scene.gt_offsets) / 4)


def chamfer_cm(points: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Accuracy, completeness and their mean, Chamfer, in cm, of a cloud against GT."""
    assert points.ndim == gt.ndim == 2  # noqa: PLR2004
    if len(points) == 0:
        return {"acc_cm": math.inf, "comp_cm": math.inf, "chamfer_cm": math.inf}
    acc = cKDTree(gt).query(points, workers=-1)[0].mean() * 100
    comp = cKDTree(points).query(gt, workers=-1)[0].mean() * 100
    return {"acc_cm": acc, "comp_cm": comp, "chamfer_cm": 0.5 * (acc + comp)}
