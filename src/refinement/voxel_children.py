"""Points in the children of oracle voxels, from Deja View's points (issue #69, E69e).

The fine stage of issue #69's generator, trained apart from the occupancy model so the
two stages' errors stay separate: the parents are the voxels that hold a ground-truth
point (the oracle), and the stage only places points inside them.

Frame and grid: Deja View's 20 views lifted by its raw ray map, x = o + d r, in its own
frame. The grid is the min-max box of those points, no padding (a stray point costs
resolution, a percentile box drops real surface), with `resolution` cubic voxels along
its longest side and every side rounded up to a multiple of 4, so windows of 4^3 voxels
tile it. The ground truth enters by the inverse of the evaluation's Umeyama Sim(3).

Targets: every voxel has 4^3 = 64 children. A child is occupied if it holds a GT point
(every pixel of the 20 views at full size, no reduction); its target is the GT point
g* nearest the child's centre c. For lambda in (0, 1), min_g |p - g| + lambda |p - c|
>= lambda |g* - c| with equality at p = g* (triangle inequality), so g* is the exact
optimum of "the nearest GT point with a pull to the centre", fixed and zero-loss.

Tokens: one sequence per window of 4^3 voxels, holding a token per child of its parents
(the parent's 20 statistics, `voxel_stats`, and the child centre's position) and a token
per Deja View point in the window (position, colour, standardised log confidence, ray
direction). Pre-norm transformer layers (Vaswani et al. 2017) attend inside each window
with `torch.nn.attention.varlen.varlen_attn` on the packed windows, whose lengths vary
with their parents and points (windowed attention as in Swin, Liu et al. 2021). Queries
and keys are rotated by their position (3D RoPE, Su et al. 2021), so scores depend on
relative position only; positions are inputs too, as RoPE leaves the values unrotated
and a child must know where a point lies relative to itself to place its own.

Output per child: a logit and a point p = child_min + child_size sigmoid(o), which never
leaves its child. Loss = BCE over every child of the batch's parents + |p - g*|_2 in
child units over the occupied ones, each a mean, weight 1. The distance is unsquared
because the evaluation's Chamfer is: its minimiser under uncertainty is the geometric
median, robust to a child that spans two surfaces, and its gradient keeps unit length
up to the target.
"""

import dataclasses
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812 - PyTorch's convention
from torch.nn.attention.varlen import varlen_attn
from torch.utils.checkpoint import checkpoint

SIDE = 4  # children per voxel side and voxels per window side
CHILDREN = SIDE**3
STATS = 20  # statistics per voxel, `voxel_stats`
CHILD_STATS = 8  # local per-child statistics of Deja View points
POINT_FEATURES = 10  # position in the window (3), colour (3), log confidence, ray (3)
WINDOW = SIDE * SIDE  # window side in child units
MAX_SEQUENCES = 65535  # varlen_attn puts sequences on CUDA's grid y axis, 2^16 - 1


def grid_of(points: np.ndarray, resolution: int) -> tuple[np.ndarray, float, tuple]:
    """Corner, voxel side and voxel counts of the min-max box of points (N, 3)."""
    assert points.ndim == 2 and points.shape[1] == 3 and resolution % SIDE == 0  # noqa: PLR2004
    lo = points.min(0)
    extent = points.max(0) - lo
    cell = float(extent.max()) / resolution
    n = np.maximum(np.ceil(extent / cell - 1e-6), 1)
    dims = tuple(int(SIDE * math.ceil(k / SIDE)) for k in n)
    assert max(dims) == resolution, dims
    return lo, cell, dims


def voxel_of(g: np.ndarray, dims: tuple) -> np.ndarray:
    """Integer voxel (N, 3) of grid coordinates (N, 3); the far faces join the last."""
    return np.clip(np.floor(g), 0, np.array(dims) - 1).astype(np.int64)


def flat(ijk: np.ndarray, dims: tuple) -> np.ndarray:
    """Flat index (N,) of integer coordinates (N, 3), (i ny + j) nz + k."""
    return (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]


def unflat(index: np.ndarray, dims: tuple) -> np.ndarray:
    """Integer coordinates (N, 3) of flat indices (N,)."""
    return np.stack(
        [index // (dims[1] * dims[2]), index // dims[2] % dims[1], index % dims[2]], 1
    )


def voxel_stats(  # noqa: PLR0913, PLR0917 - the per-point arrays of one scene, named
    g: np.ndarray, view: np.ndarray, color: np.ndarray, conf: np.ndarray,
    rays: np.ndarray, parents: np.ndarray, dims: tuple, views: int,
) -> np.ndarray:  # fmt: skip
    """Return the 20 statistics (G, 20) of the points in each parent voxel (G,).

    log(1 + n); empty flag; mean offset in the voxel - 0.5 (3); covariance of the
    offsets / (1/12), a uniform voxel's variance (xx, yy, zz, xy, xz, yz); mean colour
    - 0.5 (3); mean and std of the standardised log confidence; mean ray direction (3,
    unnormalised: its length is how much the rays agree); distinct views / views.
    """
    assert g.shape == color.shape == rays.shape
    assert conf.shape == view.shape == (len(g),)
    ijk = voxel_of(g, dims)
    pos = np.searchsorted(parents, flat(ijk, dims)).clip(max=len(parents) - 1)
    keep = parents[pos] == flat(ijk, dims)
    pos, off = pos[keep], (g - ijk)[keep]
    n = np.bincount(pos, minlength=len(parents)).astype(np.float64)

    def mean(x: np.ndarray) -> np.ndarray:
        """Mean (G, C) of rows x (N, C) per parent, 0 where a parent has none."""
        sums = [np.bincount(pos, x[:, i], len(parents)) for i in range(x.shape[1])]
        return np.stack(sums, 1) / np.maximum(n, 1)[:, None]

    mo = mean(off)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    cov = mean(np.stack([off[:, a] * off[:, b] for a, b in pairs], 1))
    cov -= np.stack([mo[:, a] * mo[:, b] for a, b in pairs], 1)
    c = conf[keep][:, None]
    mc = mean(c)
    sc = np.sqrt(np.maximum(mean(c**2) - mc**2, 0))
    distinct = np.unique(pos * views + view[keep]) // views
    occupied = n > 0
    out = np.concatenate(
        [
            np.log1p(n)[:, None],
            (~occupied)[:, None],
            np.where(occupied[:, None], mo - 0.5, 0),
            12 * cov,
            np.where(occupied[:, None], mean(color[keep]) - 0.5, 0),
            mc,
            sc,
            mean(rays[keep]),
            np.bincount(distinct, minlength=len(parents))[:, None] / views,
        ],
        1,
    ).astype(np.float32)
    assert out.shape == (len(parents), STATS) and np.isfinite(out).all()
    return out


def child_targets(g: np.ndarray, dims: tuple) -> tuple[np.ndarray, ...]:
    """Parents (G,), sorted child keys (C,) and targets (C, 3) of GT grid coordinates.

    A key is voxel * 64 + child; a target is the child's GT point nearest its centre, in
    child units [0, 1]^3. GT outside the box is dropped.
    """
    g = g[((g >= 0) & (g <= np.array(dims))).all(1)]
    ijk = voxel_of(g, dims)
    within = (g - ijk) * SIDE
    sub = np.clip(np.floor(within), 0, SIDE - 1).astype(np.int64)
    local = within - sub
    key = flat(ijk, dims) * CHILDREN + (sub[:, 0] * SIDE + sub[:, 1]) * SIDE + sub[:, 2]
    order = np.lexsort((np.linalg.norm(local - 0.5, axis=1), key))
    keys, first = np.unique(key[order], return_index=True)
    return np.unique(keys // CHILDREN), keys, local[order][first].astype(np.float32)


@dataclasses.dataclass(frozen=True)
class ChildScene:
    """One scene's tokens and targets, by window; windows hold at least one parent."""

    lo: Tensor  # (3,) float64 grid corner, Deja View's frame
    cell: float  # voxel side
    dims: tuple[int, int, int]
    align: Tensor  # (4, 4) float64 Deja View -> GT frame, s R | t
    windows: Tensor  # (W,) flat window index (window grid dims // 4), sorted
    par_cu: Tensor  # (W + 1,) parents of each window
    parents: Tensor  # (G,) flat voxel index, by window then voxel
    stats: Tensor  # (G, 20)
    pt_cu: Tensor  # (W + 1,) points of each window
    points: Tensor  # (P, 10) position in the window / 16 - 0.5, colour, conf, ray
    keys: Tensor  # (C,) sorted voxel * 64 + child of every occupied child
    targets: Tensor  # (C, 3) target point in its child, [0, 1]^3


def build_scene(  # noqa: PLR0913, PLR0917 - the arrays of one scene, named
    points: np.ndarray, view: np.ndarray, color: np.ndarray, log_conf: np.ndarray,
    rays: np.ndarray, gt: np.ndarray, align: np.ndarray, *, resolution: int,
    parents: np.ndarray | None = None,
) -> ChildScene:  # fmt: skip
    """Grid, tokens and targets of one scene; points and gt in Deja View's frame.

    `parents` (sorted flat voxels, e.g. the coarse stage's) replaces the oracle parents;
    the targets are then those of the GT children inside them.
    """
    assert points.shape == color.shape == rays.shape and gt.shape[1] == 3  # noqa: PLR2004
    lo, cell, dims = grid_of(points, resolution)
    g = (points - lo) / cell
    conf = (log_conf - log_conf.mean()) / log_conf.std()
    oracle, keys, targets = child_targets((gt - lo) / cell, dims)
    if parents is None:
        parents = oracle
    else:
        assert (np.diff(parents) > 0).all()
        inside = np.isin(keys // CHILDREN, parents)
        keys, targets = keys[inside], targets[inside]
    stats = voxel_stats(g, view, color, conf, rays, parents, dims, int(view.max()) + 1)
    wdims = tuple(d // SIDE for d in dims)
    p_win = flat(unflat(parents, dims) // SIDE, wdims)
    order = np.lexsort((parents, p_win))
    windows, p_count = np.unique(p_win[order], return_counts=True)
    ijk = voxel_of(g, dims)
    q_win = flat(ijk // SIDE, wdims)
    pos = np.searchsorted(windows, q_win).clip(max=len(windows) - 1)
    keep = windows[pos] == q_win
    q_order = np.argsort(pos[keep], kind="stable")
    q_count = np.bincount(pos[keep], minlength=len(windows))
    origin = ijk[keep] // SIDE * SIDE
    feats = np.concatenate(
        [
            (g[keep] - origin) / SIDE - 0.5,
            color[keep] - 0.5,
            conf[keep][:, None],
            rays[keep],
        ],
        1,
    )[q_order].astype(np.float32)
    cu = lambda c: torch.from_numpy(np.concatenate([[0], np.cumsum(c)]))  # noqa: E731
    return ChildScene(
        torch.from_numpy(lo),
        cell,
        dims,
        torch.from_numpy(align),
        torch.from_numpy(windows),
        cu(p_count),
        torch.from_numpy(parents[order]),
        torch.from_numpy(stats[order]),
        cu(q_count),
        torch.from_numpy(feats),
        torch.from_numpy(keys),
        torch.from_numpy(targets),
    )


def save_scene(scene: ChildScene, path: Path) -> None:
    """Write a scene as one npz."""
    np.savez(
        path,
        **{
            f.name: np.asarray(getattr(scene, f.name))
            for f in dataclasses.fields(ChildScene)
        },
    )


def load_scene(path: Path) -> ChildScene:
    """Read a scene written by `save_scene`."""
    with np.load(path) as z:
        return ChildScene(
            **{
                f.name: torch.from_numpy(z[f.name])
                for f in dataclasses.fields(ChildScene)
                if f.name not in {"cell", "dims"}
            },
            cell=float(z["cell"]),
            dims=tuple(int(d) for d in z["dims"]),
        )


def to_device(scene: ChildScene, device: torch.device) -> ChildScene:
    """Return the scene with its tensors on a device."""
    return dataclasses.replace(
        scene,
        **{
            f.name: getattr(scene, f.name).to(device)
            for f in dataclasses.fields(ChildScene)
            if isinstance(getattr(scene, f.name), Tensor)
        },
    )


def ranges(start: Tensor, count: Tensor) -> Tensor:
    """Concatenated aranges start[i] + [0, count[i]) as one index (sum count,)."""
    offset = torch.cumsum(count, 0) - count
    return torch.repeat_interleave(start - offset, count) + torch.arange(
        int(count.sum()), device=count.device
    )


@dataclasses.dataclass(frozen=True)
class Batch:
    """Packed windows: parents and points taken, where each token sits, positions."""

    parent: Tensor  # (B,) rows of scene.parents
    point: Tensor  # (Q,) rows of scene.points
    child_at: Tensor  # (B, 64) token of each child
    point_at: Tensor  # (Q,) token of each point
    pos: Tensor  # (T, 3) position in the window, child units
    cu: Tensor  # (S + 1,) int32 window boundaries


def tokens_per_window(scene: ChildScene) -> Tensor:
    """Sequence length (W,) of each window: 64 per parent plus its points."""
    return CHILDREN * scene.par_cu.diff() + scene.pt_cu.diff()


def batch_of(scene: ChildScene, sel: Tensor) -> Batch:
    """Pack the selected windows (S,) of a scene, children first in each window."""
    n_par = scene.par_cu[sel + 1] - scene.par_cu[sel]
    n_pt = scene.pt_cu[sel + 1] - scene.pt_cu[sel]
    lengths = CHILDREN * n_par + n_pt
    cu = torch.cat([lengths.new_zeros(1), torch.cumsum(lengths, 0)])
    dev = sel.device
    parent = ranges(scene.par_cu[sel], n_par)
    point = ranges(scene.pt_cu[sel], n_pt)
    w_par = torch.repeat_interleave(torch.arange(len(sel), device=dev), n_par)
    w_pt = torch.repeat_interleave(torch.arange(len(sel), device=dev), n_pt)
    rank_par = parent - scene.par_cu[sel][w_par]
    rank_pt = point - scene.pt_cu[sel][w_pt]
    child_at = (cu[w_par] + CHILDREN * rank_par)[:, None] + torch.arange(
        CHILDREN, device=dev
    )
    point_at = cu[w_pt] + CHILDREN * n_par[w_pt] + rank_pt
    pos = torch.empty(int(cu[-1]), 3, device=dev)
    pos[child_at] = child_centres(scene, parent)
    pos[point_at] = (scene.points[point, :3] + 0.5) * WINDOW
    return Batch(parent, point, child_at, point_at, pos, cu.int())


def child_centres(scene: ChildScene, parent: Tensor) -> Tensor:
    """Centre (B, 64, 3) of each child of parents (B,), child units in the window."""
    d1, d2 = scene.dims[1], scene.dims[2]
    v = scene.parents[parent]
    ijk = torch.stack([v // (d1 * d2), v // d2 % d1, v % d2], 1) % SIDE
    c = torch.arange(CHILDREN, device=v.device)
    sub = torch.stack([c // (SIDE * SIDE), c // SIDE % SIDE, c % SIDE], 1)
    return (SIDE * ijk[:, None] + sub[None] + 0.5).float()


def rope(x: Tensor, pos: Tensor, freqs: Tensor) -> Tensor:
    """Rotate x (T, H, D) by positions (T, 3): D = 3 axes x len(freqs) pairs."""
    t, h, d = x.shape
    assert d == 6 * len(freqs) and pos.shape == (t, 3), (x.shape, pos.shape)
    angle = pos[:, None, :, None] * freqs  # (T, 1, 3, F)
    cos, sin = angle.cos(), angle.sin()
    x1, x2 = x.float().reshape(t, h, 3, len(freqs), 2).unbind(-1)
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).view(t, h, d)


def packed_attention(q: Tensor, k: Tensor, v: Tensor, cu: Tensor) -> Tensor:
    """Self-attention inside each sequence of packed (T, H, D) rows, chunked."""
    out = []
    for s in range(0, len(cu) - 1, MAX_SEQUENCES):
        c = cu[s : s + MAX_SEQUENCES + 1]
        a, b = int(c[0]), int(c[-1])
        longest = int(c.diff().max())
        out.append(varlen_attn(q[a:b], k[a:b], v[a:b], c - a, c - a, longest, longest))
    return torch.cat(out)


class Block(nn.Module):
    """Pre-norm transformer layer: RoPE self-attention per window, then an MLP."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0) -> None:
        """Width and heads; the head dim must split into 3 axes of RoPE pairs."""
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: Tensor, pos: Tensor, freqs: Tensor, cu: Tensor) -> Tensor:
        """Return the updated tokens (T, width)."""
        q, k, v = self.qkv(self.norm1(x)).view(len(x), 3, self.heads, -1).unbind(1)
        q, k = rope(q, pos, freqs), rope(k, pos, freqs)
        a = packed_attention(*(t.bfloat16().contiguous() for t in (q, k, v)), cu)
        x = x + self.drop(self.out(a.reshape(len(x), -1).to(x.dtype)))
        return x + self.drop(self.mlp(self.norm2(x)))


class FineStage(nn.Module):
    """Child and point tokens, layers per window, a logit and a point per child."""

    def __init__(  # noqa: PLR0913 - model hyperparameters, named
        self, width: int, heads: int, layers: int, wavelengths: list, *,
        recompute: bool = False, dropout: float = 0.0, use_child_stats: bool = False,
    ) -> None:  # fmt: skip
        """Width, heads, layers; RoPE wavelengths in child units, one per pair.

        recompute: keep no activations inside a layer during training and recompute
        them in the backward pass (gradient checkpointing, Chen et al. 2016); the same
        gradients for a second forward pass, so deep models fit the GPU.
        """
        super().__init__()
        self.recompute = recompute
        self.use_child_stats = use_child_stats
        assert width % heads == 0 and width // heads == 6 * len(wavelengths)
        self.register_buffer(
            "freqs", 2 * math.pi / torch.tensor(wavelengths, dtype=torch.float32)
        )
        in_dim = STATS + 3 + (CHILD_STATS if use_child_stats else 0)
        self.child_in = nn.Linear(in_dim, width)
        self.point_in = nn.Linear(POINT_FEATURES, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4)

    def forward(
        self,
        scene: ChildScene,
        b: Batch,
        *,
        stats: Tensor | None = None,
        points: Tensor | None = None,
        pos: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Child logits (B, 64) and points in their children (B, 64, 3), [0, 1]."""
        width = self.head.in_features
        st = scene.stats[b.parent] if stats is None else stats
        pt = scene.points[b.point] if points is None else points
        ps = b.pos if pos is None else pos
        with torch.autocast(ps.device.type, dtype=torch.bfloat16):
            child_parts = [
                st[:, None].expand(-1, CHILDREN, -1),
                ps[b.child_at] / WINDOW - 0.5,
            ]
            if self.use_child_stats:
                child_parts.append(
                    child_local_stats(scene, b, points=pt, stats=st, pos=ps)
                )
            child = torch.cat(child_parts, -1)
            x = torch.empty(len(ps), width, device=ps.device)
            x[b.child_at] = self.child_in(child).float()
            x[b.point_at] = self.point_in(pt).float()
            for block in self.blocks:
                if self.recompute and self.training:
                    x = checkpoint(block, x, ps, self.freqs, b.cu, use_reentrant=False)
                else:
                    x = block(x, ps, self.freqs, b.cu)
        out = self.head(self.norm(x[b.child_at].float()))
        return out[..., 0], torch.sigmoid(out[..., 1:])


def init_bias(model: FineStage, rate: float) -> None:
    """Start the child logit at its base rate (Lin et al. 2017), points centred."""
    assert 0 < rate < 1
    with torch.no_grad():
        model.head.bias[0] = math.log(rate / (1 - rate))
        model.head.bias[1:] = 0


def child_keys(scene: ChildScene, parent: Tensor) -> Tensor:
    """Keys (B, 64) of the children of parents (B,)."""
    return scene.parents[parent][:, None] * CHILDREN + torch.arange(
        CHILDREN, device=parent.device
    )


def member(keys: Tensor, sorted_set: Tensor) -> tuple[Tensor, Tensor]:
    """Whether each key (N,) is in a sorted set (M,), and its (clamped) position."""
    pos = torch.searchsorted(sorted_set, keys).clamp(max=len(sorted_set) - 1)
    return sorted_set[pos] == keys, pos


def losses(
    logit: Tensor,
    point: Tensor,
    scene: ChildScene,
    b: Batch,
    *,
    targets: Tensor | None = None,
) -> dict[str, Tensor]:
    """BCE over the batch's children, Euclidean distance over its occupied ones."""
    occupied, where = member(child_keys(scene, b.parent).reshape(-1), scene.keys)
    bce = F.binary_cross_entropy_with_logits(logit.reshape(-1), occupied.float())
    tgt = scene.targets[where[occupied]] if targets is None else targets
    diff = point.reshape(-1, 3)[occupied] - tgt
    dist = torch.linalg.vector_norm(diff, dim=1).mean()
    return {"child": bce, "dist": dist, "total": bce + dist}


def points_of(scene: ChildScene, keys: Tensor, local: Tensor) -> Tensor:
    """Points (N, 3) in Deja View's frame of child keys (N,) and positions in them."""
    v, c = keys // CHILDREN, keys % CHILDREN
    d1, d2 = scene.dims[1], scene.dims[2]
    ijk = torch.stack([v // (d1 * d2), v // d2 % d1, v % d2], 1).double()
    sub = torch.stack([c // (SIDE * SIDE), c // SIDE % SIDE, c % SIDE], 1).double()
    return scene.lo + scene.cell * (ijk + (sub + local.double()) / SIDE)


def subset(scene: ChildScene, sel: Tensor) -> ChildScene:
    """Restrict a scene to windows sel (S,), sorted: their parents, points, targets."""
    par = ranges(scene.par_cu[sel], scene.par_cu[sel + 1] - scene.par_cu[sel])
    pts = ranges(scene.pt_cu[sel], scene.pt_cu[sel + 1] - scene.pt_cu[sel])
    cu = lambda c: torch.cat([c.new_zeros(1), torch.cumsum(c, 0)])  # noqa: E731
    keep = torch.isin(scene.keys // CHILDREN, scene.parents[par])
    return dataclasses.replace(
        scene,
        windows=scene.windows[sel],
        par_cu=cu(scene.par_cu[sel + 1] - scene.par_cu[sel]),
        parents=scene.parents[par],
        stats=scene.stats[par],
        pt_cu=cu(scene.pt_cu[sel + 1] - scene.pt_cu[sel]),
        points=scene.points[pts],
        keys=scene.keys[keep],
        targets=scene.targets[keep],
    )


def oracle_points(scene: ChildScene) -> Tensor:
    """Return the zero-loss cloud (C, 3): every target point."""
    return points_of(scene, scene.keys, scene.targets)


def _pack_order(lengths: list[int], order: list[int], budget: int) -> list[Tensor]:
    """Group `order` into contiguous chunks of at most `budget` tokens."""
    chunks, start, total = [], 0, 0
    for i, idx in enumerate(order):
        n = lengths[idx]
        if total + n > budget and i > start:
            chunks.append(torch.tensor(order[start:i], dtype=torch.long))
            start, total = i, 0
        total += n
    chunks.append(torch.tensor(order[start:], dtype=torch.long))
    return chunks


def window_batches(scene: ChildScene, budget: int) -> list[Tensor]:
    """Split all windows, in order, into runs of at most `budget` tokens."""
    lengths = tokens_per_window(scene).cpu().tolist()
    return _pack_order(lengths, list(range(len(lengths))), budget)


def random_windows(scene: ChildScene, budget: int, gen: torch.Generator) -> Tensor:
    """Uniformly pick one chunk of a random window partition up to `budget` tokens."""
    lengths = tokens_per_window(scene).cpu().tolist()
    order = torch.randperm(len(lengths), generator=gen).tolist()
    chunks = _pack_order(lengths, order, budget)
    pick = int(torch.randint(len(chunks), (), generator=gen))
    return chunks[pick].sort().values


def zero_inputs(scene: ChildScene) -> ChildScene:
    """Return a copy of `scene` with Déjà View point tokens removed and stats zeroed."""
    return dataclasses.replace(
        scene,
        stats=torch.zeros_like(scene.stats),
        pt_cu=torch.zeros_like(scene.pt_cu),
        points=scene.points[:0],
    )


@torch.no_grad()
def eval_losses(model: FineStage, scene: ChildScene, budget: int) -> dict[str, float]:
    """Deterministic full-scene BCE and Euclidean distance across `window_batches`."""
    was_training = model.training
    model.eval()
    bce_sum, n_child, dist_sum, n_occ = 0.0, 0, 0.0, 0
    try:
        for sel in window_batches(scene, budget):
            b = batch_of(scene, sel.to(scene.parents.device))
            logit, point = model(scene, b)
            occ, where = member(child_keys(scene, b.parent).reshape(-1), scene.keys)
            bce_sum += float(
                F.binary_cross_entropy_with_logits(
                    logit.reshape(-1), occ.float(), reduction="sum"
                )
            )
            n_child += occ.numel()
            if occ.any():
                diff = point.reshape(-1, 3)[occ] - scene.targets[where[occ]]
                dist_sum += float(torch.linalg.vector_norm(diff, dim=1).sum())
                n_occ += int(occ.sum())
    finally:
        model.train(was_training)
    bce = bce_sum / max(n_child, 1)
    dist = dist_sum / max(n_occ, 1)
    return {"child": bce, "dist": dist, "total": bce + dist}


@torch.no_grad()
def generate(
    model: FineStage,
    scene: ChildScene,
    budget: int,
    *,
    threshold: float = 0.0,
    min_per_parent: int = 0,
) -> Tensor:
    """Return the model's cloud (N, 3), Deja View's frame: children > threshold."""
    out = []
    for sel in window_batches(scene, budget):
        b = batch_of(scene, sel.to(scene.parents.device))
        logit, point = model(scene, b)
        keep = logit > threshold
        if min_per_parent > 0 and len(logit) > 0:
            need = keep.sum(1) < min_per_parent
            if need.any():
                idx = logit.topk(min_per_parent, dim=1).indices
                top = torch.zeros_like(keep).scatter_(
                    1, idx, torch.ones_like(idx, dtype=torch.bool)
                )
                keep = keep | (top & need[:, None])
        out.append(points_of(scene, child_keys(scene, b.parent)[keep], point[keep]))
    return torch.cat(out)


def chamfer_cm(points: np.ndarray, target: np.ndarray, scale: float) -> dict:
    """Accuracy, completeness and Chamfer in cm of two clouds in a frame of `scale`."""
    if len(points) == 0:
        return {"acc_cm": math.inf, "comp_cm": math.inf, "chamfer_cm": math.inf}
    acc = cKDTree(target).query(points, workers=-1)[0].mean() * 100 * scale
    comp = cKDTree(points).query(target, workers=-1)[0].mean() * 100 * scale
    return {"acc_cm": acc, "comp_cm": comp, "chamfer_cm": 0.5 * (acc + comp)}


def trivial_losses(scene: ChildScene, rate: float) -> dict[str, float]:
    """Full-scene loss of constant base-rate logit and centred child points (0.5)."""
    assert 0 < rate < 1
    logit = math.log(rate / (1.0 - rate))
    pos_loss = math.log1p(math.exp(-logit))
    neg_loss = math.log1p(math.exp(logit))
    n_child = CHILDREN * len(scene.parents)
    n_occ = len(scene.keys)
    bce = (n_occ * pos_loss + (n_child - n_occ) * neg_loss) / max(n_child, 1)
    dist = (
        float(torch.linalg.vector_norm(scene.targets.float() - 0.5, dim=1).mean())
        if n_occ > 0
        else 0.0
    )
    return {"child": bce, "dist": dist, "total": bce + dist}


def _dv_grid_coords(scene: ChildScene, *, parents_only: bool) -> tuple[Tensor, Tensor]:
    """Grid coordinates (P, 3) float64 and flat voxel indices (P,) of window points."""
    dev = scene.points.device
    if len(scene.points) == 0:
        return torch.empty((0, 3), dtype=torch.float64, device=dev), torch.empty(
            0, dtype=torch.long, device=dev
        )
    wd1, wd2 = scene.dims[1] // SIDE, scene.dims[2] // SIDE
    w = scene.windows
    w_ijk = torch.stack([w // (wd1 * wd2), w // wd2 % wd1, w % wd2], 1)
    origin = torch.repeat_interleave(w_ijk * SIDE, scene.pt_cu.diff(), 0).double()
    g = (scene.points[:, :3].double() + 0.5) * SIDE + origin
    dims_t = torch.tensor(scene.dims, dtype=torch.long, device=dev)
    ijk = torch.floor(g).long().clamp(min=0).minimum(dims_t - 1)
    d1, d2 = scene.dims[1], scene.dims[2]
    v = (ijk[:, 0] * d1 + ijk[:, 1]) * d2 + ijk[:, 2]
    if parents_only and len(scene.parents) > 0:
        keep, _ = member(v, scene.parents.sort().values)
        return g[keep], v[keep]
    if parents_only:
        return g[:0], v[:0]
    return g, v


def dv_points_of(scene: ChildScene, *, parents_only: bool = False) -> Tensor:
    """Deja View points (P, 3) in Deja View's frame, optionally only in parents."""
    g, _ = _dv_grid_coords(scene, parents_only=parents_only)
    return scene.lo.double() + scene.cell * g


def dv_child_means_in_parents(scene: ChildScene) -> Tensor:
    """Mean Deja View point (N, 3) per child holding >=1 point inside oracle parents."""
    g, v = _dv_grid_coords(scene, parents_only=True)
    if len(g) == 0:
        return torch.empty((0, 3), dtype=torch.float64, device=g.device)
    dims_t = torch.tensor(scene.dims, dtype=torch.long, device=g.device)
    ijk = torch.floor(g).long().clamp(min=0).minimum(dims_t - 1)
    sub = torch.floor((g - ijk.double()) * SIDE).long().clamp(0, SIDE - 1)
    key = v * CHILDREN + (sub[:, 0] * SIDE + sub[:, 1]) * SIDE + sub[:, 2]
    _, inv, counts = torch.unique(key, return_inverse=True, return_counts=True)
    pts = scene.lo.double() + scene.cell * g
    sums = torch.zeros((len(counts), 3), dtype=torch.float64, device=g.device)
    sums.index_add_(0, inv, pts)
    return sums / counts[:, None].double()


def random_octahedral(
    gen: torch.Generator,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Sample one of the 48 signed axis permutations of a cube."""
    perms = (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )
    p_idx = int(torch.randint(len(perms), (), generator=gen))
    s_idx = int(torch.randint(8, (), generator=gen))
    sign = (
        1 if (s_idx & 1) == 0 else -1,
        1 if (s_idx & 2) == 0 else -1,
        1 if (s_idx & 4) == 0 else -1,
    )
    return perms[p_idx], sign


def octahedral_transform(  # noqa: PLR0913, PLR0917 - batch tensors and symmetry indices
    stats: Tensor,
    points: Tensor,
    pos: Tensor,
    targets: Tensor,
    perm: tuple[int, int, int],
    sign: tuple[int, int, int],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Apply a signed axis permutation to batch stats, points, positions and targets."""
    p = torch.tensor(perm, dtype=torch.long, device=pos.device)
    s_pos = torch.tensor(sign, dtype=pos.dtype, device=pos.device)
    s_st = torch.tensor(sign, dtype=stats.dtype, device=stats.device)

    st = stats.clone()
    st[:, 2:5] = stats[:, 2:5][:, p] * s_st
    cov = torch.stack(
        [
            torch.stack([stats[:, 5], stats[:, 8], stats[:, 9]], -1),
            torch.stack([stats[:, 8], stats[:, 6], stats[:, 10]], -1),
            torch.stack([stats[:, 9], stats[:, 10], stats[:, 7]], -1),
        ],
        -2,
    )
    cp = cov[:, p][:, :, p] * (s_st[:, None] * s_st[None, :])
    st[:, 5] = cp[:, 0, 0]
    st[:, 6] = cp[:, 1, 1]
    st[:, 7] = cp[:, 2, 2]
    st[:, 8] = cp[:, 0, 1]
    st[:, 9] = cp[:, 0, 2]
    st[:, 10] = cp[:, 1, 2]
    st[:, 16:19] = stats[:, 16:19][:, p] * s_st

    pt = points.clone()
    s_pt = torch.tensor(sign, dtype=points.dtype, device=points.device)
    pt[:, :3] = points[:, :3][:, p] * s_pt
    pt[:, 7:10] = points[:, 7:10][:, p] * s_pt

    pos_p = pos[:, p]
    pos_out = torch.where(s_pos > 0, pos_p, WINDOW - pos_p)

    s_tgt = torch.tensor(sign, dtype=targets.dtype, device=targets.device)
    tgt_p = targets[:, p]
    tgt_out = torch.where(s_tgt > 0, tgt_p, 1.0 - tgt_p)
    return st, pt, pos_out, tgt_out


def color_jitter_batch(
    stats: Tensor, points: Tensor, jitter: float, gen: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Shift scene RGB colours uniformly by [-jitter, +jitter] on occupied entries."""
    if jitter <= 0.0:
        return stats, points
    delta = (torch.rand(3, generator=gen, dtype=stats.dtype) * 2.0 - 1.0) * jitter
    st, pt = stats.clone(), points.clone()
    occ = st[:, 1] == 0
    st[occ, 11:14] = st[occ, 11:14] + delta.to(st.device)
    pt[:, 3:6] = pt[:, 3:6] + delta.to(pt.device, dtype=pt.dtype)
    return st, pt


def child_local_stats(
    scene: ChildScene,
    b: Batch,
    points: Tensor | None = None,
    stats: Tensor | None = None,
    pos: Tensor | None = None,
) -> Tensor:
    """Per-child (B, 64, 8) local statistics of Deja View points inside each child."""
    st = scene.stats[b.parent] if stats is None else stats
    pt = scene.points[b.point] if points is None else points
    ps = b.pos if pos is None else pos
    num_parents = len(b.parent)
    num_slots = num_parents * CHILDREN
    dev = ps.device
    if num_parents == 0 or len(pt) == 0:
        out = torch.zeros(
            (num_parents, CHILDREN, CHILD_STATS), dtype=torch.float32, device=dev
        )
        out[..., 1] = 1.0
        return out

    bounds = b.cu[1:]
    w_child = torch.bucketize(b.child_at.reshape(-1), bounds, right=True)
    w_pt = torch.bucketize(b.point_at, bounds, right=True)
    grid = torch.full(
        (len(bounds), WINDOW, WINDOW, WINDOW), -1, dtype=torch.int32, device=dev
    )
    c_xyz = torch.floor(ps[b.child_at.reshape(-1)]).long().clamp(0, WINDOW - 1)
    grid[w_child, c_xyz[:, 0], c_xyz[:, 1], c_xyz[:, 2]] = torch.arange(
        num_slots, dtype=torch.int32, device=dev
    )

    p_pos = ps[b.point_at]
    p_xyz = torch.floor(p_pos).long().clamp(0, WINDOW - 1)
    slot = grid[w_pt, p_xyz[:, 0], p_xyz[:, 1], p_xyz[:, 2]].long()
    keep = slot >= 0
    slot = slot[keep]
    local = (p_pos[keep] - p_xyz[keep].to(p_pos.dtype)).float()
    pt_k = pt[keep].float()

    n = torch.zeros(num_slots, dtype=torch.float32, device=dev).index_add_(
        0, slot, torch.ones(len(slot), dtype=torch.float32, device=dev)
    )
    denom = n.clamp(min=1.0)[:, None]
    occ = n > 0
    mean_local = (
        torch.zeros((num_slots, 3), dtype=torch.float32, device=dev).index_add_(
            0, slot, local
        )
        / denom
    )
    mean_conf = torch.zeros(num_slots, dtype=torch.float32, device=dev).index_add_(
        0, slot, pt_k[:, 6]
    ) / n.clamp(min=1.0)
    mean_ray = (
        torch.zeros((num_slots, 3), dtype=torch.float32, device=dev).index_add_(
            0, slot, pt_k[:, 7:10]
        )
        / denom
    )
    ray_len = torch.linalg.vector_norm(mean_ray, dim=1)
    mean_col = (
        torch.zeros((num_slots, 3), dtype=torch.float32, device=dev).index_add_(
            0, slot, pt_k[:, 3:6]
        )
        / denom
    )
    par_col = (
        st[:, 11:14][:, None].expand(-1, CHILDREN, -1).reshape(num_slots, 3).float()
    )
    par_occ = (st[:, 1] == 0)[:, None].expand(-1, CHILDREN).reshape(num_slots)
    col_diff = torch.where(
        occ & par_occ,
        torch.linalg.vector_norm(mean_col - par_col, dim=1),
        torch.zeros(num_slots, dtype=torch.float32, device=dev),
    )
    out = torch.cat(
        [
            torch.log1p(n)[:, None],
            (~occ).float()[:, None],
            torch.where(occ[:, None], mean_local - 0.5, torch.zeros_like(mean_local)),
            torch.where(occ, mean_conf, torch.zeros_like(mean_conf))[:, None],
            torch.where(occ, ray_len, torch.zeros_like(ray_len))[:, None],
            col_diff[:, None],
        ],
        dim=1,
    )
    assert torch.isfinite(out).all()
    return out.view(num_parents, CHILDREN, CHILD_STATS)
