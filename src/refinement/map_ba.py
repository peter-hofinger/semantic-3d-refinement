"""Two-stage MAP bundle adjustment of a feed-forward prediction (E102i).

Log-depth is d_i = d_i^0 + s_i + delta_i (prediction, one scale per view, residual) and
the pose T_i = exp(xi_i^) T_i^0 (world to camera, xi_0 = 0). The negative log-posterior
in units of chi^2 / 2, summed over all matches m and pixels u, over one constant:

  E = [ sum_m rho_cr(r' L r) + sum_m rho_cd((log p_z - d_j(u_j))^2 / sigma_d^2)
        + sum_u c delta_u^2 / (2 sigma_0^2)
        + sum_(u,v) w_uv (delta_u - delta_v)^2 / (2 sigma_g^2)
        + H W (sum |xi_i|^2 / (2 sigma_xi^2) + sum s_i^2 / (2 sigma_s^2)) ] / (N H W)

r = pi(p) - u_j in pixels with p the match's source pixel lifted and moved to view j,
L RoMa's clamped precision, rho_c(q) = c^2 / 2 log(1 + q / c^2) the Cauchy (Lorentzian)
M-estimator (Black and Anandan 1996), c the clamped confidence over its view's mean,
(u, v) the 4-neighbours, each pair once, and w_uv = exp(-|I_u - I_v|^2 / (2 sigma_I^2)).

Solved with L-BFGS and a strong Wolfe line search in blocks (Triggs et al. 2000):
stage 1 over {xi, s} with delta = 0, stage 2 alternating delta and xi. A trial step with
a non-finite value, |delta| > delta_max or too many matches behind their camera returns
a large value with zero gradient, so the line search backs off.

This is the project's geometric (non-semantic) bundle adjustment baseline,
`configs/map_ba.yaml`. Annealed Welsch weights (E102k) and image-guided TGV^2 on a
multi-grid with free-space carving (E102j) did not displace it; `experiments/LOG.md`.
"""

import dataclasses
import math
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
    sample,
    se3_exp,
)
from src.refinement.roma_matches import GridMatches, cached_grid_matches

NEAR = 1e-3  # a point's z is clamped here, in the prediction's units
PENALTY = 1e8  # the value of a rejected trial step
BLOCK = 4096  # matches of one pair that share a transform
CHUNK = 128  # blocks per backward pass
DATA = ("reproj", "depth")
TERMS = (*DATA, "prior", "smooth")


@dataclasses.dataclass(frozen=True)
class MapBAConfig:
    """Hyperparameters; `configs/map_ba.yaml` says what each one is."""

    covis_min: float
    covis_depth: float
    stride: int
    overlap_min: float
    cycle_px: float
    precision_min: float
    precision_max: float
    c_reproj: float
    c_depth: float
    sigma_depth: float
    sigma_prior: float
    sigma_smooth: float
    sigma_image: float
    sigma_pose: float
    sigma_scale: float
    confidence_min: float
    confidence_max: float
    delta_max: float
    behind_max: float
    stage1_iters: int
    stage1_history: int
    depth_iters: int
    depth_history: int
    pose_iters: int
    pose_history: int
    cycles: int
    tolerance_grad: float
    tolerance_change: float
    smooth_kind: str = "l2"
    smooth_eps: float = 0.001
    use_prior: bool = True
    use_depth: bool = True
    use_precision: bool = True
    use_stage1: bool = True
    gauge_scale: bool = True
    opt_focal: bool = False
    sigma_focal: float = 0.1
    max_neighbors: int = 0


class Blocks(NamedTuple):
    """K blocks of B matches, one directed view pair each; `valid` masks the padding."""

    view_i: Tensor  # (K,) int64
    view_j: Tensor  # (K,) int64
    source: Tensor  # (K, B) int64, flat pixel in view i
    u_j: Tensor  # (K, B, 2) normalized
    precision: Tensor  # (K, B, 3): p00, p01, p11
    valid: Tensor  # (K, B) bool

    def part(self, start: int, stop: int) -> "Blocks":
        """Return the blocks start..stop."""
        return Blocks(*(field[start:stop] for field in self))


def prune_matches(
    matches: GridMatches, overlap: Tensor, max_neighbors: int
) -> GridMatches:
    """Keep only directed matches belonging to each view's top-k covisible partners."""
    if max_neighbors <= 0:
        return matches
    views = len(overlap)
    assert overlap.shape == (views, views), overlap.shape
    sym = torch.maximum(overlap, overlap.T).clone()
    sym.fill_diagonal_(-1.0)
    k = min(max_neighbors, views - 1)
    top = torch.topk(sym, k, dim=1).indices
    keep_edges: set[tuple[int, int]] = set()
    for i in range(views):
        for j in top[i].tolist():
            if sym[i, j] > 0:
                keep_edges.add((min(i, j), max(i, j)))
    pair_list = matches.pairs.tolist()
    keep_pair = torch.tensor(
        [(min(u, v), max(u, v)) in keep_edges for u, v in pair_list],
        dtype=torch.bool,
    )
    assert keep_pair.any(), "pruning removed all pairs"
    keep_match = torch.repeat_interleave(keep_pair, matches.counts)
    return GridMatches(
        matches.pairs[keep_pair],
        matches.counts[keep_pair],
        matches.source[keep_match],
        matches.u_j[keep_match],
        matches.precision[keep_match],
    )


def to_blocks(matches: GridMatches, block: int, device: torch.device) -> Blocks:
    """Pad every directed pair's matches to whole blocks, in order."""
    counts = matches.counts
    total = len(matches.source)
    per_pair = (counts + block - 1) // block
    pair = torch.repeat_interleave(torch.arange(len(counts)), counts)
    within = torch.arange(total) - (counts.cumsum(0) - counts)[pair]
    slot = (per_pair.cumsum(0) - per_pair)[pair] * block + within
    size = int(per_pair.sum()) * block
    source = torch.zeros(size, dtype=torch.int64)
    source[slot] = matches.source.long()
    u_j, precision = torch.zeros(size, 2), torch.zeros(size, 3)
    u_j[slot] = matches.u_j.float()
    precision[slot] = matches.precision.float()
    valid = torch.zeros(size, dtype=torch.bool)
    valid[slot] = True
    views = torch.repeat_interleave(matches.pairs, per_pair, dim=0)
    shaped = (
        field.reshape(-1, block, *field.shape[1:])
        for field in (source, u_j, precision, valid)
    )
    return Blocks(*(f.to(device) for f in (views[:, 0], views[:, 1], *shaped)))


class Problem(NamedTuple):
    """The fixed data of one scene's posterior."""

    start: Tensor  # (V, H, W) predicted log-depth d^0
    confidence: Tensor  # (V, H, W) c
    weight_x: Tensor  # (V, H, W - 1) w between horizontal neighbours
    weight_y: Tensor  # (V, H - 1, W)
    cameras: Cameras
    blocks: Blocks


def problem(  # noqa: PLR0913, PLR0917 - six distinct inputs, one contract
    depth: Tensor,
    confidence: Tensor,
    images: Tensor,
    cameras: Cameras,
    blocks: Blocks,
    cfg: MapBAConfig,
) -> Problem:
    """Check the inputs and assemble the fixed data; images (V, H, W, 3) in [0, 1]."""
    assert depth.ndim == 3 and depth.shape == confidence.shape, depth.shape  # noqa: PLR2004
    assert images.shape == (*depth.shape, 3), images.shape
    assert depth.isfinite().all() and (depth > 0).all()
    assert confidence.isfinite().all() and (confidence >= 0).all()
    assert float(images.min()) >= 0 and float(images.max()) <= 1
    relative = confidence / confidence.mean((1, 2), keepdim=True)
    twice = 2 * cfg.sigma_image**2
    across = ((images[:, :, 1:] - images[:, :, :-1]) ** 2).sum(-1)
    down = ((images[:, 1:] - images[:, :-1]) ** 2).sum(-1)
    return Problem(
        depth.log(),
        relative.clamp(cfg.confidence_min, cfg.confidence_max),
        torch.exp(-across / twice),
        torch.exp(-down / twice),
        cameras,
        blocks,
    )


class State(NamedTuple):
    """The unknowns: residual (V, H, W), view log-scales, twists, log-focal."""

    delta: Tensor
    scale: Tensor
    xi: Tensor
    log_f: Tensor


def initial(data: Problem) -> State:
    """Return the prediction itself: every unknown zero."""
    views = len(data.start)
    return State(
        torch.zeros_like(data.start),
        data.start.new_zeros(views),
        data.start.new_zeros(views, 6),
        data.start.new_zeros(()),
    )


def log_depth(state: State, data: Problem) -> Tensor:
    """Return d = d^0 + s + delta."""
    return data.start + state.scale[:, None, None] + state.delta


def free_twists(xi: Tensor) -> Tensor:
    """Return xi with the first view's held at zero, the gauge."""
    mask = torch.ones_like(xi)
    mask[0] = 0
    return xi * mask


def posed(state: State, data: Problem) -> Cameras:
    """Return the cameras with T_i = exp(xi_i^) T_i^0 and shared focal scale."""
    poses = se3_exp(free_twists(state.xi)) @ data.cameras.world_to_cam
    k = data.cameras.k
    if state.log_f.requires_grad or float(state.log_f.detach().abs()) > 0:
        scale = state.log_f.exp()
        one = torch.ones_like(scale)
        row0 = torch.stack([scale, one, one])
        row1 = torch.stack([one, scale, one])
        row2 = torch.stack([one, one, one])
        k = k * torch.stack([row0, row1, row2])
    return Cameras(k, poses)


def match_residuals(
    depth_log: Tensor, cameras: Cameras, blocks: Blocks
) -> tuple[Tensor, Tensor, Tensor]:
    """Return r (K, B, 2) pixels, the log-depth gap (K, B) and p_z (K, B)."""
    height, width = depth_log.shape[1:]
    i, j = blocks.view_i, blocks.view_j
    grid = torch.stack((blocks.source % width, blocks.source // width), -1)
    grid = grid.to(depth_log.dtype)
    ones = torch.ones_like(grid[..., :1])
    rays = torch.cat((grid, ones), -1) @ torch.linalg.inv(cameras.k)[i].mT
    own = depth_log.flatten(1)[i[:, None], blocks.source]
    rot, t = cameras.world_to_cam[:, :3, :3], cameras.world_to_cam[:, :3, 3]
    turn = rot[j] @ rot[i].mT
    shift = t[j] - (turn @ t[i][..., None])[..., 0]
    there = (rays * own.exp()[..., None]) @ turn.mT + shift[:, None]
    z = there[..., 2]
    safe = z.clamp_min(NEAR)
    plane = torch.cat((there[..., :2] / safe[..., None], ones), -1)
    r = plane @ cameras.k[j][:, :2].mT - pixels(blocks.u_j, height, width)
    view = j[:, None].expand_as(blocks.source).reshape(-1)
    other = sample(depth_log, view, blocks.u_j.reshape(-1, 2)).reshape(z.shape)
    return r, safe.log() - other, z


def cauchy(squared: Tensor, c: float) -> Tensor:
    """Return rho_c(q) = c^2 / 2 log(1 + q / c^2) of squared residuals q."""
    return c**2 / 2 * torch.log1p(squared / c**2)


def data_costs(
    depth_log: Tensor, cameras: Cameras, blocks: Blocks, cfg: MapBAConfig
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the summed reprojection and depth costs and the matches behind (count)."""
    r, gap, z = match_residuals(depth_log, cameras, blocks)
    x, y = r[..., 0], r[..., 1]
    if cfg.use_precision:
        p00, p01, p11 = blocks.precision.unbind(-1)
        mahalanobis = (p00 * x * x + 2 * p01 * x * y + p11 * y * y).clamp_min(0)
    else:
        mahalanobis = x * x + y * y
    reproj = cauchy(mahalanobis, cfg.c_reproj) * blocks.valid
    if cfg.use_depth:
        depth = cauchy((gap / cfg.sigma_depth) ** 2, cfg.c_depth) * blocks.valid
        depth_sum = depth.sum(dtype=torch.float64)
    else:
        depth_sum = reproj.new_zeros((), dtype=torch.float64)
    behind = ((z <= NEAR) & blocks.valid).sum()
    return reproj.sum(dtype=torch.float64), depth_sum, behind


def prior_cost(delta: Tensor, data: Problem, cfg: MapBAConfig) -> Tensor:
    """Return sum c delta^2 / (2 sigma_0^2), or zero when disabled."""
    if not cfg.use_prior:
        return delta.new_zeros((), dtype=torch.float64)
    total = (data.confidence * delta**2).sum(dtype=torch.float64)
    return total / (2 * cfg.sigma_prior**2)


def smooth_cost(delta: Tensor, data: Problem, cfg: MapBAConfig) -> Tensor:
    """Return the spatial smoothness cost over 4-neighbour pairs."""
    assert cfg.smooth_kind in {"l2", "charbonnier"}, cfg.smooth_kind
    dx = delta[:, :, 1:] - delta[:, :, :-1]
    dy = delta[:, 1:] - delta[:, :-1]
    if cfg.smooth_kind == "l2":
        across = data.weight_x * dx**2
        down = data.weight_y * dy**2
        total = across.sum(dtype=torch.float64) + down.sum(dtype=torch.float64)
        return total / (2 * cfg.sigma_smooth**2)
    assert cfg.smooth_eps > 0, cfg.smooth_eps
    eps = cfg.smooth_eps
    across = data.weight_x * (torch.sqrt(dx * dx + eps * eps) - eps)
    down = data.weight_y * (torch.sqrt(dy * dy + eps * eps) - eps)
    total = across.sum(dtype=torch.float64) + down.sum(dtype=torch.float64)
    return total / cfg.sigma_smooth


def gauge_cost(state: State, cfg: MapBAConfig) -> Tensor:
    """Return the pose, scale and optional focal priors."""
    twists = (free_twists(state.xi) ** 2).sum() / (2 * cfg.sigma_pose**2)
    scales = (state.scale**2).sum() / (2 * cfg.sigma_scale**2)
    focal = (state.log_f**2) / (2 * cfg.sigma_focal**2) if cfg.opt_focal else 0.0
    factor = state.delta[0].numel() if cfg.gauge_scale else 1
    return factor * (twists + scales + focal).double()


def backward_energy(state: State, data: Problem, cfg: MapBAConfig) -> float | None:
    """Return E and add its gradient to the unknowns that need one; None: rejected."""
    if not float(state.delta.detach().abs().max()) <= cfg.delta_max:
        return None
    norm = state.delta.numel()
    total, behind = 0.0, 0
    for start in range(0, len(data.blocks.view_i), CHUNK):
        reproj, depth, lost = data_costs(
            log_depth(state, data),
            posed(state, data),
            data.blocks.part(start, start + CHUNK),
            cfg,
        )
        part = (reproj + depth) / norm
        part.backward()
        total += float(part.detach())
        behind += int(lost)
    rest = (
        prior_cost(state.delta, data, cfg)
        + smooth_cost(state.delta, data, cfg)
        + gauge_cost(state, cfg)
    ) / norm
    rest.backward()
    total += float(rest.detach())
    if behind > cfg.behind_max * int(data.blocks.valid.sum()):
        return None
    return total if math.isfinite(total) else None


def solve(  # noqa: PLR0913 - one L-BFGS block: which unknowns and its settings
    state: State,
    names: tuple[str, ...],
    data: Problem,
    cfg: MapBAConfig,
    *,
    iters: int,
    history: int,
    tolerances: dict[str, float],
) -> tuple[State, dict]:
    """Minimize E over the named unknowns; return the state and the block's record."""
    params = [getattr(state, name).clone().requires_grad_() for name in names]
    now = state._replace(**dict(zip(names, params, strict=True)))
    solver = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=iters,
        history_size=history,
        line_search_fn="strong_wolfe",
        **tolerances,
    )
    values, rejected = [], [0]

    def closure() -> float:
        for p in params:
            p.grad = torch.zeros_like(p)
        value = backward_energy(now, data, cfg)
        if value is None:
            for p in params:
                p.grad = torch.zeros_like(p)
            rejected[0] += 1
            return PENALTY
        values.append(value)
        return value

    solver.step(closure)
    info = solver.state[params[0]]
    done = state._replace(
        **{name: p.detach() for name, p in zip(names, params, strict=True)}
    )
    assert all(field.isfinite().all() for field in done)
    return done, {
        "block": "+".join(names),
        "iterations": int(info["n_iter"]),
        "evaluations": int(info["func_evals"]),
        "rejected": rejected[0],
        "values": values,
    }


def stage1(data: Problem, cfg: MapBAConfig) -> tuple[State, list[dict]]:
    """Solve poses and per-view scales (and shared focal if enabled), residual zero."""
    tolerances = {
        "tolerance_grad": cfg.tolerance_grad,
        "tolerance_change": cfg.tolerance_change,
    }
    names = ("xi", "scale", "log_f") if cfg.opt_focal else ("xi", "scale")
    state, record = solve(
        initial(data),
        names,
        data,
        cfg,
        iters=cfg.stage1_iters,
        history=cfg.stage1_history,
        tolerances=tolerances,
    )
    return state, [record]


def stage2(state: State, data: Problem, cfg: MapBAConfig) -> tuple[State, list[dict]]:
    """Alternate the residual (poses fixed) and the poses (depth fixed)."""
    tolerances = {
        "tolerance_grad": cfg.tolerance_grad,
        "tolerance_change": cfg.tolerance_change,
    }
    pose_names = ("xi", "log_f") if cfg.opt_focal else ("xi",)
    records = []
    for _ in range(cfg.cycles):
        state, record = solve(
            state,
            ("delta",),
            data,
            cfg,
            iters=cfg.depth_iters,
            history=cfg.depth_history,
            tolerances=tolerances,
        )
        records.append(record)
        state, record = solve(
            state,
            pose_names,
            data,
            cfg,
            iters=cfg.pose_iters,
            history=cfg.pose_history,
            tolerances={},
        )
        records.append(record)
    return state, records


@torch.no_grad()
def agreement(state: State, data: Problem) -> dict[str, float]:
    """Return the reprojection (px) and relative depth (%) errors on the matches."""
    depth_log, cameras = log_depth(state, data), posed(state, data)
    reproj, depth = [], []
    for start in range(0, len(data.blocks.view_i), CHUNK):
        part = data.blocks.part(start, start + CHUNK)
        r, gap, _ = match_residuals(depth_log, cameras, part)
        reproj.append(r[part.valid].norm(dim=-1))
        depth.append(torch.expm1(gap[part.valid]).abs())
    reproj, depth = torch.cat(reproj), torch.cat(depth)
    return {
        "reproj_median_px": float(reproj.median()),
        "reproj_mean_px": float(reproj.mean()),
        "depth_median_pct": 100 * float(depth.median()),
    }


def term_gradients(state: State, data: Problem, cfg: MapBAConfig) -> dict[str, float]:
    """Return each term's RMS gradient in the residual, as part of E."""
    delta = state.delta.clone().requires_grad_()
    now = state._replace(delta=delta)
    norm = delta.numel()
    sums = {name: torch.zeros_like(delta) for name in DATA}
    for start in range(0, len(data.blocks.view_i), CHUNK):
        part = data.blocks.part(start, start + CHUNK)
        reproj, depth, _ = data_costs(log_depth(now, data), posed(now, data), part, cfg)
        for name, cost in zip(DATA, (reproj, depth), strict=True):
            if cost.requires_grad:
                sums[name] += torch.autograd.grad(
                    cost / norm, delta, retain_graph=True
                )[0]
    for name, cost in (("prior", prior_cost), ("smooth", smooth_cost)):
        term = cost(delta, data, cfg)
        sums[name] = (
            torch.autograd.grad(term / norm, delta)[0]
            if term.requires_grad
            else torch.zeros_like(delta)
        )
    return {name: float(sums[name].square().mean().sqrt()) for name in TERMS}


class MapScene:
    """One scene's matches and problem; stage 1 is solved once per setting of it."""

    def __init__(  # noqa: PLR0913, PLR0917 - the scene's arrays and its cache
        self,
        cfg: MapBAConfig,
        depth: Tensor,
        confidence: Tensor,
        images: np.ndarray,
        cameras: Cameras,
        cache: Path,
    ) -> None:
        """Match the covisible pairs (cached) and keep the scene's arrays."""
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
        self.record = {
            "pairs": len(pairs),
            "matches": len(matches.source),
            "match_s": seconds,
        }
        self.blocks = to_blocks(matches, BLOCK, depth.device)
        self.blocks_by_k: dict[int, Blocks] = {0: self.blocks}
        self.pair_counts: dict[int, int] = {0: len(pairs)}
        pictures = torch.from_numpy(images).to(depth.device) / 255
        self.arrays = (depth, confidence, pictures, cameras)
        self.first: dict[MapBAConfig, tuple[State, list[dict], float]] = {}

    def problem(self, cfg: MapBAConfig) -> Problem:
        """Return the scene's problem under these settings."""
        if cfg.max_neighbors not in self.blocks_by_k:
            pruned = prune_matches(self.matches, self.overlap, cfg.max_neighbors)
            self.blocks_by_k[cfg.max_neighbors] = to_blocks(pruned, BLOCK, self.device)
            self.pair_counts[cfg.max_neighbors] = len(
                {(min(u, v), max(u, v)) for u, v in pruned.pairs.tolist()}
            )
        return problem(*self.arrays, self.blocks_by_k[cfg.max_neighbors], cfg)

    def run(self, stage: int, cfg: MapBAConfig) -> tuple[Tensor, Cameras, dict]:
        """Solve up to `stage` (1 or 2): depth, cameras and diagnostics."""
        assert stage in {1, 2}, stage
        data = self.problem(cfg)
        if not cfg.use_stage1:
            state, records, first_s = initial(data), [], 0.0
        else:
            # what stage 1 does not read must not make it run again
            key = dataclasses.replace(
                cfg,
                sigma_prior=1.0,
                sigma_smooth=1.0,
                smooth_kind="l2",
                smooth_eps=0.001,
                use_prior=True,
                depth_iters=1,
                pose_iters=1,
                cycles=1,
            )
            if key not in self.first:
                start = time.perf_counter()
                state, records = stage1(data, cfg)
                self.first[key] = (state, records, time.perf_counter() - start)
            state, records, first_s = self.first[key]
        record = dict(self.record) | {
            "stage1_s": first_s,
            "kept_pairs": self.pair_counts[cfg.max_neighbors],
            "kept_matches": int(self.blocks_by_k[cfg.max_neighbors].valid.sum()),
        }
        if cfg.opt_focal:
            record["focal_scale"] = float(state.log_f.exp())
        if stage == 2:  # noqa: PLR2004 - the second stage
            record["gradients_start"] = term_gradients(state, data, cfg)
            start = time.perf_counter()
            state, second = stage2(state, data, cfg)
            record["stage2_s"] = time.perf_counter() - start
            record["gradients_end"] = term_gradients(state, data, cfg)
            records = records + second
        cameras = posed(state, data)
        record |= {
            "before": agreement(initial(data), data),
            "after": agreement(state, data),
            "abs_delta_mean": float(state.delta.abs().mean()),
            "abs_scale_mean": float(state.scale.abs().mean()),
            "solves": records,
        }
        depth = log_depth(state, data).exp()
        assert depth.isfinite().all() and (depth > 0).all()
        return depth, cameras, record
