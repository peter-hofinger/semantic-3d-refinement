import dataclasses
from pathlib import Path

import pytest
import torch
import yaml
from torch.nn import functional as F  # noqa: N812

from src.refinement.cameras import (
    Cameras,
    covisibility,
    covisible_pairs,
    lift,
    normalized,
    project,
    sample,
    se3_exp,
)
from src.refinement.map_ba import (
    Blocks,
    MapBAConfig,
    State,
    agreement,
    backward_energy,
    cauchy,
    data_costs,
    gauge_cost,
    initial,
    log_depth,
    posed,
    prior_cost,
    problem,
    prune_matches,
    smooth_cost,
    stage1,
    stage2,
    term_gradients,
    to_blocks,
)
from src.refinement.roma_matches import (
    GridMatches,
    clamped,
    normalized_grid,
    passes,
)

H, W = 24, 32
CFG = MapBAConfig(**yaml.safe_load(Path("configs/map_ba.yaml").read_text())["map_ba"])


def plane_scene(views: int = 3) -> tuple[torch.Tensor, Cameras]:
    """Cameras around the origin looking at the plane z = 4 + 0.2 x: depth, cameras."""
    k = torch.tensor([[30.0, 0, 15.5], [0, 30.0, 11.5], [0, 0, 1]], dtype=torch.float64)
    twists = torch.tensor(
        [[0.0] * 6, [0, 0.08, 0, -0.35, 0.02, 0], [-0.05, -0.06, 0, 0.3, 0.2, 0.05]],
        dtype=torch.float64,
    )[:views]
    cameras = Cameras(k.repeat(views, 1, 1), se3_exp(twists))
    rotation, centre = cameras.rotation_centre()
    v, u = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    grid = torch.stack([u, v, torch.ones_like(u)], -1).double()
    rays = torch.einsum("vab,hwb->vhwa", rotation @ torch.linalg.inv(cameras.k), grid)
    normal = torch.tensor([-0.2, 0.0, 1.0], dtype=torch.float64)
    depth = (4 - centre @ normal)[:, None, None] / (rays @ normal)
    return depth, cameras


def grid_matches(depth: torch.Tensor, cameras: Cameras) -> GridMatches:
    """Every pixel of every view, matched into every other view by the true geometry."""
    world = lift(depth, cameras)
    index = torch.arange(H * W).reshape(H, W)
    pairs, counts, source, target = [], [], [], []
    for i in range(len(depth)):
        for j in range(len(depth)):
            if i == j:
                continue
            image, _ = project(world[i], cameras, j)
            there = normalized(image, H, W)
            keep = (there.abs() <= 1 - 2 / H).all(-1)
            pairs.append((i, j))
            counts.append(int(keep.sum()))
            source.append(index[keep].int())
            target.append(there[keep].float())
    u_j = torch.cat(target)
    precision = torch.tensor([1.0, 0.0, 1.0]).repeat(len(u_j), 1)
    return GridMatches(
        torch.tensor(pairs),
        torch.tensor(counts),
        torch.cat(source),
        u_j,
        precision,
    )


def blocks_of(matches: GridMatches, size: int = 256) -> Blocks:
    blocks = to_blocks(matches, size, torch.device("cpu"))
    return blocks._replace(u_j=blocks.u_j.double(), precision=blocks.precision.double())


def scene_problem(depth: torch.Tensor, cameras: Cameras, matches: GridMatches) -> tuple:
    images = torch.full((*depth.shape, 3), 0.5, dtype=torch.float64)
    return problem(
        depth, torch.ones_like(depth), images, cameras, blocks_of(matches), CFG
    )


def test_cauchy_is_quadratic_near_zero_and_redescends() -> None:
    small = torch.tensor(1e-4, dtype=torch.float64)
    torch.testing.assert_close(cauchy(small, 3.0), small / 2, rtol=1e-4, atol=0)
    r = torch.tensor([3.0, 30.0, 300.0], dtype=torch.float64, requires_grad=True)
    cauchy(r**2, 3.0).sum().backward()
    assert r.grad[0] > r.grad[1] > r.grad[2] > 0


def test_blocks_hold_every_match_once() -> None:
    depth, cameras = plane_scene()
    matches = grid_matches(depth, cameras)
    blocks = blocks_of(matches, 100)
    assert int(blocks.valid.sum()) == len(matches.source)
    torch.testing.assert_close(blocks.source[blocks.valid], matches.source.long())
    pair = torch.stack((blocks.view_i, blocks.view_j), 1)
    per_pair = [int(blocks.valid[(pair == p).all(1)].sum()) for p in matches.pairs]
    assert per_pair == matches.counts.tolist()


def test_costs_vanish_at_the_truth_and_do_not_depend_on_the_blocking() -> None:
    depth, cameras = plane_scene()
    matches = grid_matches(depth, cameras)
    at_truth = data_costs(depth.log(), cameras, blocks_of(matches), CFG)
    assert max(at_truth[0], at_truth[1]) / len(matches.source) < 1e-3
    off = depth.log() + 0.03
    small = data_costs(off, cameras, blocks_of(matches, 64), CFG)
    large = data_costs(off, cameras, blocks_of(matches, 2048), CFG)
    torch.testing.assert_close(small[0], large[0])
    torch.testing.assert_close(small[1], large[1])


def test_stage1_recovers_corrupted_poses_and_view_scales() -> None:
    depth, cameras = plane_scene()
    matches = grid_matches(depth, cameras)
    twist = torch.zeros(3, 6, dtype=torch.float64)
    twist[1] = torch.tensor([0.01, -0.01, 0.005, 0.03, -0.02, 0.02])
    wrong = cameras._replace(world_to_cam=se3_exp(twist) @ cameras.world_to_cam)
    factors = torch.tensor([0.0, 0.05, -0.04], dtype=torch.float64).exp()
    data = scene_problem(depth * factors[:, None, None], wrong, matches)
    wide = dataclasses.replace(CFG, sigma_pose=1e3, sigma_scale=1e3, stage1_iters=200)
    state, records = stage1(data, wide)
    before, after = agreement(initial(data), data), agreement(state, data)
    assert after["reproj_median_px"] < 0.1 * before["reproj_median_px"]
    assert after["depth_median_pct"] < 0.2 * before["depth_median_pct"]
    assert state.delta.abs().max() == 0
    torch.testing.assert_close(
        state.scale - state.scale[0], -factors.log(), rtol=0, atol=2e-3
    )
    held, _ = stage1(data, CFG)
    assert held.scale.abs().sum() < state.scale.abs().sum()
    assert records[0]["values"][-1] < records[0]["values"][0]


def test_stage2_recovers_a_smooth_depth_error() -> None:
    depth, cameras = plane_scene()
    matches = grid_matches(depth, cameras)
    x = torch.linspace(0, torch.pi, W, dtype=torch.float64)
    bumped = depth.clone()
    bumped[1] *= (0.04 * x.sin()).exp()
    data = scene_problem(bumped, cameras, matches)
    cfg = dataclasses.replace(CFG, sigma_prior=1.0, cycles=1, depth_iters=100)
    state, _ = stage2(initial(data), data, cfg)
    error = (log_depth(state, data) - depth.log()).abs()
    assert error[1].mean() < 0.3 * (data.start - depth.log()).abs()[1].mean()


def test_a_wild_step_is_rejected_and_flat_residuals_are_smooth() -> None:
    depth, cameras = plane_scene()
    data = scene_problem(depth, cameras, grid_matches(depth, cameras))
    zero = initial(data)
    wild = State(zero.delta + 3.0, zero.scale, zero.xi, zero.log_f)
    assert backward_energy(wild, data, CFG) is None
    assert float(smooth_cost(zero.delta + 0.7, data, CFG)) == pytest.approx(0.0)


def test_se3_exp_is_rigid_and_inverts() -> None:
    xi = torch.randn(4, 6, dtype=torch.float64, generator=torch.manual_seed(0))
    pose = se3_exp(xi)
    rot = pose[:, :3, :3]
    eye = torch.eye(3, dtype=torch.float64).expand(4, 3, 3)
    torch.testing.assert_close(rot @ rot.mT, eye)
    torch.testing.assert_close(
        pose @ se3_exp(-xi), torch.eye(4).double().expand(4, 4, 4)
    )


def test_sample_is_each_views_own_bilinear_sample() -> None:
    rng = torch.manual_seed(0)
    maps = torch.rand(5, H, W, dtype=torch.float64, generator=rng)
    view = torch.randint(0, 5, (200,), generator=rng)
    u = torch.rand(200, 2, dtype=torch.float64, generator=rng) * 2.2 - 1.1
    own = [
        F.grid_sample(
            maps[v][None, None],
            u[n][None, None, None],
            padding_mode="border",
            align_corners=False,
        )[0, 0, 0, 0]
        for n, v in enumerate(view)
    ]
    torch.testing.assert_close(sample(maps, view, u), torch.stack(own))


def test_covisible_pairs_of_overlapping_views() -> None:
    depth, cameras = plane_scene()
    overlap = covisibility(depth, cameras, 0.1)
    assert covisible_pairs(overlap, 0.1) == [(0, 1), (0, 2), (1, 2)]
    assert covisible_pairs(overlap, 1.01) == []


def test_precision_clamp_matches_eigh() -> None:
    matrices = torch.tensor([[[100.0, 0.0], [0.0, 0.01]], [[2.0, 0.5], [0.5, 1.0]]])
    out = clamped(matrices, 0.1, 10.0)
    torch.testing.assert_close(out[0], torch.diag(torch.tensor([10.0, 0.1])))
    torch.testing.assert_close(out[1], matrices[1])
    rng = torch.manual_seed(0)
    root = torch.randn(100, 2, 2, dtype=torch.float64, generator=rng) * 3
    wide = root @ root.mT
    values, vectors = torch.linalg.eigh(wide)
    by_eigh = (vectors * values.clamp(0.1, 10)[:, None]) @ vectors.mT
    torch.testing.assert_close(clamped(wide, 0.1, 10.0), by_eigh)
    same = 20 * torch.eye(2)[None]
    torch.testing.assert_close(clamped(same, 0.1, 10.0), 10 * torch.eye(2)[None])


def test_match_filter_passes_a_cycle_and_rejects_a_broken_one() -> None:
    grid = normalized_grid(8, 8, torch.device("cpu"))
    overlap = torch.ones(8, 8, 1)
    args = {"overlap_min": 0.5, "cycle_px": 1.5}
    assert passes(grid, grid, grid, overlap, overlap, (80, 80), **args).all()
    shifted = grid + torch.tensor([0.1, 0.0])  # 4 px of an 80 px image
    assert not passes(grid, grid, shifted, overlap, overlap, (80, 80), **args).any()
    assert not passes(grid, grid, grid, overlap, 0 * overlap, (80, 80), **args).any()


def test_charbonnier_smooth_cost() -> None:
    depth, cameras = plane_scene()
    data = scene_problem(depth, cameras, grid_matches(depth, cameras))
    eps, sigma = 0.002, 0.005
    cfg = dataclasses.replace(
        CFG, smooth_kind="charbonnier", smooth_eps=eps, sigma_smooth=sigma
    )
    zero = initial(data)
    assert float(smooth_cost(zero.delta + 0.7, data, cfg)) == pytest.approx(0.0)

    # Small step |d| << eps matches d^2 / (2 * eps * sigma) per active edge
    delta_small = torch.zeros_like(zero.delta)
    delta_small[0, 0, 1] = 1e-5
    # edge (0,0)-(0,1) and (0,1)-(0,2) and (0,1)-(1,1): 3 edges with weight 1
    expected_small = 3 * (1e-5) ** 2 / (2 * eps * sigma)
    assert float(smooth_cost(delta_small, data, cfg)) == pytest.approx(
        expected_small, rel=1e-3
    )

    # Large step |d| >> eps has gradient magnitude ~ 1 / sigma per edge
    mask = torch.zeros_like(zero.delta)
    mask[:, :, 1:] = 1.0
    delta_step = (mask * 0.5).requires_grad_()
    smooth_cost(delta_step, data, cfg).backward()
    # Column 1 has vertical-neighbor diff=0 and horizontal diff=+0.5 on left, 0 on right
    assert float(delta_step.grad[0, 0, 1]) == pytest.approx(1.0 / sigma, rel=1e-2)


def test_opt_focal_recovers_corrupted_focal() -> None:
    depth, cameras = plane_scene()
    matches = grid_matches(depth, cameras)
    wrong_k = cameras.k.clone()
    wrong_k[:, 0, 0] *= 1.05
    wrong_k[:, 1, 1] *= 1.05
    wrong_cams = cameras._replace(k=wrong_k)
    data = scene_problem(depth, wrong_cams, matches)
    cfg = dataclasses.replace(
        CFG,
        opt_focal=True,
        sigma_focal=10.0,
        sigma_pose=1e3,
        sigma_scale=1e3,
        stage1_iters=80,
    )
    before = agreement(initial(data), data)
    state, _ = stage1(data, cfg)
    after = agreement(state, data)
    recovered_k = posed(state, data).k
    torch.testing.assert_close(
        recovered_k[:, 0, 0], cameras.k[:, 0, 0], rtol=1e-2, atol=0
    )
    torch.testing.assert_close(
        recovered_k[:, 0, 2], cameras.k[:, 0, 2], rtol=0, atol=1e-6
    )
    assert after["reproj_median_px"] < 0.2 * before["reproj_median_px"]


def test_prune_matches_max_neighbors() -> None:
    overlap = torch.tensor(
        [
            [0.0, 0.9, 0.8, 0.2, 0.1],
            [0.9, 0.0, 0.7, 0.1, 0.1],
            [0.8, 0.7, 0.0, 0.6, 0.1],
            [0.2, 0.1, 0.6, 0.0, 0.9],
            [0.1, 0.1, 0.1, 0.9, 0.0],
        ]
    )
    pairs = torch.tensor(
        [(i, j) for i in range(5) for j in range(5) if i != j], dtype=torch.int64
    )
    counts = torch.full((len(pairs),), 3, dtype=torch.int64)
    m = int(counts.sum())
    synth = GridMatches(
        pairs,
        counts,
        torch.arange(m, dtype=torch.int32),
        torch.zeros(m, 2),
        torch.ones(m, 3),
    )
    pruned = prune_matches(synth, overlap, max_neighbors=1)
    # Top-1 per view keeps undirected {0,1}, {0,2}, {3,4} = 6 directed pairs
    kept = {(int(a), int(b)) for a, b in pruned.pairs.tolist()}
    assert kept == {(0, 1), (1, 0), (0, 2), (2, 0), (3, 4), (4, 3)}
    assert len(pruned.source) == 6 * 3
    assert prune_matches(synth, overlap, max_neighbors=0) is synth


def test_leanness_switches() -> None:
    depth, cameras = plane_scene()
    matches = grid_matches(depth, cameras)
    data = scene_problem(depth, cameras, matches)
    zero = initial(data)
    d = zero.delta + 0.1
    assert float(prior_cost(d, data, dataclasses.replace(CFG, use_prior=False))) == 0.0
    off = depth.log() + 0.05
    _, depth_off, _ = data_costs(
        off, cameras, blocks_of(matches), dataclasses.replace(CFG, use_depth=False)
    )
    assert float(depth_off) == 0.0
    iso_reproj, _, _ = data_costs(
        off, cameras, blocks_of(matches), dataclasses.replace(CFG, use_precision=False)
    )
    default_reproj, _, _ = data_costs(off, cameras, blocks_of(matches), CFG)
    torch.testing.assert_close(iso_reproj, default_reproj)
    st = State(zero.delta, zero.scale + 0.1, zero.xi + 0.1, zero.log_f)
    hw = gauge_cost(st, CFG)
    no_hw = gauge_cost(st, dataclasses.replace(CFG, gauge_scale=False))
    torch.testing.assert_close(hw, no_hw * (H * W))
    grads = term_gradients(
        st, data, dataclasses.replace(CFG, use_prior=False, use_depth=False)
    )
    assert grads["prior"] == 0.0 and grads["depth"] == 0.0
