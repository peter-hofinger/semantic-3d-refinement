"""E102ae's joint solver on a synthetic scene whose cameras and depth are known."""

import itertools
from dataclasses import replace
from pathlib import Path

import pytest
import torch

if not Path("data/third_party/resdba/resdba").is_dir():
    pytest.skip("needs the ResDBA clone", allow_module_level=True)

from experiments.scripts.e102ae_joint_map import Joint, JointConfig, minimize, solve

from resdba.cameras import Cameras, lift, pixel_grid, project, se3_exp  # isort: skip
from resdba.matches import Matches  # isort: skip

VIEWS, SIDE = 3, 32


def scene() -> tuple[torch.Tensor, Cameras, torch.Tensor, Matches]:
    """Images, cameras, depth and exact matches of a wavy wall."""
    k = torch.tensor([[40.0, 0, 15.5], [0, 40.0, 15.5], [0, 0, 1]]).expand(VIEWS, 3, 3)
    twists = torch.zeros(VIEWS, 6, dtype=torch.double)
    twists[1, 3], twists[2, 4], twists[2, 1] = 0.3, 0.3, 0.05
    pose = se3_exp(twists)
    grid = pixel_grid(SIDE, SIDE, torch.zeros(1))
    depth = (
        2 + 0.3 * torch.sin(grid[..., 0] / 5) * torch.cos(grid[..., 1] / 6)
    ).float()
    depth = depth.expand(VIEWS, SIDE, SIDE).contiguous()
    parts = []
    for i in range(VIEWS):
        for j in set(range(VIEWS)) - {i}:
            uv = grid.reshape(-1, 2)
            point = lift(
                k[i].expand(len(uv), 3, 3), depth[i].flatten(), uv.float()
            ).double()
            relative = pose[j] @ torch.linalg.inv(pose[i])
            seen = project(k[j].double(), point @ relative[:3, :3].T + relative[:3, 3])
            ok = ((seen >= 0) & (seen <= SIDE - 1)).all(-1)
            n = int(ok.sum())
            parts.append(
                (torch.full((n,), i), torch.full((n,), j), uv[ok].long(), seen[ok])
            )
    columns = [torch.cat(p) for p in zip(*parts, strict=True)]
    precision = torch.tensor([4.0, 0.0, 4.0]).expand(len(columns[0]), 3).clone()
    images = torch.rand(
        VIEWS, SIDE, SIDE, 3, generator=torch.Generator().manual_seed(0)
    )
    return images, Cameras(k.contiguous(), pose), depth, Matches(*columns, precision)


def shaken(cameras: Cameras, size: float) -> Cameras:
    """Cameras moved by seeded twists, the first one kept."""
    twists = (
        size
        * torch.randn(VIEWS, 6, generator=torch.Generator().manual_seed(1)).double()
    )
    twists[0] = 0
    return replace(cameras, world_to_cam=se3_exp(twists) @ cameras.world_to_cam)


def test_exact_matches_recover_the_cameras() -> None:
    """With the true depth and exact matches, perturbed cameras return to the truth."""
    images, truth, depth, matches = scene()
    start = shaken(truth, 0.01)
    found, refined, costs = solve(images, start, depth, matches, JointConfig())
    before = (start.world_to_cam - truth.world_to_cam).abs().max()
    after = (found.world_to_cam - truth.world_to_cam).abs().max()
    assert after < 0.05 * before
    assert (refined / depth).log().abs().median() < 0.002
    assert all(b < a for a, b in itertools.pairwise(costs))


def test_a_step_is_the_energys_descent_direction() -> None:
    """The directional derivative of E along a Gauss-Newton step is negative."""
    images, truth, depth, matches = scene()
    start = shaken(truth, 0.01)
    problem = Joint.build(
        images, start, 1.02 * depth, matches, JointConfig(sigma_pose=0.1)
    )
    pose, zero = start.world_to_cam, torch.zeros_like(problem.start)
    shift, change = problem.step(pose, zero, move=True, cg=50)
    moved = problem.energy(se3_exp(1e-3 * shift) @ pose, 1e-3 * change)
    assert moved < problem.energy(pose, zero)


def test_drift_is_the_first_order_twist() -> None:
    """`drift` reads back a small twist to second order."""
    images, truth, depth, matches = scene()
    problem = Joint.build(images, truth, depth, matches, JointConfig())
    twists = 1e-3 * torch.ones(VIEWS, 6, dtype=torch.double)
    drift = problem.drift(se3_exp(twists) @ truth.world_to_cam)
    assert (drift - twists).abs().max() < 1e-5


def test_the_prior_holds_a_camera_that_one_wrong_pair_pulls() -> None:
    """A view linked by wrong matches alone stays put with the prior, not without."""
    images, truth, depth, m = scene()
    linked = (m.view_i != VIEWS - 1) & (m.view_j != VIEWS - 1)
    bridge = ((m.view_i == VIEWS - 1) & (m.view_j == 0)).nonzero()[:60, 0]
    keep = torch.cat((linked.nonzero()[:, 0], bridge))
    kept = Matches(
        *(
            getattr(m, f)[keep]
            for f in ("view_i", "view_j", "uv_i", "uv_j", "precision")
        )
    )
    target = kept.uv_j.clone()
    target[-60:] += 5
    kept = replace(kept, uv_j=target)
    gaps = []
    for sigma in (float("inf"), 0.003):
        found = solve(images, truth, depth, kept, JointConfig(sigma_pose=sigma))[0]
        gaps.append(
            float((found.world_to_cam[-1] - truth.world_to_cam[-1]).abs().max())
        )
    assert gaps[1] < 0.5 * gaps[0]


def test_fixed_cameras_do_not_move() -> None:
    """Without `move` only the depth changes."""
    images, truth, depth, matches = scene()
    problem = Joint.build(images, truth, 1.02 * depth, matches, JointConfig())
    pose, delta, _ = minimize(
        problem,
        truth.world_to_cam,
        torch.zeros_like(depth),
        3,
        20,
        move=False,
        tol=1e-6,
    )
    assert torch.equal(pose, truth.world_to_cam)
    assert delta.abs().max() > 0


def test_the_full_step_solves_the_linear_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`whole` agrees with a direct solve of the assembled dense system."""
    images, truth, depth, matches = scene()
    images = torch.ones_like(images)
    cfg = JointConfig(sigma_pose=0.1)
    problem = Joint.build(images, shaken(truth, 0.01), 1.02 * depth, matches, cfg)
    given, inner = [], Joint.whole

    def spied(self: Joint, *args: object) -> tuple[torch.Tensor, torch.Tensor]:
        given.extend(args)
        return inner(self, *args)

    monkeypatch.setattr(Joint, "whole", spied)
    zero = torch.zeros_like(depth)
    x, z = problem.step(problem.home, zero, move=True, cg=2000, full=True)
    direct, force, coupled, _, gradient, hessian, _ = given
    n, size = depth.numel(), SIDE * SIDE
    stiff = torch.stack(
        [problem.smooth.apply(e.view_as(depth)).flatten() for e in torch.eye(n)]
    )
    cross = torch.cat([c.T for c in coupled], 1).double()
    assert cross.shape == (6 * VIEWS, VIEWS * size)
    dense = torch.cat(
        (
            torch.cat((direct, cross), 1),
            torch.cat((cross.T, (stiff + torch.diag(hessian)).double()), 1),
        )
    )[6:, 6:]
    right = -torch.cat((force, gradient.double()))[6:]
    exact = torch.linalg.solve(dense, right)
    both = torch.cat((x.flatten(), z.flatten().double()))[6:]
    gap = both - exact
    assert gap @ dense @ gap < 1e-4 * (exact @ dense @ exact)
