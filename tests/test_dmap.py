"""DMap's solver and fusion against known answers on a synthetic room corner."""

import dataclasses
from pathlib import Path

import torch
import yaml

from src.refinement import dmap
from src.refinement.cameras import se3_exp

H, W = 48, 64
raw = yaml.safe_load(Path("configs/dmap.yaml").read_text())["dmap"]
CFG = dataclasses.replace(dmap.DMapConfig(**raw), edges=3, stride=2, rescue_steps=24)


def rig(intr: tuple = (60.0, 31.5, 23.5, 0.0)) -> dmap.Rig:
    """Four cameras side by side, slightly turned, in front of a corner."""
    twists = torch.zeros(4, 6, dtype=torch.float64)
    twists[:, 1] = torch.tensor([0.0, 0.04, -0.04, 0.02])
    twists[:, 3] = torch.tensor([0.0, 0.3, -0.3, 0.1])
    twists[:, 4] = torch.tensor([0.0, 0.05, 0.02, -0.2])
    return dmap.Rig(torch.tensor(intr, dtype=torch.float64), se3_exp(twists))


def corner(truth: dmap.Rig) -> torch.Tensor:
    """Z-depth of the planes z = 4 - 0.5 x and y = 1.2, whichever is nearer."""
    ray = dmap.rays(dmap.pixel_grid(H, W, truth.intr), truth.intr)
    depths = []
    for pose in truth.poses:
        rotation, shift = pose[:3, :3], pose[:3, 3]
        centre, along = -rotation.T @ shift, ray @ rotation
        hits = []
        for normal, offset in (([0.5, 0.0, 1.0], 4.0), ([0.0, 1.0, 0.0], 1.2)):
            n = torch.tensor(normal, dtype=torch.float64)
            t = (offset - n @ centre) / (along @ n)
            hits.append(torch.where(t > 0, t, torch.inf))
        depths.append(torch.minimum(*hits))
    return torch.stack(depths)


def oracle(truth: dmap.Rig, depth: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Exact matches of every directed pair; W = 1 where the target is inside."""
    world = dmap.world_points(truth, depth)
    pairs = torch.tensor([(i, j) for i in range(4) for j in range(4) if i != j])
    target = torch.zeros(len(pairs), H, W, 2, dtype=torch.float64)
    weight = torch.zeros(len(pairs), H, W, dtype=torch.float64)
    for n, (i, j) in enumerate(pairs.tolist()):
        cam = world[i] @ truth.poses[j, :3, :3].T + truth.poses[j, :3, 3]
        target[n] = dmap.project(cam, truth.intr)
        inside = (target[n] >= 0) & (target[n] <= torch.tensor([W - 1, H - 1]))
        weight[n] = inside.all(-1).double()
    return pairs, target, weight


def test_jacobians_match_finite_differences() -> None:
    truth = rig((60.0, 31.5, 23.5, 0.05))
    source = torch.tensor([[3.0, 4.0], [50.0, 40.0], [20.0, 10.0]], dtype=torch.float64)
    log_depth = torch.tensor([1.2, 1.4, 1.0], dtype=torch.float64)
    observed = torch.zeros(3, 2, 2, dtype=torch.float64)
    targets = torch.tensor([1, 2])

    def r(rig_: dmap.Rig, depth: torch.Tensor) -> torch.Tensor:
        return dmap.residuals(rig_, 0, targets, source, depth, observed)[0]

    jac = dmap.residuals(truth, 0, targets, source, log_depth, observed)[1]
    h = 1e-6
    numeric = (r(truth, log_depth + h) - r(truth, log_depth - h)) / (2 * h)
    torch.testing.assert_close(jac["depth"], numeric, atol=1e-5, rtol=1e-5)
    for n in range(4):
        step = torch.zeros(4, dtype=torch.float64)
        step[n] = h
        plus, minus = (
            dmap.Rig(truth.intr + sign * step, truth.poses) for sign in (1, -1)
        )
        numeric = (r(plus, log_depth) - r(minus, log_depth)) / (2 * h)
        torch.testing.assert_close(jac["intr"][..., n], numeric, atol=1e-4, rtol=1e-4)
    for name, view, edge in (("own", 0, None), ("other", 2, 1)):
        for n in range(6):
            sides = []
            for sign in (1, -1):
                twist = torch.zeros(4, 6, dtype=torch.float64)
                twist[view, n] = sign * h
                moved = dmap.Rig(truth.intr, se3_exp(twist) @ truth.poses)
                sides.append(r(moved, log_depth))
            numeric = (sides[0] - sides[1]) / (2 * h)
            if edge is None:
                torch.testing.assert_close(
                    jac[name][..., n], numeric, atol=1e-4, rtol=1e-4
                )
            else:
                torch.testing.assert_close(
                    jac[name][:, edge, :, n], numeric[:, edge], atol=1e-4, rtol=1e-4
                )


def test_pose_and_dense_ba_recover_corrupted_cameras_and_depth() -> None:
    truth = rig()
    depth = corner(truth)
    pairs, target, weight = oracle(truth, depth)
    generator = torch.Generator().manual_seed(0)
    twist = 0.02 * torch.randn(4, 6, generator=generator, dtype=torch.float64)
    twist[0] = 0
    start = dmap.Rig(
        truth.intr * torch.tensor([1.05, 1.0, 1.0, 1.0]), se3_exp(twist) @ truth.poses
    )
    noisy = depth * (1 + 0.03 * torch.randn_like(depth))
    data = dmap.Data(
        dmap.Matches(pairs, target, weight), noisy.log(), torch.ones_like(depth), 2
    )
    found, scale, _ = dmap.pose_ba(start, data, CFG)
    dense = dmap.dense_ba(found, data, scale, CFG)
    # monocular gauge: compare depths up to one factor
    ratio = dense.log_depth.exp() / depth
    seen = dense.weights > 0
    assert (ratio[seen] / ratio[seen].median() - 1).abs().median() < 1e-3
    assert abs(float(found.intr[0] / truth.intr[0]) - 1) < 5e-3


def test_fusion_keeps_exact_depths_and_repairs_a_wrong_patch() -> None:
    truth = rig()
    depth = corner(truth)
    near = dmap.candidate_views(truth, depth, CFG)
    sigma = torch.full_like(depth, 0.01)
    fused, _, _ = dmap.fuse(truth, depth.log(), sigma, near, CFG)
    assert (fused - depth.log()).abs().median() < 1e-3

    wrong = depth.log()
    wrong[0, 10:20, 20:30] += 0.15
    sigma[0, 10:20, 20:30] = 0.05
    fused, _, _ = dmap.fuse(truth, wrong, sigma, near, CFG)
    error = (fused - depth.log())[0, 10:20, 20:30].abs()
    assert error.median() < 0.01
