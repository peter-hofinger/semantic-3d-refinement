"""Ramps at silhouettes go, an oblique floor stays, normals smooth but keep an edge."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional

from src.panoptic_surface import Settings
from src.reconstruction.visible_points import (
    LUMA,
    averaged,
    correlation,
    facing_normals,
    footprint,
    visible_points,
)
from src.refinement.cameras import Cameras, lift, project

HEIGHT, WIDTH, VIEWS = 120, 160, 5
FOCAL = 150.0
FLOOR, WALL, BOARD = 0.45, 2.0, 1.0  # m: below the cameras, ahead of them, the board
HALF = (0.18, 0.22)  # m: half the board's width and height
CFG = Settings.load().points


def rig() -> Cameras:
    """Five cameras side by side, looking ahead."""
    k = torch.tensor(
        [[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1]]
    ).double()
    centre = torch.zeros(VIEWS, 3).double()
    centre[:, 0] = torch.linspace(-0.3, 0.3, VIEWS)
    turn = torch.eye(3).double().repeat(VIEWS, 1, 1)
    return Cameras.from_centres(k.repeat(VIEWS, 1, 1), turn, centre)


def texture(at: torch.Tensor) -> torch.Tensor:
    """Smooth random gray of points (..., 3), rich at every pixel scale used here."""
    generator = torch.Generator().manual_seed(1)
    wave = 50 * torch.randn(24, 3, generator=generator).double()
    phase = 6.3 * torch.rand(24, generator=generator).double()
    return (0.5 + 0.09 * torch.sin(at @ wave.T + phase).sum(-1)).clamp(0, 1)


@pytest.fixture(scope="module")
def room() -> dict[str, torch.Tensor | Cameras]:
    """A board before a textured wall, on a floor seen at up to 80 degrees."""
    cameras = rig()
    ones = torch.ones(VIEWS, HEIGHT, WIDTH).double()
    _, centre = cameras.rotation_centre()
    start = centre[:, None, None]
    ray = lift(ones, cameras) - start
    floor = torch.where(ray[..., 1] > 1e-6, FLOOR / ray[..., 1].clamp_min(1e-6), 1e9)
    back = torch.minimum(floor, torch.full_like(floor, WALL))
    on = start + BOARD * ray
    board = (on[..., 0].abs() < HALF[0]) & (on[..., 1].abs() < HALF[1])
    depth = torch.where(board, BOARD, back)
    gray = texture(start + depth[..., None] * ray)
    return {
        "cameras": cameras, "depth": depth, "board": board,
        "floor": ~board & (floor < WALL),
        "images": gray[..., None].expand(-1, -1, -1, 3),
    }  # fmt: skip


def with_ramp(room: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The depth with silhouettes blurred over 3 px behind the board, and where."""
    depth, board = room["depth"].clone(), room["board"]
    ring, mask = board[:, None].float(), torch.zeros_like(board)
    for share in (0.25, 0.5, 0.75):
        wider = functional.max_pool2d(ring, 3, 1, 1)
        new = (wider > ring)[:, 0]
        depth[new] = (1 - share) * BOARD + share * depth[new]
        mask |= new
        ring = wider
    return depth, mask


def test_ramps_go_and_the_oblique_floor_stays(room: dict) -> None:
    depth, ramp = with_ramp(room)
    keep, normals = visible_points(room["images"], depth, room["cameras"], CFG)
    off = ramp & ((depth - room["depth"]).abs() > 0.03)
    assert off.sum() > 1000
    assert keep[off].double().mean() < 0.05
    near = functional.max_pool2d((ramp | room["board"])[:, None].float(), 5, 1, 2)
    smooth = room["floor"] & ~near[:, 0].bool()
    assert keep[smooth].double().mean() > 0.99
    torch.testing.assert_close(normals.norm(dim=-1), torch.ones_like(depth))
    assert (normals[smooth][:, 1] < -0.99).double().mean() > 0.99


def test_conflicts_alone_find_what_no_depth_step_betrays(room: dict) -> None:
    """Ramps go where enough other views saw past them, if no image may excuse them."""
    depth, ramp = with_ramp(room)
    cfg = replace(CFG, jump=1e9, company=0, passes=0, support=2.0)
    left, _ = visible_points(room["images"], depth, room["cameras"], cfg)
    past = torch.zeros_like(depth)
    points = lift(depth, room["cameras"])
    for view in range(VIEWS):
        at, z = project(points, room["cameras"], view)
        u, v = at.round().long().unbind(-1)
        inside = (u >= 1) & (u < WIDTH - 1) & (v >= 1) & (v < HEIGHT - 1)
        near = -functional.max_pool2d(-depth[view][None, None], 3, 1, 1)[0, 0]
        behind = near[v.clamp(0, HEIGHT - 1), u.clamp(0, WIDTH - 1)]
        past += inside & (z < behind - 0.06)
    off = ramp & (past >= cfg.conflicts)
    assert off.sum() > 500
    assert left[off].double().mean() < 0.05
    assert left[room["floor"] & ~ramp].double().mean() > 0.99


def test_the_images_excuse_a_true_point_and_not_a_floating_one(room: dict) -> None:
    """Correlation is near 1 on the surface and low half a metre before it."""
    cameras, depth = room["cameras"], room["depth"]
    gray = room["images"] @ room["images"].new_tensor(LUMA)
    points = lift(depth, cameras)
    normals, _ = facing_normals(depth, cameras, 2, 0.05)
    v, u = torch.meshgrid(
        torch.arange(12, 40, 3), torch.arange(12, 50, 3), indexing="ij"
    )
    pixel = torch.stack((u.flatten(), v.flatten()), -1)
    at, n = (x[1, pixel[:, 1], pixel[:, 0]] for x in (points, normals))
    good = correlation(gray, cameras, 1, 2, pixel, (at, n), 3)
    _, centre = cameras.rotation_centre()
    before = centre[1] + 0.85 * (at - centre[1])
    bad = correlation(gray, cameras, 1, 2, pixel, (before, n), 3)
    assert good.isfinite().double().mean() > 0.9
    assert good.nanmedian() > 0.95
    assert bad.nanmedian() < 0.5
    flat = correlation(torch.full_like(gray, 0.5), cameras, 1, 2, pixel, (at, n), 3)
    assert flat.isnan().all()


def test_averaging_shrinks_noise_and_mixes_nothing_across_an_edge(room: dict) -> None:
    """Noisy fits settle; the true normals of floor and wall come back unchanged."""
    cameras, exact = room["cameras"], room["depth"]
    noise = torch.randn(exact.shape, generator=torch.Generator().manual_seed(0))
    depth = exact * (1 + 0.0005 * noise.double())
    before, cosine = facing_normals(depth, cameras, CFG.window, CFG.jump)
    floor, wall = room["floor"], ~room["floor"] & ~room["board"]
    true = torch.zeros_like(before)
    true[floor, 1] = true[~floor, 2] = -1
    points, after, still = lift(depth, cameras), before, true
    cell = footprint(depth, cameras)
    for _ in range(CFG.passes):
        after, still = (
            averaged(points, n, cosine, depth, cameras, cell, CFG)
            for n in (after, still)
        )
    torch.testing.assert_close(still, true)
    for mask in (floor, wall):
        was, now = (
            torch.arccos((n * true).sum(-1)[mask].clamp(-1, 1)).median()
            for n in (before, after)
        )
        assert now < 0.5 * was
