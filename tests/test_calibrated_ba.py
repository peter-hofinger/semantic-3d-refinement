"""E158a: cameras that agree with the matches stay, the others return to the truth."""

import math
import sys
from pathlib import Path

import pytest
import torch

RELEASE = Path("data/third_party/resdba_release").resolve()
if not RELEASE.is_dir():
    pytest.skip(f"clone ResDBA into {RELEASE} (README)", allow_module_level=True)


def forget_resdba() -> None:
    """Free the name: E102's clone is another package `resdba`, which its tests load."""
    for name in [n for n in sys.modules if n.split(".")[0] == "resdba"]:
        del sys.modules[name]


forget_resdba()
sys.path.insert(0, str(RELEASE))

from resdba.cameras import (  # noqa: E402 - the release goes on the path first
    Cameras,
    invert_se3,
    lift,
    pixel_grid,
    project,
    se3_exp,
)
from resdba.config import ResDBAConfig  # noqa: E402 - as above
from resdba.matches import Matches  # noqa: E402 - as above

from src.refinement.calibrated_ba import (  # noqa: E402 - as above
    Anchors,
    PerView,
    excess_variance,
    refine,
    whitened,
)

sys.path.remove(str(RELEASE))
forget_resdba()

VIEWS, HEIGHT, WIDTH, FOCAL = 5, 48, 64, 58.0
HALF = torch.tensor([2.5, 1.5, 3.0], dtype=torch.double)  # the box room's half sides
PRECISION = 4.0  # half a pixel of noise per axis
# The release's edge snap rewrites even exact depth on this coarse grid, where a slanted
# wall changes by more than its 5 % ramp threshold within 3 pixels; `keep_edges` leaves
# it out of the calibrated views, so these tests see the anchors alone.
OWN = {"per_rig": False, "gate_snap": False, "keep_edges": True}  # a prior per camera
ARMS = [Anchors(depth=False, **OWN), Anchors(**OWN)]


def inside_box(pose: torch.Tensor, k: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Exact z-depth of the box room's walls along the rays through pixels (N, 2)."""
    back = invert_se3(pose)
    rays = lift(k, torch.ones_like(uv[:, 0]), uv) @ back[:3, :3].mT
    walls = (torch.sign(rays) * HALF - back[:3, 3]) / rays
    return walls.amin(-1)


@pytest.fixture(scope="module")
def room() -> tuple[Cameras, torch.Tensor, Matches]:
    """Cameras in a box, where every point in view is visible, with exact matches."""
    k = torch.tensor(
        [[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1]],
        dtype=torch.double,
    )
    poses = []
    for view in range(VIEWS):
        turn = torch.tensor([0.05 * (view % 2), 0.12 * (view - 2), 0, 0, 0, 0.0])
        back = invert_se3(se3_exp(turn.double()))
        back[:3, 3] = torch.tensor([0.35 * (view - 2), 0.1 * (view % 2), -1.5])
        poses.append(invert_se3(back))
    cameras = Cameras(k.repeat(VIEWS, 1, 1), torch.stack(poses))
    uv = pixel_grid(HEIGHT, WIDTH, k).reshape(-1, 2)
    depth = torch.stack([inside_box(p, k, uv) for p in poses])
    at = uv[(uv % 2 == 0).all(-1)]
    parts = []
    for i in range(VIEWS):
        z = inside_box(poses[i], k, at)
        world = (lift(k, z, at) - poses[i][:3, 3]) @ poses[i][:3, :3]
        for j in set(range(VIEWS)) - {i}:
            seen = world @ poses[j][:3, :3].mT + poses[j][:3, 3]
            target = project(k, seen)
            keep = (seen[:, 2] > 0.1) & (target >= 0).all(-1)
            keep &= (target <= target.new_tensor([WIDTH - 1, HEIGHT - 1])).all(-1)
            n = int(keep.sum())
            parts.append(
                (
                    torch.full((n,), i),
                    torch.full((n,), j),
                    at[keep].long(),
                    target[keep],
                    target.new_tensor([PRECISION, 0, PRECISION]).repeat(n, 1),
                )
            )
    matches = Matches(*(torch.cat(c) for c in zip(*parts, strict=True)))
    return cameras, depth.reshape(VIEWS, HEIGHT, WIDTH), matches


def moved(cameras: Cameras, view: int, degrees: float, shift: float) -> Cameras:
    twist = torch.zeros(VIEWS, 6, dtype=torch.double)
    twist[view, 1], twist[view, 3] = math.radians(degrees), shift
    return Cameras(cameras.k, se3_exp(twist) @ cameras.world_to_cam)


def pose_error(got: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Rotation angle (rad) plus translation distance per view."""
    gap = got.double() @ invert_se3(true)
    cos = (gap.diagonal(dim1=1, dim2=2)[:, :3].sum(-1) - 1) / 2
    return cos.clamp(-1, 1).arccos() + gap[:, :3, 3].norm(dim=-1)


def solved(room: tuple, start: Cameras, anchors: Anchors) -> tuple:
    cameras, depth, matches = room
    images = torch.full((*depth.shape, 3), 0.5, dtype=torch.double)
    cfg = ResDBAConfig(grid=8, stride=4)
    out = refine(
        images, depth, start.k, start.world_to_cam, matches, depth, anchors, cfg
    )
    return out, pose_error(out.world_to_cam, cameras.world_to_cam)


def test_noise_at_the_predicted_precision_is_no_excess(room: tuple) -> None:
    cameras, depth, matches = room
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(matches.uv_j.shape, generator=generator, dtype=torch.double)
    noisy = Matches(
        matches.view_i,
        matches.view_j,
        matches.uv_i,
        matches.uv_j + noise / PRECISION**0.5,
        matches.precision,
    )
    s = whitened(cameras, depth, noisy)
    assert s.mean() == pytest.approx(2, abs=0.05)
    assert excess_variance(s, noisy, VIEWS, 2 * math.log(2)).max() < 0.1


@pytest.mark.parametrize("anchors", ARMS)
def test_exact_cameras_lock(room: tuple, anchors: Anchors) -> None:
    out, error = solved(room, room[0], anchors)
    assert (out.excess == 0).all()
    assert error.max() < 1e-5
    assert (out.depth / room[1] - 1).abs().median() < 1e-4


@pytest.mark.parametrize("anchors", ARMS)
def test_a_perturbed_camera_relaxes_and_returns(room: tuple, anchors: Anchors) -> None:
    start = moved(room[0], 2, degrees=2.0, shift=0.05)
    before = pose_error(start.world_to_cam, room[0].world_to_cam)
    out, after = solved(room, start, anchors)
    others = [0, 1, 3, 4]
    assert out.excess[2] > 5 * out.excess[others].max().clamp_min(1)
    assert after[2] < 0.05 * before[2]
    assert after[others].max() < 0.05 * before[2]


def test_a_fixed_tight_prior_does_not_return(room: tuple) -> None:
    """Without the excess (gain near 0) the same tight prior holds the wrong pose."""
    start = moved(room[0], 2, degrees=2.0, shift=0.05)
    _, calibrated = solved(room, start, ARMS[0])
    _, fixed = solved(room, start, Anchors(gain=1e-9, **OWN))
    assert fixed[2] > 5 * calibrated[2]


def test_per_view_prior_matches_the_uniform_one() -> None:
    weight = torch.arange(1.0, 7).double()
    twist = torch.randn(3, 6, dtype=torch.double)
    each = PerView(weight.expand(3, 6))
    torch.testing.assert_close(each * twist, weight * twist)
    torch.testing.assert_close(each.repeat(3), weight.repeat(3))


def test_one_bad_camera_does_not_loosen_the_rig(room: tuple) -> None:
    """Under one variance per rig, the clean majority keeps every pose in place."""
    start = moved(room[0], 2, degrees=2.0, shift=0.05)
    out, _ = solved(room, start, Anchors(gate_snap=False, keep_edges=True))
    assert out.excess[2] > 1
    assert pose_error(out.world_to_cam, start.world_to_cam).max() < 1e-5


def test_the_default_snaps_only_the_views_that_show_an_excess(room: tuple) -> None:
    """A clean rig keeps cameras and edges; a wrong camera opens only its own view."""
    cameras, depth, _ = room
    out, error = solved(room, cameras, Anchors())
    assert not out.snapped.any()
    assert error.max() < 1e-5
    assert (out.depth / depth - 1).abs().median() < 1e-4
    start = moved(cameras, 2, degrees=2.0, shift=0.05)
    out, _ = solved(room, start, Anchors())
    assert (out.snapped == (out.excess > 0)).all()
    assert out.snapped[2]


KNOTS = Anchors(clean=0.001)


def test_clean_depth_stays_and_a_warped_patch_returns(room: tuple) -> None:
    """Flat grey images: a looser smoothness prior lets the patch bend."""
    cameras, depth, _ = room
    out, _ = solved(room, cameras, KNOTS)
    assert (out.bad == 0).all()
    assert not out.snapped.any()
    assert (out.depth / depth - 1).abs().max() < 1e-3

    v, u = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
    bump = torch.exp(-((u - 40) ** 2 + (v - 24) ** 2) / (2 * 8.0**2)).double()
    warped = depth.clone()
    warped[2] *= 1 + 0.30 * bump
    cam, _, matches = room
    images = torch.full((*depth.shape, 3), 0.5, dtype=torch.double)
    cfg = ResDBAConfig(grid=8, stride=4, sigma_smooth=0.05)
    out = refine(images, warped, cam.k, cam.world_to_cam, matches, warped, KNOTS, cfg)
    error = (out.depth / depth - 1).abs()
    patch, rest = bump > 0.5, bump < 0.02
    assert out.bad[2] > 0
    assert error[2][patch].mean() < 0.2 * (0.30 * bump)[patch].mean()
    assert error[2][rest].median() < 2e-3
    assert error[[0, 1, 3, 4]].median() < 1e-3
