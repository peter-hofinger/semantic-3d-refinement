"""E161c's Self-Snap on ramps whose answer is known."""

from pathlib import Path

import numpy as np
import pytest
import torch

RELEASE = Path("data/third_party/resdba_release").resolve()
if not RELEASE.is_dir():
    pytest.skip("EB-ResDBA's release is not there", allow_module_level=True)

from experiments.scripts.e161c_self_snap import (  # noqa: E402 - only with the release
    Snap,
    hangs,
    own_scores,
    ramps,
    self_snap,
    thin,
)
from src.refinement.cameras import Cameras  # noqa: E402

HEIGHT, WIDTH = 40, 60


def rig() -> Cameras:
    """Three cameras side by side."""
    k = torch.tensor([[60.0, 0, 29.5], [0, 60.0, 19.5], [0, 0, 1]])
    pose = torch.eye(4).repeat(3, 1, 1)
    pose[:, 0, 3] = torch.tensor([0.0, -0.1, 0.1])
    return Cameras(k.repeat(3, 1, 1), pose)


def bar(wide: int) -> tuple[torch.Tensor, torch.Tensor]:
    """True depth of a bar at 2 m before a wall at 4 m in each camera, and its mask."""
    left = 26 + torch.tensor([0, -3, 3])  # 60 px * .1 m / 2 m of parallax
    u = torch.arange(WIDTH).expand(3, HEIGHT, WIDTH)
    on = (u >= left[:, None, None]) & (u < left[:, None, None] + wide)
    return torch.where(on, 2.0, 4.0), on


@pytest.mark.parametrize("views", [0.0, 0.5])
@pytest.mark.parametrize("blind", [False, True])
def test_ramps_beside_a_bar_go_to_their_colour_and_the_bar_stays(
    blind: bool,  # noqa: FBT001 - pytest passes it by name
    views: float,
) -> None:
    """Two pixels of ramp beside a bar 2 px wide return to the wall.

    blind: the other two views lost the bar and look through it; its colour saves it.
    """
    true, on = bar(2)
    images = torch.where(on[..., None], 0.9, 0.1).expand(-1, -1, -1, 3)
    given = true.clone()
    at = on.float().argmax(-1)[:, 0]
    for i in range(3):
        given[i, :, at[i] - 2], given[i, :, at[i] - 1] = 3.4, 2.6
        given[i, :, at[i] + 2], given[i, :, at[i] + 3] = 2.6, 3.4
    if blind:
        given[1:] = 4.0
    got = self_snap(given, rig(), images, Snap(views=views))
    torch.testing.assert_close(got[0], true[0])


def test_a_wall_of_almost_the_same_colour_does_not_swallow_a_bar() -> None:
    """A white bar before an off-white wall keeps its pixels and loses its ramp."""
    true, on = bar(3)
    images = torch.where(on[..., None], 0.9, 0.8).expand(-1, -1, -1, 3)
    given, at = true.clone(), on.float().argmax(-1)[:, 0]
    for i in range(3):
        given[i, :, at[i] - 1], given[i, :, at[i] + 3] = 2.8, 3.2
    torch.testing.assert_close(self_snap(given, rig(), images, Snap()), true)


def test_a_ramp_on_the_bar_itself_joins_the_bar() -> None:
    """Of a bar 4 px wide the outer two hang in the air: their colour is the bar's."""
    true, on = bar(4)
    images = torch.where(on[..., None], 0.9, 0.1).expand(-1, -1, -1, 3)
    given, at = true.clone(), on.float().argmax(-1)[:, 0]
    for i in range(3):
        given[i, :, at[i]] = given[i, :, at[i] + 3] = 2.8
    torch.testing.assert_close(self_snap(given, rig(), images, Snap()), true)


def test_a_steep_striped_plane_stays_bit_for_bit() -> None:
    """Steep enough for a ramp, but not bent, and its stripes change nothing."""
    u = torch.arange(WIDTH).float()
    depth = (1 / (0.05 + 0.01 * u)).expand(3, HEIGHT, WIDTH).clone()
    assert (depth.log().diff(dim=-1).abs().max() * 2) > Snap().tau
    stripes = (u // 2 % 2).expand(3, HEIGHT, WIDTH)[..., None].expand(-1, -1, -1, 3)
    assert not ramps(depth, Snap()).any()
    assert torch.equal(self_snap(depth, rig(), stripes, Snap()), depth)


def test_thin_things_are_thin_and_a_lost_bar_is_wrong() -> None:
    """A bar of 4 px is thin, a box of 20 is not; without the bar its score is 0."""
    true, on = (a.numpy() for a in bar(4))
    np.testing.assert_array_equal(thin(true), on)
    assert not thin(bar(20)[0].numpy()).any()
    assert own_scores(5 * true, true) == {"edge right": 100.0, "thin right": 100.0}
    assert own_scores(np.full_like(true, 4.0), true)["thin right"] == 0.0


def test_a_clump_between_bar_and_wall_hangs_and_the_bar_does_not() -> None:
    """Four columns at 2.8 m keep each other company in the air; strictly, they go."""
    true, on = bar(4)
    images = torch.where(on[..., None], 0.9, 0.1).expand(-1, -1, -1, 3)
    given, at = true.clone(), on.float().argmax(-1)[:, 0]
    for i in range(3):
        given[i, 18:22, at[i] + 4 : at[i] + 6] = 2.8
    hung = hangs(given.log(), ramps(given, Snap()), Snap())
    assert not hung[on].any()
    assert not torch.equal(self_snap(given, rig(), images, Snap()), true)
    got = self_snap(given, rig(), images, Snap(strict=True))
    torch.testing.assert_close(got, true)
