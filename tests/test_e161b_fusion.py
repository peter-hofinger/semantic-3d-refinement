"""E161b's splice on corruptions whose answer is known."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.functional import avg_pool2d

from src.evaluation.labeled import LabeledCloud
from src.refinement.cameras import Cameras

RELEASE = Path("data/third_party/resdba_release").resolve()
if not RELEASE.is_dir():
    pytest.skip("EB-ResDBA's release is not there", allow_module_level=True)

from experiments.scripts.e161b_fusion import (  # noqa: E402 - only with the release
    Splice,
    bias,
    near_scores,
    snap_edges,
    splice,
    true_band,
    vouched,
)


def bar() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A 2 px bar at 2 m before a wall at 4 m, blurred, and sharp but biased."""
    true = torch.full((1, 60, 80), 4.0, dtype=torch.float64)
    true[..., 40:42] = 2.0
    blurry = avg_pool2d(true[:, None], 5, 1, 2, count_include_pad=False)[:, 0]
    slope = 0.05 + 0.1 * torch.arange(80).double() / 80
    return true, blurry, true * torch.exp(-slope)


def test_the_splice_restores_a_bar_that_the_snap_cannot() -> None:
    """The snap has no donor on a bar that the depth lost; the splice takes MDA's."""
    true, blurry, biased = bar()
    got, band = splice(blurry, biased, biased[None], Splice())
    assert ((got / true).log().abs() < 0.01).all()
    assert (got[~band] == blurry[~band]).all()
    snapped = snap_edges(blurry, biased, radius=7, tau=0.05)
    assert (snapped[..., 40:42] > 3).all()


@pytest.mark.parametrize("scale", [0.1, 7.0])
def test_the_scale_of_mda_does_not_matter(scale: float) -> None:
    """The bias takes up any factor, up to the median's small weight."""
    _, blurry, biased = bar()
    one, two = (
        splice(blurry, m, m[None], Splice())[0] for m in (biased, scale * biased)
    )
    torch.testing.assert_close(one, two, rtol=1e-6, atol=0)


def test_the_bias_ignores_the_band_and_outliers() -> None:
    """A linear gap is found although the band and a few inner pixels are wrong.

    Beside an outlier of 1 the fit is one-sided and up to half a percent off.
    """
    gap = torch.arange(60).double().div(600).expand(1, 60, 60).clone()
    want, inside = gap.clone(), torch.ones_like(gap, dtype=torch.bool)
    inside[..., 28:32] = False
    gap[..., 28:32] = 5.0
    gap[:, ::20, 10] = 1.0
    got = bias(gap, inside, 4.0)
    assert (got - want)[..., 15:45].abs().max() < 0.005


def test_the_other_views_reject_a_depth_in_the_air_from_either_side() -> None:
    """A box before a wall, three cameras: whichever of two depths hangs is not taken.

    Not everywhere: the views cannot vouch for a pixel that no other camera sees.
    """
    k = torch.tensor([[60.0, 0, 30], [0, 60.0, 20], [0, 0, 1]]).double()
    pose = torch.eye(4).double().repeat(3, 1, 1)
    pose[:, 0, 3] = torch.tensor([0.0, -0.1, 0.1])
    u = torch.arange(60).double().add(0.5).expand(3, 40, 60)
    box = ((u - 30) / 60 * 2 - pose[:, 0, 3, None, None]).abs() < 0.3
    true = torch.where(box, 2.0, 4.0).double()
    hit = torch.rand(true.shape, generator=torch.Generator().manual_seed(0)) < 0.05
    air = torch.where(hit, 3.0, true)
    rig = Cameras(k.repeat(3, 1, 1), pose)
    for fused, depth in ((air, true), (true, air)):
        got = vouched(fused, depth, rig)
        assert (got[hit] == true[hit]).double().mean() > 0.9
        assert (got[~hit] == true[~hit]).all()


def test_the_true_band_reaches_three_pixels_and_skips_holes() -> None:
    """Three pixels on either side of a step, and none around a hole."""
    true = np.full((1, 20, 30), 2.0)
    true[..., 15:] = 4.0
    true[0, 10, 4] = 0.0
    want = np.zeros_like(true, bool)
    want[..., 12:18] = True
    np.testing.assert_array_equal(true_band(true), want)


def test_true_edges_are_found_by_the_truth_and_not_without_their_near_side() -> None:
    """The truth finds its whole band; a cloud of the wall alone finds half of it."""
    true = np.full((1, 40, 60), 2.0)
    true[..., 30:] = 4.0
    k = np.array([[[60.0, 0, 30], [0, 60.0, 20], [0, 0, 1]]])
    v, u = np.mgrid[:40, :60] + 0.5
    rays = np.stack(((u - 30) / 60, (v - 20) / 60, np.ones_like(u)), -1)[None]
    points = rays * true[..., None]
    cloud = LabeledCloud(
        points.reshape(-1, 3), np.zeros(true.size, np.int64), {}, true > 0
    )
    views = SimpleNamespace(intrinsics=k, cam_to_world=np.eye(4)[None])
    ctx = {
        "sc": SimpleNamespace(cloud=cloud),
        "gt": SimpleNamespace(depth=true),
        "views": views,
    }
    everything = np.ones(true.shape, bool)
    assert near_scores(ctx, points, everything) == {
        "edge flying": 0.0,
        "edge found": 100.0,
    }
    got = near_scores(ctx, points, true > 3)["edge found"]
    np.testing.assert_allclose(got, 50.0)
