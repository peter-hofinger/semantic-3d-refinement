"""E161's adapter: MDA's cameras in our convention."""

import numpy as np
import pytest
import torch

from experiments.scripts.e161_mda import between, to_geometry
from experiments.scripts.e161_mda_select import KINDS, selected
from src.refinement.cameras import Cameras


def test_a_lifted_pixel_projects_back_onto_its_centre() -> None:
    """World-to-camera in, camera-to-world out, pixel corners at integers."""
    k = torch.tensor([[[50.0, 0, 7], [0, 60.0, 5], [0, 0, 1]]])
    c, s = np.cos(0.3), np.sin(0.3)
    to_cam = torch.tensor([[[c, -s, 0, 0.2], [s, c, 0, -0.4], [0, 0, 1, 0.7]]]).float()
    depth = torch.rand(1, 10, 14) + 1
    got = to_geometry(depth, k, to_cam, torch.ones_like(depth))
    cam = got.world_points()[0] @ to_cam[0, :, :3].numpy().T + to_cam[0, :, 3].numpy()
    np.testing.assert_allclose(cam[..., 2], depth[0], atol=1e-5)
    np.testing.assert_allclose(50 * cam[3, 8, 0] / cam[3, 8, 2] + 7, 8.5, atol=1e-4)
    np.testing.assert_allclose(60 * cam[3, 8, 1] / cam[3, 8, 2] + 5, 3.5, atol=1e-4)


def test_only_a_depth_between_two_surfaces_is_in_the_air() -> None:
    """Both sides of a step are right, whichever a pixel takes; their mean is not."""
    true = np.full((1, 20, 20), 2.0)
    true[..., 10:] = 4.0
    assert between(3 * true, true)["between"] == 0.0
    shifted, mixed = true.copy(), true.copy()
    shifted[..., 10] = 2.0
    assert between(shifted, true)["between"] == 0.0
    mixed[..., 9:11] = 3.0
    np.testing.assert_allclose(between(mixed, true)["between"], 50.0)


@pytest.mark.parametrize("kind", ["views", "colour", "both"])
def test_the_selector_puts_flying_pixels_back(kind: str) -> None:
    """A box before a wall, seen by three cameras: a depth between both is undone.

    Not every one: the views cannot vouch for a pixel that no other camera sees.
    """
    height, width = 40, 60
    k = torch.tensor([[60.0, 0, 29.5], [0, 60.0, 19.5], [0, 0, 1]]).repeat(3, 1, 1)
    pose = torch.eye(4).repeat(3, 1, 1)
    pose[:, 0, 3] = torch.tensor([0.0, -0.1, 0.1])
    u = torch.arange(width).float()[None, None].expand(3, height, width)
    left = (u - 29.5) / 60 * 2 - pose[:, 0, 3, None, None]
    box = left.abs() < 0.3
    true = torch.where(box, 2.0, 4.0)
    images = torch.where(box[:, None], 0.9, 0.1).expand(3, 3, height, width)
    hit = torch.rand(true.shape, generator=torch.Generator().manual_seed(0)) < 0.05
    every = torch.stack((torch.where(hit, 3.0, true), true, torch.full_like(true, 3.0)))
    got = selected(
        every, torch.zeros_like(every), Cameras(k, pose), images, KINDS[kind], 1.0
    )
    assert (got[hit] == true[hit]).float().mean() > 0.9
    assert (got[~hit] == true[~hit]).float().mean() > 0.9
