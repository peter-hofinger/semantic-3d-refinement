"""E161's adapter: MDA's cameras in our convention."""

import numpy as np
import torch

from experiments.scripts.e161_mda import between, to_geometry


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
