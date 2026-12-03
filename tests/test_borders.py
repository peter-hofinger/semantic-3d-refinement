"""Border vote (issue #109): bled border pixels take the label the other views see."""

import numpy as np
import torch

from src.refinement.multiview import Matches, Scene
from src.segmentation.base import NO_INSTANCE
from src.segmentation.borders import border_band, vote_borders

V, H, W = 3, 6, 12


def same_cameras() -> tuple[Scene, Matches]:
    """Three views from one camera: every pixel matches the same pixel in the others."""
    k = torch.tensor([[10.0, 0, W / 2], [0, 10.0, H / 2], [0, 0, 1]]).double()
    v, u = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], -1).double().reshape(-1, 3)
    direction = pix @ torch.linalg.inv(k).T
    depth = torch.full((V, H, W), 2.0, dtype=torch.float64)
    rays = torch.cat([torch.zeros(H * W, 3), direction.float()], -1).reshape(H, W, 6)
    scene = Scene(
        depth.float(),
        rays.expand(V, H, W, 6),
        torch.ones(V, H, W),
        k.float().expand(V, 3, 3),
        torch.eye(3).expand(V, 3, 3),
        torch.zeros(V, 3),
    )
    pairs = [(i, j) for i in range(V) for j in range(V) if i != j]
    flat = torch.arange(H * W)
    matches = Matches(
        torch.cat([i * H * W + flat for i, _ in pairs]),
        torch.cat([torch.full((H * W,), j) for _, j in pairs]),
        torch.zeros(len(pairs) * H * W, 3, dtype=torch.float64),
        direction.repeat(len(pairs), 1),
    )
    return scene, matches


def labels() -> np.ndarray:
    """Left half 1, right half 2; view 0 bleeds 1 two pixels into 2."""
    ids = np.ones((V, H, W), dtype=np.int32)
    ids[:, :, W // 2 :] = 2
    ids[0, :, W // 2 : W // 2 + 2] = 1
    return ids


def test_border_band_widths() -> None:
    ids = labels()[1:2]
    assert border_band(ids, 0)[0, 0].nonzero()[0].tolist() == [5, 6]
    assert border_band(ids, 2)[0, 0].nonzero()[0].tolist() == [3, 4, 5, 6, 7, 8]


def test_bled_pixels_take_the_other_views_label() -> None:
    scene, matches = same_cameras()
    ids = labels()
    out = vote_borders(ids, scene, matches, radius=2, min_votes=2)
    truth = labels()
    truth[0] = truth[1]
    np.testing.assert_array_equal(out, truth)  # views 1, 2: a tie, unchanged


def test_only_border_pixels_change_and_votes_must_agree() -> None:
    scene, matches = same_cameras()
    ids = labels()
    near = vote_borders(ids, scene, matches, radius=0, min_votes=2)
    assert (near[0, :, 7] == 2).all()  # next to view 0's label change
    assert (near[0, :, 6] == 1).all()  # one pixel farther: kept
    np.testing.assert_array_equal(vote_borders(ids, scene, matches, 2, 3), ids)
    ids[2] = NO_INSTANCE  # unlabelled pixels cast no vote: one view left
    np.testing.assert_array_equal(vote_borders(ids, scene, matches, 2, 2), ids)
