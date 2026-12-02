import numpy as np
import torch

from experiments.scripts.e104a_mono import regions
from experiments.scripts.e104b_select import (
    compose,
    lower_tiles,
    normal_angle,
    per_tile,
    relative_change,
)

SHAPE = (40, 60)
IDS = regions(SHAPE, "4x4")


def pinhole_rays(shape: tuple[int, int], f: float = 50.0) -> torch.Tensor:
    """Rays (H, W, 6) of a pinhole at the origin, unit-z directions."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    d = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones(shape)], -1)
    return torch.from_numpy(np.concatenate([np.zeros((*shape, 3)), d], -1))


def plane_depth(
    normal: np.ndarray, rays: torch.Tensor, offset: float = 3.0
) -> np.ndarray:
    """Depth along unit-z rays to the plane n . x = offset."""
    d = rays[..., 3:].numpy()
    return offset / (d @ normal)


def test_identical_candidates_give_the_identity_under_every_selection() -> None:
    depth = np.random.default_rng(0).uniform(1, 3, SHAPE)
    for take in (np.zeros(16, bool), np.ones(16, bool), np.arange(16) % 3 == 0):
        np.testing.assert_array_equal(compose(depth, depth, IDS, take), depth)
    assert not lower_tiles(np.ones(16), np.ones(16)).any()


def test_the_oracle_recovers_a_known_tile_assignment() -> None:
    rng = np.random.default_rng(1)
    truth = rng.uniform(1, 3, SHAPE)
    wrong = rng.uniform(1, 3, SHAPE)
    take = rng.uniform(size=16) > 0.5
    dv, fit = compose(truth, wrong, IDS, take), compose(wrong, truth, IDS, take)
    cost = [per_tile(np.abs(x - truth), IDS, 16, np.mean) for x in (dv, fit)]
    picked = lower_tiles(*cost)
    np.testing.assert_array_equal(picked, take)
    np.testing.assert_array_equal(compose(dv, fit, IDS, picked), truth)


def test_residual_threshold_zero_takes_every_changed_tile_and_inf_none() -> None:
    rng = np.random.default_rng(2)
    dv = rng.uniform(1, 3, SHAPE)
    fit = dv * (1 + 0.05 * (IDS % 2))  # every odd tile changed by 5 %
    valid = np.ones(SHAPE, bool)
    r = per_tile(relative_change(dv, fit, valid), IDS, 16, np.median)
    np.testing.assert_allclose(
        r, np.where(np.arange(16) % 2, 1 - 1 / 1.05, 0), atol=1e-12
    )
    assert not (r > np.inf).any()
    np.testing.assert_array_equal(r > 0, np.arange(16) % 2 == 1)
    assert np.isnan(
        per_tile(relative_change(dv, fit, ~valid), IDS, 16, np.median)
    ).all()


def test_normal_rule_picks_the_candidate_that_matches_the_reference_plane() -> None:
    rays = pinhole_rays(SHAPE)
    true_n = np.array([0.2, -0.1, -1.0]) / np.linalg.norm([0.2, -0.1, -1.0])
    tilted = np.array([0.6, 0.3, -1.0]) / np.linalg.norm([0.6, 0.3, -1.0])
    truth = plane_depth(-true_n, rays)
    other = plane_depth(-tilted, rays)
    ref = torch.from_numpy(np.broadcast_to(-true_n, (*SHAPE, 3)).copy())
    a_truth, a_other = (normal_angle(d, rays, ref) for d in (truth, other))
    assert np.median(a_truth) < 1e-3
    assert np.median(a_other) > 10
    np.testing.assert_allclose(normal_angle(truth, rays, -ref), a_truth, atol=1e-6)
    take = lower_tiles(
        per_tile(a_other, IDS, 16, np.median), per_tile(a_truth, IDS, 16, np.median)
    )
    assert take.all()
