"""Optical hypotheses and the dual-mode prior recover known mirrors and panes."""

import numpy as np

from src.refinement.optical import (
    H0,
    H1,
    H2,
    CachedPrior,
    DualModeOpticalPrior,
    DualModePrediction,
    divergent,
    fit_plane,
    followed_mode,
    judge_region,
    reflect,
    repair,
    snap_depth,
)

TOL = {"plane_tol": 0.02, "behind_m": 0.1, "mirror_m": 0.1}
WALL = 3.0  # the wall x = 3 holds the mirror or the pane


def room(rng: np.random.Generator) -> np.ndarray:
    """Points of a room in front of the wall: a table top and a box (N, 3)."""
    table = np.column_stack(
        [rng.uniform(0.5, 1.5, 4000), rng.uniform(-1, 1, 4000), np.full(4000, 0.8)]
    )
    box = rng.uniform([1.8, -0.5, 0.0], [2.4, 0.2, 1.2], (4000, 3))
    return np.vstack([table, box])


def wall_patch(rng: np.random.Generator, *, ring: bool) -> np.ndarray:
    """Points on the wall: the frame ring around |y|, |z - 1| < 0.5, or its inside."""
    y, z = rng.uniform(-0.7, 0.7, 20000), rng.uniform(0.3, 1.7, 20000)
    inner = (np.abs(y) < 0.5) & (np.abs(z - 1) < 0.5)
    keep = ~inner if ring else inner
    return np.column_stack([np.full(keep.sum(), WALL), y[keep], z[keep]])


def test_reflection_is_an_isometry_that_fixes_the_plane_and_squares_to_one() -> None:
    rng = np.random.default_rng(0)
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    x = rng.normal(size=(50, 3))
    np.testing.assert_allclose(reflect(reflect(x, n, 0.7), n, 0.7), x, atol=1e-12)
    on = x - (x @ n - 0.7)[:, None] * n
    np.testing.assert_allclose(reflect(on, n, 0.7), on, atol=1e-12)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    y = reflect(x, n, 0.7)
    np.testing.assert_allclose(
        np.linalg.norm(y[:, None] - y[None], axis=-1), d, atol=1e-12
    )


def test_ransac_finds_the_plane_among_outliers() -> None:
    rng = np.random.default_rng(1)
    plane = wall_patch(rng, ring=True)
    points = np.vstack([plane, rng.uniform(0, 2, (len(plane) // 3, 3))])
    normal, offset, share = fit_plane(points, 0.01)
    assert abs(abs(normal[0]) - 1) < 1e-9 and abs(abs(offset) - WALL) < 1e-9
    assert share > 0.7


def test_the_three_hypotheses_are_recovered_from_oracle_points() -> None:
    rng = np.random.default_rng(2)
    eye, scene, ring = np.zeros(3), room(rng), wall_patch(rng, ring=True)
    pane = wall_patch(rng, ring=False)
    # diffuse: the backbone put the region on the wall
    assert judge_region(pane, ring, scene, eye, **TOL)[0].label == H0
    # mirror: what the camera sees through the mirror, at its virtual position
    seen = scene[(scene[:, 0] > 1.7)]
    virtual = reflect(seen, np.array([1.0, 0.0, 0.0]), WALL)
    verdict, (normal, offset) = judge_region(virtual, ring, scene, eye, **TOL)
    assert verdict.label == H1 and verdict.mirror_m < 1e-9
    np.testing.assert_allclose(normal, [-1, 0, 0], atol=1e-9)
    assert abs(offset + WALL) < 1e-9
    # glass: a different room 2-4 m behind the pane
    behind = rng.uniform([5.0, -2.0, 0.0], [7.0, 2.0, 2.0], (3000, 3))
    verdict, _ = judge_region(behind, ring, scene, eye, **TOL)
    assert verdict.label == H2 and verdict.behind_m > 1


def test_snapping_puts_points_back_on_the_physical_plane() -> None:
    rng = np.random.default_rng(3)
    target = wall_patch(rng, ring=False)
    rays = target / np.linalg.norm(target, axis=1, keepdims=True)
    t = snap_depth(rays, np.array([-1.0, 0, 0]), -WALL, np.zeros(3))
    np.testing.assert_allclose(t[:, None] * rays, target, atol=1e-12)


def boxes(depth: np.ndarray) -> np.ndarray:
    """Extent (3,) of the camera-frame cloud of a (V, H, W) depth through a pinhole."""
    _, h, w = depth.shape
    y, x = np.mgrid[0:h, 0:w] + 0.5
    rays = np.stack([(x - w / 2) / w, (y - h / 2) / w, np.ones_like(x)], -1)
    points = (depth[..., None] * rays).reshape(-1, 3)
    return points.max(0) - points.min(0)


def oracle(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, DualModePrediction]:
    """A wall at 4 m with a mirror whose reflected room lies at 7 m; both modes."""
    v, h, w = 2, 24, 32
    surface = np.full((v, h, w), 4.0)
    reflected = surface.copy()
    mirror = np.zeros((v, h, w), dtype=bool)
    mirror[:, 6:18, 8:24] = True
    reflected[mirror] = 7.0
    up = np.zeros((v, h, w, 3))
    up[..., 2] = -1.0
    tilted = up.copy()
    tilted[mirror] = [0.0, -0.6, -0.8]
    pred = DualModePrediction(scale * surface, up, scale * reflected, tilted)
    return surface, mirror, pred


def test_divergence_flags_exactly_the_mirror() -> None:
    _, mirror, pred = oracle()
    np.testing.assert_array_equal(divergent(pred, 0.05, 10.0), mirror)


def test_the_followed_mode_is_found_in_any_scale() -> None:
    surface, mirror, pred = oracle(scale=0.37)
    fooled = surface.copy()
    fooled[mirror] = 7.0
    assert followed_mode(1.9 * fooled, pred, mirror)[0] == "reflected"
    assert followed_mode(1.9 * surface, pred, mirror)[0] == "surface"


def test_repair_recovers_the_true_geometry_and_box_extents() -> None:
    surface, mirror, pred = oracle(scale=0.37)
    fooled = surface.copy()
    fooled[mirror] = 7.0
    assert not np.allclose(boxes(fooled), boxes(surface))
    out, keep, optical = repair(
        fooled, pred, log_tol=0.05, angle_deg=10.0, log_jump=0.3
    )
    np.testing.assert_array_equal(optical, mirror)
    np.testing.assert_allclose(out, surface, rtol=1e-12)
    np.testing.assert_allclose(boxes(out), boxes(surface), rtol=1e-12)
    assert keep.all()


def test_the_cached_prior_satisfies_the_protocol_and_round_trips(tmp_path) -> None:  # noqa: ANN001
    _, _, pred = oracle()
    pred.save(tmp_path / "scene.npz")
    prior = CachedPrior(tmp_path, "scene")
    assert isinstance(prior, DualModeOpticalPrior)
    back = prior.predict(np.zeros((2, 24, 32, 3), dtype=np.uint8))
    np.testing.assert_array_equal(back.depth_reflected, pred.depth_reflected)
    np.testing.assert_array_equal(back.valid, pred.valid)
