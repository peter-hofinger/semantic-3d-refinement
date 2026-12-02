import numpy as np

from experiments.scripts.e20a_fuse import fuse_view
from experiments.scripts.e104a_mono import regions, relative_error

SHAPE = (60, 80)


def smooth_depth(rng: np.random.Generator) -> np.ndarray:
    """A tilted plane with a bump, 2-3.5 m: depth with shape inside every tile."""
    v, u = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]] / 80.0
    bump = 0.3 * np.sin(6 * u) * np.cos(5 * v)
    return 2.0 + u + 0.5 * v + bump + rng.uniform(0, 0.01, SHAPE)


def test_regions_tile_the_image() -> None:
    assert np.unique(regions(SHAPE, "1x1")).tolist() == [0]
    _, counts = np.unique(regions(SHAPE, "2x2"), return_counts=True)
    assert counts.tolist() == [1200] * 4
    assert len(np.unique(regions((378, 504), "100px"))) == 4 * 6
    assert len(np.unique(regions(SHAPE, "4x4"))) == 16


def test_fusion_of_its_own_depth_is_the_identity_with_and_without_guard() -> None:
    depth = smooth_depth(np.random.default_rng(0))
    valid = np.ones(SHAPE, dtype=bool)
    for guard in (0.1, 0.3, None):
        out, stats = fuse_view(depth, depth, valid, regions(SHAPE, "4x4"), guard)
        np.testing.assert_allclose(out, depth, rtol=1e-6)
        assert stats["replaced"] == 1.0


def test_fusion_recovers_depth_under_a_different_affine_map_per_tile() -> None:
    rng = np.random.default_rng(0)
    depth = smooth_depth(rng)
    ids = regions(SHAPE, "2x2")
    a, b = np.array([0.8, 1.0, 1.1, 1.25]), rng.uniform(-0.02, 0.02, 4)
    moge = 1.0 / ((1.0 / depth - b[ids]) / a[ids])
    valid = np.ones(SHAPE, dtype=bool)
    for guard in (0.1, None):
        out, _ = fuse_view(depth, moge, valid, ids, guard)
        np.testing.assert_allclose(out, depth, rtol=1e-5)


def test_the_guard_keeps_a_wrong_tile_that_no_guard_corrects() -> None:
    truth = smooth_depth(np.random.default_rng(1))
    depth = truth.copy()
    wrong = regions(SHAPE, "4x4") == 5
    depth[wrong] *= 1.3  # Déjà View 30 % too far on one tile; MoGe-3 has the true shape
    valid = np.ones(SHAPE, dtype=bool)
    ids = regions(SHAPE, "1x1")
    guarded, _ = fuse_view(depth, truth, valid, ids, 0.1)
    free, _ = fuse_view(depth, truth, valid, ids, None)
    np.testing.assert_allclose(guarded[wrong], depth[wrong])
    np.testing.assert_allclose(free, truth, rtol=1e-5)


def test_invalid_moge_pixels_keep_dejaview_depth() -> None:
    rng = np.random.default_rng(2)
    depth, moge = smooth_depth(rng), smooth_depth(rng)
    valid = rng.uniform(size=SHAPE) > 0.1
    out, _ = fuse_view(depth, 5 * moge, valid, regions(SHAPE, "2x2"), None)
    np.testing.assert_array_equal(out[~valid], depth[~valid].astype(np.float32))


def test_relative_error_ignores_one_scale_and_reads_shape() -> None:
    gt = smooth_depth(np.random.default_rng(3))
    mask = np.ones(SHAPE, dtype=bool)
    assert relative_error(2.7 * gt, gt, mask) < 1e-12
    ramp = 1.0 + 0.2 * np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]][1] / SHAPE[1]
    assert 0.03 < relative_error(gt * ramp, gt, mask) < 0.1
