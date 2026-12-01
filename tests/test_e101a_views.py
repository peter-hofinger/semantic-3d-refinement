import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.scripts.e101a_views import (
    FAR_M,
    affine_depth,
    affine_groups,
    align_each_view,
    align_joint,
    inverse_affine,
    nested_ladder,
    slice_masks,
    subset_name,
    tiles,
)
from src.evaluation.labeled import align_output, ground_truth_cloud, lift
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation


def test_inverse_affine_recovers_a_known_affine_map_of_inverse_depth() -> None:
    rng = np.random.default_rng(1)
    target = rng.uniform(1.0, 6.0, (6, 8))
    target[0, 0] = 0.0
    depth = 1.0 / ((1.0 / np.where(target > 0, target, 1.0) - 0.05) / 2.5)
    out, clamped = inverse_affine(depth, target)
    assert clamped == 0
    np.testing.assert_allclose(out[target > 0], target[target > 0], rtol=1e-9)


def test_inverse_affine_clamps_pixels_fitted_past_infinity() -> None:
    target = np.array([[1.0, 2.0, 0.0]])
    depth = np.array([[1.0, 2.0, 1e6]])
    out, clamped = inverse_affine(depth, target)
    assert clamped == 1
    np.testing.assert_allclose(out[0, :2], target[0, :2], rtol=1e-9)
    assert out[0, 2] == FAR_M


def test_a_wrong_focal_length_is_a_warp_the_true_pinhole_removes() -> None:
    rng = np.random.default_rng(2)
    depth = rng.uniform(1.0, 3.0, (1, 6, 8))
    k = np.array([[5.0, 0.0, 4.0], [0.0, 5.0, 3.0], [0.0, 0.0, 1.0]])
    truth = ground_truth_cloud(
        depth, np.zeros((1, 6, 8), np.int64), {}, k[None], np.eye(4)[None]
    )
    wide = k.copy()
    wide[0, 0] *= 1.3
    wide[1, 1] *= 1.3
    warped = align_each_view(truth, lift(depth[0], wide, np.eye(4))[None], truth.pixels)
    exact = align_each_view(truth, lift(depth[0], k, np.eye(4))[None], truth.pixels)
    assert np.linalg.norm(warped[truth.pixels] - truth.points, axis=1).mean() > 0.01
    np.testing.assert_allclose(exact[truth.pixels], truth.points, atol=1e-9)


def test_each_view_undoes_its_own_similarity_where_one_joint_cannot() -> None:
    rng = np.random.default_rng(0)
    depth = rng.uniform(1.0, 3.0, (2, 6, 8))
    depth[0, 0, 0] = 0.0
    k = np.array([[5.0, 0.0, 4.0], [0.0, 5.0, 3.0], [0.0, 0.0, 1.0]])
    c2w = np.stack([np.eye(4)] * 2)
    c2w[1, :3, 3] = [0.5, 0.0, 0.2]
    truth = ground_truth_cloud(
        depth, np.zeros((2, 6, 8), np.int64), {}, np.stack([k, k]), c2w
    )
    points = np.full((2, 6, 8, 3), np.nan)
    points[truth.pixels] = truth.points
    for v, (s, axis, t) in enumerate(
        [(0.7, [1, 2, 3], [1, 0, 0]), (1.6, [3, 0, 1], [0, 2, 1])]
    ):
        rotation = Rotation.from_rotvec(0.4 * np.array(axis) / np.linalg.norm(axis))
        points[v] = s * rotation.apply(points[v].reshape(-1, 3)).reshape(6, 8, 3) + t
    aligned = align_each_view(truth, points, truth.pixels)
    assert np.isnan(aligned[0, 0, 0]).all()
    np.testing.assert_allclose(aligned[truth.pixels], truth.points, atol=1e-9)
    joint, _, _ = align_output(truth, points)
    assert np.linalg.norm(joint - truth.points, axis=1).mean() > 0.1


def test_interior_alignment_ignores_far_off_edge_pixels() -> None:
    rng = np.random.default_rng(4)
    depth = rng.uniform(1.0, 3.0, (2, 6, 8))
    k = np.array([[5.0, 0.0, 4.0], [0.0, 5.0, 3.0], [0.0, 0.0, 1.0]])
    c2w = np.stack([np.eye(4)] * 2)
    c2w[1, :3, 3] = [0.5, 0.0, 0.2]
    truth = ground_truth_cloud(
        depth, np.zeros((2, 6, 8), np.int64), {}, np.stack([k, k]), c2w
    )
    rotation = Rotation.from_rotvec([0.3, -0.2, 0.1])
    points = np.full((2, 6, 8, 3), np.nan)
    points[truth.pixels] = truth.points
    points = 1.4 * rotation.apply(points.reshape(-1, 3)).reshape(points.shape) + 0.5
    edge = np.zeros((2, 6, 8), bool)
    edge[:, :, 3] = True
    points[edge] += 5.0
    interior = truth.pixels & ~edge
    for aligned in [
        align_each_view(truth, points, interior)[truth.pixels],
        align_joint(truth, points, interior),
    ]:
        inside = interior[truth.pixels]
        np.testing.assert_allclose(aligned[inside], truth.points[inside], atol=1e-9)
    every = align_each_view(truth, points, truth.pixels)[truth.pixels]
    assert np.abs(every[inside] - truth.points[inside]).max() > 0.1
    np.testing.assert_allclose(
        align_joint(truth, points, truth.pixels), align_output(truth, points)[0]
    )


def per_segment_corruption() -> tuple:
    """GT depth, a prediction off by a known (a, b) per instance, rays, pose, target."""
    rng = np.random.default_rng(3)
    k = np.array([[5.0, 0.0, 4.0], [0.0, 5.0, 3.0], [0.0, 0.0, 1.0]])
    truth = rng.uniform(1.0, 3.0, (6, 8))
    ids = np.zeros((6, 8), np.int64)
    ids[:, 4:] = 1
    ids[0, :2] = NO_INSTANCE
    pred = np.where(ids == 1, (truth - 0.4) / 1.5, (truth + 0.2) / 0.8)
    pred[ids < 0] = truth[ids < 0]
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec([0.2, -0.3, 0.1]).as_matrix()
    pose[:3, 3] = [1.0, 2.0, 3.0]
    target = lift(truth, k, np.eye(4)) @ pose[:3, :3].T + pose[:3, 3]
    return truth, ids, pred, lift(np.ones((6, 8)), k, np.eye(4)), pose, target


def test_segment_affine_recovers_a_known_per_segment_corruption() -> None:
    truth, ids, pred, rays, pose, target = per_segment_corruption()
    pixels = np.ones(truth.shape, bool)
    groups = affine_groups(ids, pixels, "segment", 2)
    depth, rms = affine_depth(
        pred, rays, pixels, target.reshape(-1, 3), groups, pose, 3, 2, pixels
    )
    np.testing.assert_allclose(depth, truth, rtol=1e-9)
    assert rms[-1] < 1e-8
    view = affine_groups(ids, pixels, "view", 2)
    depth, rms = affine_depth(
        pred, rays, pixels, target.reshape(-1, 3), view, pose, 3, 2, pixels
    )
    assert rms[-1] > 10.0
    assert all(b <= a + 1e-9 for a, b in itertools.pairwise(rms))


def test_affine_fit_of_exact_depth_is_the_identity() -> None:
    truth, ids, _, rays, pose, target = per_segment_corruption()
    pixels = np.ones(truth.shape, bool)
    pixels[2, 3] = False
    for kind in ["view", "segment", "grid"]:
        groups = affine_groups(ids, pixels, kind, 2)
        depth, rms = affine_depth(
            truth, rays, pixels, target[pixels], groups, pose, 2, 2, pixels
        )
        np.testing.assert_allclose(depth, truth, rtol=1e-9)
        assert max(rms) < 1e-8


def test_interior_fit_ignores_a_corruption_confined_to_edge_pixels() -> None:
    truth, ids, pred, rays, pose, target = per_segment_corruption()
    edge = np.zeros(truth.shape, bool)
    edge[:, 3:5] = True
    pred = np.where(edge, truth + 1.5, truth)
    pixels = np.ones(truth.shape, bool)
    groups = affine_groups(ids, ~edge, "segment", 2)
    flat = target.reshape(-1, 3)
    depth, rms = affine_depth(pred, rays, pixels, flat, groups, pose, 3, 2, ~edge)
    np.testing.assert_allclose(depth[~edge], truth[~edge], rtol=1e-9)
    np.testing.assert_allclose(depth[edge], pred[edge], rtol=1e-9)
    assert max(rms) < 1e-8
    depth, _ = affine_depth(pred, rays, pixels, flat, groups, pose, 3, 2, pixels)
    assert np.abs(depth[~edge] - truth[~edge]).max() > 0.05


def test_grid_has_at_least_as_many_tiles_as_asked_and_not_many_more() -> None:
    for shape, count in [((6, 8), 5), ((378, 504), 37), ((378, 504), 1)]:
        grid = tiles(shape, count)
        assert count <= grid.max() + 1 <= count + np.sqrt(count) + 1
        assert np.array_equal(np.unique(grid), np.arange(grid.max() + 1))


def test_ladder_is_nested_and_matches_the_issue() -> None:
    sets = nested_ladder(20)
    assert [len(s) for s in sets] == [2, 4, 7, 13, 20]
    assert sets[1].tolist() == [0, 6, 13, 19]
    assert sets[2].tolist() == [0, 3, 6, 10, 13, 16, 19]
    for small, large in itertools.pairwise(sets):
        assert np.isin(small, large).all()


def per_view_masks(num: int) -> Segmentation:
    ids = np.full((num, 4, 5), NO_INSTANCE, np.int32)
    classes, scores = {}, {}
    for v in range(num):
        for k in range(2):
            m = v * ID_STRIDE + k
            ids[v, k, :] = m
            classes[m], scores[m] = f"c{v}{k}", 0.1 * v + k
    return Segmentation(ids, classes, scores)


def test_slicing_all_views_is_the_identity() -> None:
    masks = per_view_masks(5)
    out = slice_masks(masks, np.arange(5))
    assert np.array_equal(out.instance_ids, masks.instance_ids)
    assert out.classes == masks.classes
    assert out.scores == masks.scores


def test_sliced_ids_are_local_to_their_new_view() -> None:
    masks = per_view_masks(5)
    out = slice_masks(masks, np.array([1, 4]))
    assert out.instance_ids[1, 0, 0] == 1 * ID_STRIDE
    assert out.classes == {0: "c10", 1: "c11", ID_STRIDE: "c40", ID_STRIDE + 1: "c41"}
    assert out.scores[ID_STRIDE + 1] == masks.scores[4 * ID_STRIDE + 1]
    for v, view in enumerate(out.instance_ids):
        assert (view[view >= 0] // ID_STRIDE == v).all()


def test_subset_name_keeps_the_full_set() -> None:
    assert subset_name("views_n20_uniform_504", 4, 20) == "views_n4of20_uniform_504"
    assert subset_name("views_n20_uniform_504", 20, 20) == "views_n20_uniform_504"
