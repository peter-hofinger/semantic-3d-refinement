"""E144b's thinning, normal orientation and semantic scoring."""

import numpy as np

from experiments.scripts.e144b_sonata import (
    EVALUATED,
    SCANNET20,
    oriented,
    semantic,
    thinned,
    to20,
)
from src.evaluation.labeled import class_ious, iou_counts


def test_thinned_keeps_one_point_per_cell_and_maps_back() -> None:
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 0.1, (500, 3))
    first, inverse = thinned(points, 0.02)
    keys = np.floor(points / 0.02)
    assert len(np.unique(keys[first], axis=0)) == len(first)
    np.testing.assert_array_equal(keys[first][inverse], keys)


def test_oriented_faces_the_camera_and_zeroes_nan() -> None:
    points = np.zeros((3, 3))
    centers = np.array([[0, 0, 1.0], [0, 0, -1.0], [0, 0, 1.0]])
    normals = np.array([[0, 0, -1.0], [0, 0, -1.0], [np.nan] * 3])
    out = oriented(normals, points, centers)
    np.testing.assert_array_equal(out, [[0, 0, 1], [0, 0, -1], [0, 0, 0]])


def test_truth_against_itself_scores_one_and_catch_all_is_void() -> None:
    ids = np.array([0, 0, 1, 2, 3, -1])
    classes = {0: "wall", 1: "chair", 2: "otherfurniture", 3: "lamp"}
    names = to20("hypersim")
    truth = semantic(ids, classes, names)
    assert (truth[3:] == len(EVALUATED)).all()
    counts = iou_counts(truth, truth, EVALUATED)
    assert set(counts) == {"wall", "chair"}
    assert all(v == 1 for v in class_ious(counts).values())
    sonata = semantic(np.array([0, 0, 0, 1, 2, 3]), dict(enumerate(SCANNET20)), names)
    ious = class_ious(iou_counts(truth, sonata, EVALUATED))
    assert ious == {"wall": 2 / 3, "chair": 0.0}
