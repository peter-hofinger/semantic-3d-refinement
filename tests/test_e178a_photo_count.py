"""Photos are cut consistently, overlap has its known value, and leads are paired."""

import numpy as np
import pytest

from experiments.scripts.e158_surface import of_photos
from experiments.scripts.e178a_photo_count import (
    CONTROL,
    CORE,
    GIVEN,
    LADDER,
    lead,
    mean_error,
    seen_elsewhere,
)
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import Segmentation

SIDE = 40


def wall(shifts: list[float], depth: float = 2.0) -> tuple[GroundTruth, Views]:
    """Cameras side by side, each `shift` metres to the right, facing a flat wall."""
    n = len(shifts)
    k = np.array([[SIDE, 0, SIDE / 2], [0, SIDE, SIDE / 2], [0, 0, 1]], np.float32)
    poses = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    poses[:, 0, 3] = shifts
    shape = (n, SIDE, SIDE)
    gt = GroundTruth(np.zeros(shape, np.int32), np.full(shape, depth, np.float32), {})
    names = [str(i) for i in range(n)]
    images = np.zeros((*shape, 3), np.uint8)
    return gt, Views("wall", names, images, np.tile(k, (n, 1, 1)), poses)


def test_every_set_holds_the_scored_photos() -> None:
    assert CORE.tolist() == [0, 6, 13, 19]
    assert [len(s) for s in LADDER.values()] == [4, 7, 13, 20]
    assert all(np.isin(CORE, s).all() for s in GIVEN.values())
    assert GIVEN[CONTROL] is CORE


def test_photos_are_cut_from_every_field_per_view() -> None:
    gt, views = wall([0.0, 1.0, 2.0])
    gt.depth *= np.array([1, 2, 3], np.float32)[:, None, None]
    two = np.array([0, 2])
    assert of_photos(gt, two).depth[:, 0, 0].tolist() == [2, 6]
    cut = of_photos(views, two)
    assert (cut.names, len(cut.images)) == (["0", "2"], 2)
    assert cut.cam_to_world[:, 0, 3].tolist() == [0, 2]
    seg = Segmentation(np.arange(3, dtype=np.int32)[:, None, None], {0: "a", 2: "b"})
    assert of_photos(seg, two).instance_ids.ravel().tolist() == [0, 2]
    assert of_photos(seg, two).classes == seg.classes


def test_overlap_of_shifted_cameras_is_the_shifted_share() -> None:
    # 0.5 m at 2 m depth moves the image by 0.5 * 40 / 2 = 10 of its 40 columns
    gt, views = wall([0.0, 0.5, 100.0])
    both, first = np.array([0, 1]), np.array([0])
    assert seen_elsewhere(gt, views, first, both) == pytest.approx(0.75)
    assert seen_elsewhere(gt, views, both, both) == pytest.approx(0.75)
    assert seen_elsewhere(gt, views, first, np.array([0, 2])) == 0
    assert seen_elsewhere(gt, views, first, first) == 0


def test_a_hidden_point_is_not_seen() -> None:
    gt, views = wall([0.0, 0.0])
    gt.depth[1, :, :10] = 1.0
    both = np.array([0, 1])
    assert seen_elsewhere(gt, views, both[:1], both) == pytest.approx(0.75)
    gt.depth[1] = 0.0
    assert seen_elsewhere(gt, views, both[:1], both) == 0


def test_lead_is_paired_and_skips_rooms_without_objects() -> None:
    rooms = [
        {"scores": {"surface": {"4": {"pq_th": s}}, "lifted": {"4": {"pq_th": p}}}}
        for s, p in ((0.5, 0.4), (0.3, 0.0), (float("nan"), float("nan")))
    ]
    mean, error = mean_error(lead(rooms, "4", "pq_th"))
    assert mean == pytest.approx(0.2)
    assert error == pytest.approx(0.1)
