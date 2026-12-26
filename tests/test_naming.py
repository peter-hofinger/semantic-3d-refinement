"""Pooling over views, renaming and the stored probe, with known answers."""

from pathlib import Path

import numpy as np
import pytest

from src.segmentation.base import Segmentation
from src.segmentation.naming import Namer, Probe, pooled, relabelled


def scene() -> Segmentation:
    ids = np.array([[[0, 0, 1], [2, 3, -1]]], np.int32)
    classes = {0: "wall", 1: "door", 2: "chair", 3: "table"}
    return Segmentation(ids, classes, dict.fromkeys(classes, 0.5))


def brightness(image: np.ndarray) -> np.ndarray:
    """One token per pixel: its red value."""
    return image[..., :1].astype(np.float32)


def namer() -> Namer:
    """Bright segments are lamps, the rest what SAM 3 says; `couch` reads as sofa."""
    weight = np.array([[1.0, 0, 0], [0, 50, 0], [0, 0, 50]])  # red, sofa, wall
    probe = Probe(
        ("lamp", "sofa", "wall"), np.zeros(3), np.ones(3), weight, np.zeros(3)
    )
    return Namer(probe, ("sofa", "wall"), {"couch": "sofa"})


def test_segments_renamed_to_wall_join_the_wall_and_things_stay_apart() -> None:
    seg = scene()
    out = relabelled(seg, {0: "wall", 1: "wall", 2: "chair", 3: "chair"})
    np.testing.assert_array_equal(out.instance_ids, [[[0, 0, 0], [2, 3, -1]]])
    assert out.classes == {0: "wall", 2: "chair", 3: "chair"}
    assert out.scores.keys() == out.classes.keys()
    np.testing.assert_array_equal(seg.instance_ids, scene().instance_ids)


def test_same_names_change_nothing_and_a_missing_name_is_refused() -> None:
    seg = scene()
    out = relabelled(seg, dict(seg.classes))
    np.testing.assert_array_equal(out.instance_ids, seg.instance_ids)
    assert out.classes == seg.classes
    with pytest.raises(AssertionError):
        relabelled(seg, {0: "wall"})


def test_pooled_averages_over_the_pixels_of_all_views() -> None:
    ids = np.array([[[5, 5]], [[5, 7]]], np.int32)
    images = np.zeros((2, 1, 2, 3), np.uint8)
    images[..., 0] = [[[10, 20]], [[60, 99]]]
    np.testing.assert_allclose(pooled(ids, images, brightness, [5, 7]), [[30], [99]])


def test_namer_renames_things_only_and_survives_the_disk(tmp_path: Path) -> None:
    ids = np.array([[[0, 1], [2, -1]]], np.int32)
    seg = Segmentation(ids, {0: "floor", 1: "couch", 2: "couch"})
    images = np.zeros((1, 2, 2, 3), np.uint8)
    images[0, :, :, 0] = [[200, 10], [90, 0]]
    namer().save(tmp_path / "probe.npz")
    out = Namer.load(tmp_path / "probe.npz")(seg, images, brightness)
    assert out.classes == {0: "floor", 1: "sofa", 2: "lamp"}
    np.testing.assert_array_equal(out.instance_ids, ids)
