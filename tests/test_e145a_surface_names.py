"""E145a's renaming of finished segments."""

import numpy as np
import pytest

from experiments.scripts.e145a_surface_names import relabelled
from src.segmentation.base import Segmentation


def scene() -> Segmentation:
    ids = np.array([[[0, 0, 1], [2, 3, -1]]], np.int32)
    classes = {0: "wall", 1: "door", 2: "chair", 3: "table"}
    return Segmentation(ids, classes, dict.fromkeys(classes, 0.5))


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
