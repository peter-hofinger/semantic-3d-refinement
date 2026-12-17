"""E134a's vote rules, oracle classes and pooled mIoU on hand-made masks."""

import numpy as np
import pytest

from experiments.scripts.e134a_naming import ARMS, oracle, owners, pooled, voted
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation


def masks() -> tuple[Segmentation, np.ndarray]:
    """Three views of one object: chair 4 px (score 0.9), sofa 6 px, sofa 6 px (0.2).

    Also a dropped mask (view 2, no object). Returns the masks and the object ids.
    """
    ids = np.full((3, 2, 8), NO_INSTANCE, np.int32)
    ids[0, 0, :4] = 0
    ids[1, 0, :6] = ID_STRIDE
    ids[2, 0, :6] = 2 * ID_STRIDE
    ids[2, 1, :2] = 2 * ID_STRIDE + 1
    classes = {0: "chair", ID_STRIDE: "sofa", 2 * ID_STRIDE: "sofa"}
    scores = {0: 0.9, ID_STRIDE: 0.2, 2 * ID_STRIDE: 0.2}
    classes[2 * ID_STRIDE + 1], scores[2 * ID_STRIDE + 1] = "lamp", 0.1
    objects = np.where((ids >= 0) & (ids != 2 * ID_STRIDE + 1), 7, NO_INSTANCE)
    return Segmentation(ids, classes, scores), objects.astype(np.int32)


def test_owners_map_each_kept_mask_to_its_object() -> None:
    """Kept masks map to object 7, the dropped one to nothing."""
    seg, objects = masks()
    assert owners(seg.instance_ids, objects) == {0: 7, ID_STRIDE: 7, 2 * ID_STRIDE: 7}


def test_owners_refuse_a_mask_split_over_two_objects() -> None:
    """A mask in two objects breaks the contract."""
    seg, objects = masks()
    objects[0, 0, 0] = 8
    with pytest.raises(AssertionError, match="two objects"):
        owners(seg.instance_ids, objects)


def test_votes_follow_their_weights() -> None:
    """Area: sofa 12 px over chair 4; score: chair 3.6 over sofa 2.4; mask: sofa 2-1."""
    seg, objects = masks()
    owner = owners(seg.instance_ids, objects)
    assert voted(seg, owner, "area") == {7: "sofa"}
    assert voted(seg, owner, "score") == {7: "chair"}
    assert voted(seg, owner, "mask") == {7: "sofa"}


def test_mask_vote_ties_go_to_the_larger_area() -> None:
    """One chair mask of 4 px against one sofa mask of 6 px: sofa."""
    seg, objects = masks()
    owner = owners(seg.instance_ids, objects)
    del owner[2 * ID_STRIDE]
    assert voted(seg, owner, "mask") == {7: "sofa"}


def test_oracle_takes_the_main_true_class_and_keeps_the_rest() -> None:
    """Object 7 lies mostly on true 1 (bed); 8, on no true object, keeps its class."""
    ids = np.array([[7, 7, 7, 8, 8]], np.int32)
    true = np.array([[1, 1, 2, NO_INSTANCE, NO_INSTANCE]], np.int32)
    names = {1: "bed", 2: "chair"}
    got = oracle(ids, {7: "sofa", 8: "lamp"}, true, names, np.ones_like(ids, bool))
    assert got == {7: "bed", 8: "lamp"}


def test_pooled_miou_sums_counts_before_dividing() -> None:
    """Chair 1/2 and 9/10 pool to 10/12; floor 1; mean (10/12 + 1) / 2."""

    def row(chair: tuple[int, int]) -> dict:
        counts = {"chair": {"intersection": chair[0], "union": chair[1]}}
        counts["floor"] = {"intersection": 3, "union": 3}
        return {"arms": {k: {"iou_counts": counts} for k in ARMS}}

    got = pooled([row((1, 2)), row((9, 10))], "current")
    assert np.isclose(got, (10 / 12 + 1) / 2)
