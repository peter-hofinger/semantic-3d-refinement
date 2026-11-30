import itertools

import numpy as np

from experiments.scripts.e101a_views import nested_ladder, slice_masks, subset_name
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation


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
