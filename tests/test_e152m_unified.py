"""E152m's match votes and per-point voting on scenes small enough to count by hand."""

import numpy as np

from experiments.scripts.e152m_unified import match_overlap, voted
from src.geometry import Geometry
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation


def matches(sources: list[tuple[int, int]], targets: list[tuple[float, float]]) -> dict:
    """Matches from view 0 into view 1 at the given pixels (u, v)."""
    n = len(sources)
    return {
        "view_i": np.zeros(n, np.int64),
        "view_j": np.ones(n, np.int64),
        "uv_i": np.array(sources, np.int64),
        "uv_j": np.array(targets, np.float64),
    }


def test_match_overlap_counts_landings_and_needs_five() -> None:
    """8 of 10 matches of mask a land in b: oM = 0.8; 4 matches are too few."""
    ids = np.full((2, 4, 8), NO_INSTANCE, np.int32)
    a, b = 0, ID_STRIDE
    ids[0, :, :4] = a
    ids[1, :, 4:] = b
    m = matches([(0, 0)] * 10, [(5.2, 1.0)] * 8 + [(1.0, 1.0)] * 2)
    share, enough = match_overlap(
        Segmentation(ids, {a: "x", b: "x"}, {}), m, np.ones(10, bool)
    )
    assert enough == {(a, 1)}
    assert share == {(a, b): 0.8}
    few, enough = match_overlap(
        Segmentation(ids, {a: "x", b: "x"}, {}), m, np.arange(10) < 4
    )
    assert few == {}
    assert enough == set()


def stacked(num: int) -> Geometry:
    """`num` identical cameras on a plane at depth 2: every pixel sees itself."""
    k = np.array([[4.0, 0, 4], [0, 4.0, 2], [0, 0, 1]], np.float32)
    return Geometry(
        np.full((num, 4, 8), 2.0, np.float32),
        np.ones((num, 4, 8), np.float32),
        np.repeat(k[None], num, 0),
        np.repeat(np.eye(4, dtype=np.float32)[None], num, 0),
    )


def test_vote_fills_a_miss_and_ties_keep_own_label() -> None:
    """A pixel two other views label takes it; with one vote each, its own id stays."""
    ids = np.full((3, 4, 8), NO_INSTANCE, np.int32)
    x, y = 0, ID_STRIDE
    ids[1, 1, 3] = ids[2, 1, 3] = x
    ids[0, 2, 5], ids[1, 2, 5] = x, y
    out = voted(Segmentation(ids, {x: "x", y: "y"}, {}), stacked(3)).instance_ids
    assert out[0, 1, 3] == x
    assert out[0, 2, 5] == x
    assert out[1, 2, 5] == y
    assert out[0, 0, 0] == NO_INSTANCE
