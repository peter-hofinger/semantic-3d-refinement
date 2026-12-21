"""E152l's gates: small children always absorbed, each gate decides only the rest."""

import numpy as np

from experiments.scripts.e152l_gate import gates, view_of


def test_small_children_are_always_absorbed() -> None:
    """Under 500 px every arm but off absorbs; above it each gate decides."""
    p = {
        "px": np.array([100, 600, 800, 2000]),
        "y": np.array([1, 0, 1, 0]),
        "logit": np.array([5.0, -5.0, 5.0, 5.0]),
    }
    g = gates(p, 0.0, {"1": "part", "2": "separate", "3": "separate"})
    assert g["off"].tolist() == [False] * 4
    assert g["on"].tolist() == [True] * 4
    assert g["size only"].tolist() == [True, False, False, False]
    assert g["true gate"].tolist() == [True, True, False, True]
    assert g["D(A+B) gate"].tolist() == [True, True, False, False]
    assert g["SoM gate"].tolist() == [True, True, False, False]


def test_unanswered_pairs_are_absorbed() -> None:
    """A large pair without a VLM verdict is absorbed, as absorb on would."""
    p = {"px": np.array([900]), "y": np.array([1]), "logit": np.array([0.0])}
    assert gates(p, 0.0, {})["SoM gate"].tolist() == [True]


def test_view_prefers_views_with_the_host() -> None:
    """The child's largest view among those showing the host wins."""
    ids = np.zeros((3, 4, 4), np.int64)
    ids[0, :3, :3] = 1
    ids[1, :2, :2] = 1
    ids[1, 3, 3] = 2
    ids[2, 0, 0] = 1
    assert view_of(ids, 1, 2) == 1
    assert view_of(ids, 1, 7) == 0
