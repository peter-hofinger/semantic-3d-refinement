"""E147a's choice of matches, on hand-made ones."""

import pytest
import torch

pytest.importorskip("resdba")

from resdba.matches import Matches

from experiments.scripts.e147a_optical_matches import kept, touching


def matches() -> Matches:
    """Three matches from view 0 into view 1."""
    ones = torch.tensor([[1.0, 0.0, 1.0]]).expand(3, 3)
    return Matches(
        torch.zeros(3, dtype=torch.long),
        torch.ones(3, dtype=torch.long),
        torch.tensor([[0, 0], [2, 1], [3, 1]]),
        torch.tensor([[3.4, 0.6], [0.0, 0.0], [5.0, 0.2]]).double(),
        ones.double(),
    )


def test_a_match_is_dropped_by_either_end() -> None:
    mask = torch.zeros(2, 2, 6, dtype=torch.bool)
    mask[0, 1, 2] = True  # the start of match 1
    mask[1, 1, 3] = True  # the rounded end of match 0
    drop = touching(matches(), mask)
    assert drop.tolist() == [True, True, False]
    left = kept(matches(), drop)
    assert len(left) == 1
    assert left.uv_i.tolist() == [[3, 1]]
