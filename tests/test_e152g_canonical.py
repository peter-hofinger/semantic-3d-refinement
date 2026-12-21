from itertools import pairwise

import numpy as np

from experiments.scripts.e152g_canonical import (
    clusters,
    count_error,
    false_merges,
    named_by,
    simulated,
    tidy,
)


def test_canonical_names_from_perfect_groups_count_exactly() -> None:
    """Perfect groups undo any naming noise; one false merge shows as an overcount."""
    labels = np.array(["chair"] * 4 + ["table"] * 2 + ["lamp"])
    names = simulated(labels, 0)
    perfect = np.unique(labels, return_inverse=True)[1]
    area = np.arange(len(labels), 0, -1)
    assert count_error(named_by(names, perfect, area), labels) == 0.0
    merged = perfect.copy()
    merged[labels == "table"] = merged[0]
    assert false_merges(merged, labels) > 0
    assert false_merges(perfect, labels) == 0.0
    assert count_error(named_by(list(labels), merged, area), labels) > 0


def test_average_linkage_cuts_are_nested_so_false_merges_grow_with_tau() -> None:
    """The CRC loss is non-decreasing in tau on random unit vectors."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels = rng.integers(0, 4, 30).astype(str)
    losses = [false_merges(clusters(x, t), labels) for t in np.linspace(0, 1.5, 31)]
    assert all(b >= a for a, b in pairwise(losses))
    assert losses[0] == 0.0


def test_tidy_turns_an_answer_into_a_name() -> None:
    """Article, case, punctuation and a plural s go."""
    assert tidy("The Office Chairs.") == "office chair"
    assert tidy("glass") == "glass"
