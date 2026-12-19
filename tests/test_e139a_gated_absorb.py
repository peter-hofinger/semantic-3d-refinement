import numpy as np

from experiments.scripts.e136a_pooled import patch_pooled
from experiments.scripts.e139a_gated_absorb import agreeing, member_mean, shares


def test_member_mean_equals_pooling_the_joined_object() -> None:
    rng = np.random.default_rng(0)
    tokens = rng.normal(size=(4, 6, 5))
    parts = rng.integers(0, 4, size=(12, 18))
    lookup = np.array([0, 1, 0, 1])
    sums, counts = patch_pooled(tokens, parts, [0, 1, 2, 3])
    want, total = patch_pooled(tokens, lookup[parts], [0, 1])
    ids, got = member_mean(sums / counts[:, None], counts, lookup.tolist())
    assert ids == [0, 1]
    np.testing.assert_allclose(got, want / total[:, None])


def test_gate_joins_only_pairs_with_one_name() -> None:
    names = {0: "table", 1: "table", 2: "book", 3: "chair"}
    assert agreeing({1: 0, 2: 0, 3: 0}, names) == [(0, 1)]


def test_shares_count_joined_pairs_per_kind() -> None:
    pairs = [
        {"kind": "piece", "joined": True, "pixels": 5000, "true": ["table", "table"]},
        {"kind": "piece", "joined": False, "pixels": 9, "true": ["", ""]},
        {"kind": "object", "joined": False, "pixels": 9, "true": ["book", "table"]},
    ]
    got = shares(pairs)
    assert got["piece"] == [1, 2]
    assert got["piece, labelled"] == [1, 1]
    assert got["piece, >= 1000 px"] == [1, 1]
    assert got["object"] == [0, 1]
    assert got["other"] == [0, 0]
