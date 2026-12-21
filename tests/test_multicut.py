"""The multicut solver recovers planted clusters where greedy union-find merges them."""

import numpy as np

from src.segmentation.multicut import gaec, joined_weight, kernighan_lin, multicut


def greedy(nodes: int, weights: dict[tuple[int, int], float]) -> list[int]:
    """Union-find over positive edges, strongest first: the Link-A rule."""
    parent = list(range(nodes))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for (a, b), w in sorted(weights.items(), key=lambda x: -x[1]):
        if w > 0:
            parent[root(b)] = root(a)
    return [root(i) for i in range(nodes)]


def same_partition(a: list[int], b: list[int]) -> bool:
    """Whether two labelings induce the same partition."""
    pairs = [(x, y) for x in range(len(a)) for y in range(x + 1, len(a))]
    return all((a[x] == a[y]) == (b[x] == b[y]) for x, y in pairs)


def test_chain_cannot_join_two_repelling_nodes() -> None:
    """a-b and b-c attract, a-c repels strongly: the optimum keeps a and c apart."""
    w = {(0, 1): 2.0, (1, 2): 1.0, (0, 2): -5.0}
    labels = multicut(3, w)
    assert labels[0] == labels[1] != labels[2]
    assert len(set(greedy(3, w))) == 1


def test_planted_clusters_with_noisy_cross_edges() -> None:
    """Two 6-node clusters, dense inner attraction, a few false positive cross links."""
    rng = np.random.default_rng(0)
    truth = [0] * 6 + [1] * 6
    w: dict[tuple[int, int], float] = {}
    for a in range(12):
        for b in range(a + 1, 12):
            if truth[a] == truth[b]:
                w[a, b] = float(rng.uniform(0.5, 2.0))
            else:
                w[a, b] = float(rng.uniform(-2.0, -0.5))
    w[0, 6], w[2, 9] = 3.0, 2.5
    labels = multicut(12, w)
    assert same_partition(labels, truth)
    assert len(set(greedy(12, w))) == 1
    assert joined_weight(labels, w) >= joined_weight(truth, w) - 1e-9


def test_exclusive_nodes_never_join() -> None:
    """Two masks of one view stay apart even when a third attracts both strongly."""
    w = {(0, 1): 5.0, (1, 2): 5.0}
    labels = multicut(3, w, exclusive=[0, 1, 0])
    assert labels[0] != labels[2]
    assert joined_weight(labels, w) == 5.0


def test_kernighan_lin_repairs_a_bad_start() -> None:
    """A node put in the wrong cluster is moved back; an all-negative node leaves
    (nodes 1 and 2 share no edge, so they may stay together)."""
    w = {(0, 1): 1.0, (2, 3): 1.0, (1, 2): -1.0, (0, 2): -1.0}
    assert same_partition(kernighan_lin([0, 0, 0, 1], w), [0, 0, 1, 1])
    lone = kernighan_lin([0, 0, 0], {(0, 1): -1.0, (0, 2): -1.0})
    assert same_partition(lone, [0, 1, 1])


def test_gaec_stops_at_no_positive_edge() -> None:
    """Without positive edges every node stays alone."""
    assert gaec(3, {(0, 1): -1.0, (1, 2): 0.0}) == [0, 1, 2]
