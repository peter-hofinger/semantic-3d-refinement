"""Minimum cost multicut (correlation clustering) of a weighted graph, solved on CPU.

Given weights w_e on the edges of a graph, a multicut partitions the nodes so that the
joined weight sum_{e inside a cluster} w_e is maximal, i.e. the cut weight is minimal
(Bansal et al. 2004, "Correlation clustering"). A positive weight is evidence that two
nodes belong together, a negative one that they do not; unlike greedy union-find, a
cluster pays for every negative edge inside it, so a chain of positive links cannot
pull together two nodes that strongly repel. Nodes with the same `exclusive` label (two
masks of one view) may never share a cluster. The problem is NP-hard; two standard
heuristics:

- greedy additive edge contraction (GAEC, Keuper et al. 2015): repeatedly contract the
  edge of largest positive weight between two compatible clusters, summing the weights
  of parallel edges, until none is positive;
- Kernighan-Lin style moves (Kernighan and Lin 1970): move single nodes to the
  neighbouring compatible cluster, or a new one, that most increases the joined weight,
  until no move gains.
"""

import heapq
from collections import defaultdict

Edges = dict[tuple[int, int], float]
TOLERANCE = 1e-12  # a move must gain more than rounding


def _checked(nodes: int, weights: Edges, exclusive: list[int] | None) -> list[int]:
    """Validate the input; one exclusive label per node (all distinct if None)."""
    assert nodes >= 0, nodes  # noqa: S101
    assert all(0 <= a < b < nodes for a, b in weights), "edges must be (a, b), a < b"  # noqa: S101
    assert all(abs(w) < float("inf") for w in weights.values()), "weights: finite"  # noqa: S101
    exclusive = list(range(nodes)) if exclusive is None else exclusive
    assert len(exclusive) == nodes, (len(exclusive), nodes)  # noqa: S101
    return exclusive


def _adjacency(weights: Edges) -> dict[int, dict[int, float]]:
    """Symmetric neighbour -> weight maps."""
    adjacent: dict[int, dict[int, float]] = defaultdict(dict)
    for (a, b), w in weights.items():
        adjacent[a][b] = w
        adjacent[b][a] = w
    return adjacent


def _relabelled(labels: list[int]) -> list[int]:
    """Labels renumbered 0, 1, ... in order of first appearance."""
    new: dict[int, int] = {}
    return [new.setdefault(x, len(new)) for x in labels]


def gaec(nodes: int, weights: Edges, exclusive: list[int] | None = None) -> list[int]:
    """Cluster label per node from greedy additive edge contraction."""
    exclusive = _checked(nodes, weights, exclusive)
    adjacent = _adjacency(weights)
    members = {i: {exclusive[i]} for i in range(nodes)}
    inside = {i: [i] for i in range(nodes)}
    heap = [(-w, a, b) for (a, b), w in weights.items() if w > 0]
    heapq.heapify(heap)
    while heap:
        w, a, b = heapq.heappop(heap)
        stale = a not in members or b not in members or adjacent[a].get(b) != -w
        if stale or members[a] & members[b]:
            continue
        if len(adjacent[a]) < len(adjacent[b]):
            a, b = b, a
        for c, x in adjacent.pop(b).items():
            del adjacent[c][b]
            if c != a:
                adjacent[a][c] = adjacent[a].get(c, 0.0) + x
                adjacent[c][a] = adjacent[a][c]
                if adjacent[a][c] > 0:
                    heapq.heappush(heap, (-adjacent[a][c], min(a, c), max(a, c)))
        members[a] |= members.pop(b)
        inside[a] += inside.pop(b)
    owner = [0] * nodes
    for root, nodes_in in inside.items():
        for i in nodes_in:
            owner[i] = root
    return _relabelled(owner)


def kernighan_lin(
    labels: list[int],
    weights: Edges,
    exclusive: list[int] | None = None,
    rounds: int = 100,
) -> list[int]:
    """Labels improved by single-node moves until no move raises the joined weight."""
    exclusive = _checked(len(labels), weights, exclusive)
    labels = list(labels)
    adjacent = _adjacency(weights)
    taken: dict[int, set[int]] = defaultdict(set)
    for i, c in enumerate(labels):
        assert exclusive[i] not in taken[c], "the start joins two exclusive nodes"  # noqa: S101
        taken[c].add(exclusive[i])
    fresh = max(labels, default=-1) + 1
    for _ in range(rounds):
        moved = False
        for i in range(len(labels)):
            gain: dict[int, float] = defaultdict(float)
            for j, w in adjacent[i].items():
                gain[labels[j]] += w
            here = gain.get(labels[i], 0.0)
            options = [
                (g, c)
                for c, g in gain.items()
                if c != labels[i] and exclusive[i] not in taken[c]
            ]
            best, target = max(options, default=(0.0, fresh))
            if best <= 0.0:
                best, target = 0.0, fresh
            if best - here > TOLERANCE:
                taken[labels[i]].discard(exclusive[i])
                labels[i] = target
                taken[target].add(exclusive[i])
                fresh += target == fresh
                moved = True
        if not moved:
            break
    return _relabelled(labels)


def joined_weight(labels: list[int], weights: Edges) -> float:
    """Sum of the weights of edges inside clusters: the objective, maximized."""
    return sum(w for (a, b), w in weights.items() if labels[a] == labels[b])


def multicut(
    nodes: int, weights: Edges, exclusive: list[int] | None = None
) -> list[int]:
    """GAEC followed by Kernighan-Lin moves; exclusive nodes never share a cluster."""
    labels = kernighan_lin(gaec(nodes, weights, exclusive), weights, exclusive)
    exclusive = _checked(nodes, weights, exclusive)
    seen = {(labels[i], exclusive[i]) for i in range(nodes)}
    assert len(seen) == nodes, "two exclusive nodes share a cluster"  # noqa: S101
    return labels
