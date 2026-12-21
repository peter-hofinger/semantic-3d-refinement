"""E141a's table, ceilings and their order, against brute force and the real scorer."""

from itertools import product

import numpy as np

from experiments.scripts.e141a_probe_readouts import (
    Table,
    best_greedy,
    bound,
    greedy,
    joined,
    miou,
    parts,
)
from src.evaluation.labeled import iou_counts


def random_table(rng: np.random.Generator, objects: int, classes: int) -> Table:
    """Sparse counts plus points of each class that no object covers."""
    under = rng.integers(0, 30, (objects, classes)) * (
        rng.random((objects, classes)) < 0.5
    )
    return Table(under, under.sum(0) + rng.integers(1, 20, classes))


def every_miou(table: Table) -> list[float]:
    """The mIoU of every naming, unnamed objects included."""
    n, k = table.under.shape
    return [miou(table, np.array(p)) for p in product(range(k + 1), repeat=n)]


def test_parts_equal_the_scorers_counts() -> None:
    """Points drawn at random: the table's counts are `iou_counts` on the points."""
    rng = np.random.default_rng(0)
    k, objects = 4, 6
    truth = rng.integers(0, k + 1, 5000)  # k: void
    on = rng.integers(0, objects + 1, 5000)  # the last: on no object
    names = np.array([0, 1, 1, 3, k, 0])
    under = np.array([[((on == o) & (truth == c)).sum() for c in range(k)]
                      for o in range(objects)])  # fmt: skip
    table = Table(under, np.array([(truth == c).sum() for c in range(k)]))
    want = iou_counts(truth, np.append(names, k)[on], list("abcd"))
    inter, union = parts(table, names)
    assert inter.tolist() == [want[c]["intersection"] for c in "abcd"]
    assert union.tolist() == [want[c]["union"] for c in "abcd"]


def test_a_class_only_in_the_output_lowers_the_mean() -> None:
    """Object 0 named as the class no point has: IoUs 0 and 0 over two classes."""
    table = Table(np.array([[10, 0], [10, 0]]), np.array([20, 0]))
    assert miou(table, np.array([0, 0])) == 1
    assert miou(table, np.array([0, 1])) == 0.25


def test_greedy_is_a_naming_below_the_best_and_the_best_below_the_bound() -> None:
    """Brute force over every naming of 5 objects in 3 classes, 30 tables."""
    rng = np.random.default_rng(1)
    reached = 0
    for _ in range(30):
        table = random_table(rng, 5, 3)
        best = max(every_miou(table))
        starts = [np.full(5, 3), table.under.argmax(1)]
        got = miou(table, best_greedy(table, starts))
        assert got <= best + 1e-12 <= bound(table) + 2e-12
        reached += np.isclose(got, best)
    assert reached >= 24


def test_bound_is_exact_for_one_class() -> None:
    """With one class to name, the bound is the best subset's IoU, by brute force."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        under = rng.integers(0, 30, (6, 2))
        table = Table(under, under.sum(0) + 5)
        alone = [
            float(np.divide(*(a[0] for a in parts(table, np.array(p)))))
            for p in product((0, 2), repeat=6)
        ]
        other = [
            float(np.divide(*(a[1] for a in parts(table, np.array(p)))))
            for p in product((1, 2), repeat=6)
        ]
        assert np.isclose(bound(table), (max(alone) + max(other)) / 2)


def test_pure_objects_meet_the_bound() -> None:
    """Objects of one class each: naming them right reaches bound and greedy."""
    under = np.diag([10, 20, 30])
    table = Table(under, np.array([12, 20, 40]))
    right = np.arange(3)
    assert np.isclose(miou(table, right), bound(table))
    assert greedy(table, np.array([2, 0, 1])).tolist() == right.tolist()


def test_joined_pools_intersections_and_unions() -> None:
    """Pooled counts are the sums of the scenes' counts."""
    rng = np.random.default_rng(3)
    a, b = random_table(rng, 4, 3), random_table(rng, 2, 3)
    x, y = np.array([0, 1, 2, 3]), np.array([1, 0])
    both = parts(joined([a, b]), np.concatenate([x, y]))
    for k in range(2):
        assert (both[k] == parts(a, x)[k] + parts(b, y)[k]).all()
