"""E171a's counts, pooled mIoU, intervals and choice of lambda, on hand-made tables."""

import numpy as np

from experiments.scripts import e134a_naming
from experiments.scripts.e59a_pq_loss import EVALUATED
from experiments.scripts.e141a_probe_readouts import Table
from experiments.scripts.e171a_hypersim_balance import (
    FOLDS,
    by_volume,
    counted,
    grown,
    interval,
    nested,
    pooled,
)
from src.evaluation.labeled import iou_counts


def test_pooled_equals_the_scorer_over_rooms() -> None:
    """Random points under named objects: the counts and mIoU are the scorer's."""
    rng = np.random.default_rng(0)
    used = ["chair", "table", "wall"]
    column = np.array([EVALUATED.index(c) for c in used])
    names = ["chair", "wall", "table", "chair"]
    tables, rows = [], []
    for _ in range(3):
        truth, on = rng.integers(0, 3, 500), rng.integers(0, 5, 500)  # 4: no object
        under = np.zeros((4, len(EVALUATED)), np.int64)
        np.add.at(under, (on[on < 4], column[truth[on < 4]]), 1)
        total = np.bincount(column[truth], minlength=len(EVALUATED))
        tables.append(Table(under, total))
        mine = np.array([0, 2, 1, 0, 3])[on]
        rows.append({"arms": {"x": {"iou_counts": iou_counts(truth, mine, used)}}})
    counts = counted(tables, [names] * 3)
    for c, row in zip(counts, rows, strict=True):
        want = row["arms"]["x"]["iou_counts"]
        assert c[0, column].tolist() == [want[k]["intersection"] for k in used]
        assert c[1, column].tolist() == [want[k]["union"] for k in used]
    assert np.isclose(pooled(counts.sum(0)), e134a_naming.pooled(rows, "x"))


def test_interval_holds_a_constant_gain_and_no_gain() -> None:
    """Rooms that all gain .1 have the interval [.1, .1]; equal arms have [0, 0]."""
    base = np.tile(np.array([[50], [100]]), (8, 1, 1))
    arm = np.tile(np.array([[60], [100]]), (8, 1, 1))
    assert np.allclose(interval(arm, base), (0.1, 0.1))
    assert interval(base, base) == (0.0, 0.0)


def test_nested_lambda_ignores_the_fold_it_is_used_on() -> None:
    """Only fold 0 prefers lambda 1, strongly: its own choice must not see it."""
    fold = np.arange(2 * FOLDS) % FOLDS
    hits = {1.0: np.where(fold == 0, 900, 0), 0.1: np.where(fold == 0, 0, 100)}
    grid = {
        k: np.stack([h, np.full_like(h, 1000)], 1)[..., None] for k, h in hits.items()
    }
    assert nested(grid) == [0.1] + [1.0] * (FOLDS - 1)


def test_grid_grows_only_at_a_chosen_end() -> None:
    """One step of ten at the end that was chosen, none for an inner choice."""
    assert grown((0.1, 1.0, 10.0), [1.0, 1.0]) == (0.1, 1.0, 10.0)
    assert np.allclose(grown((0.1, 1.0, 10.0), [0.1, 1.0]), (0.01, 0.1, 1.0, 10.0))
    assert np.allclose(grown((0.1, 1.0, 10.0), [10.0]), (0.1, 1.0, 10.0, 100.0))


def test_folds_by_volume_split_no_volume_and_stay_even() -> None:
    """Rooms of one volume share a fold; ten equal volumes fill the folds evenly."""
    rooms = [f"ai_{v:03d}_{k:03d}_cam_00" for v in range(10) for k in range(3)]
    folds = by_volume(rooms)
    assert all(len(set(folds[i : i + 3])) == 1 for i in range(0, 30, 3))
    assert [folds.count(k) for k in range(FOLDS)] == [6] * FOLDS
