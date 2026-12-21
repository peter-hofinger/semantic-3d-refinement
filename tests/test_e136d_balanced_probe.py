"""E136d's class weights, table counts and lambda choice, on hand-made objects."""

import numpy as np
import pytest

from experiments.scripts.e130c_scannetpp import BENCH
from experiments.scripts.e136a_pooled import fit, predict
from experiments.scripts.e136d_balanced_probe import (
    FOLDS,
    LAMBDAS,
    as_rows,
    classes,
    counted,
    nested,
    weights,
)
from experiments.scripts.e141a_probe_readouts import Table
from src.evaluation.labeled import iou_counts


def test_weights_interpolate_between_area_and_equal_classes() -> None:
    """p = 0 keeps the areas; p = 1 gives each class 1, split by area inside it."""
    y, area = ["wall", "cup", "wall", "cup"], np.array([300.0, 1.0, 100.0, 3.0])
    assert weights(y, area, 0.0).tolist() == area.tolist()
    assert np.allclose(weights(y, area, 1.0), [0.75, 0.25, 0.25, 0.75])
    assert np.allclose(weights(y, area, 0.5) ** 2, area * weights(y, area, 1.0))


def test_equal_weights_name_a_small_class_that_area_weights_give_up() -> None:
    """1-D, wall N(0, 1), cup N(2, 1), lambda strong: only p = 1 puts x = 2 in cup."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (400, 1)), rng.normal(2, 1, (40, 1))])
    y = ["wall"] * 400 + ["cup"] * 40
    area = np.array([100.0] * 400 + [1.0] * 40)
    at = np.array([[2.0]])
    assert predict(fit(x, y, weights(y, area, 0.0), 1e-2), at) == ["wall"]
    assert predict(fit(x, y, weights(y, area, 1.0), 1e-2), at) == ["cup"]


@pytest.mark.skipif(not BENCH.exists(), reason="ScanNet++ metadata not downloaded")
def test_counted_equals_the_scorer() -> None:
    """Random points under named objects: the table's counts are `iou_counts`."""
    rng = np.random.default_rng(1)
    used = ["chair", "table", "wall"]
    names = ["chair", "wall", "otherprop", "table", "chair"]
    truth = rng.integers(0, 3, 2000)
    on = rng.integers(0, 6, 2000)  # 5: on no object
    column = [classes().index(c) for c in used]
    under = np.zeros((5, len(classes())), np.int64)
    np.add.at(under, (on[on < 5], np.array(column)[truth[on < 5]]), 1)
    total = np.bincount(np.array(column)[truth], minlength=len(classes()))
    mine = np.array([0, 2, 3, 1, 0, 3])[on]
    want = iou_counts(truth, mine, used)
    assert counted(Table(under, total), names) == {
        c: {k: want[c][k] for k in ("intersection", "union")} for c in used
    }


def test_nested_lambda_ignores_the_fold_it_is_used_on() -> None:
    """Only fold 0 prefers the last lambda, strongly: its own choice must not see it."""

    def hits(n: int) -> dict:
        return {"chair": {"intersection": n, "union": 1000}}

    counts = [
        {
            f"arm {lam}": hits(
                (900 if lam == LAMBDAS[-1] else 0)
                if i % FOLDS == 0
                else (100 if lam == LAMBDAS[0] else 0)
            )
            for lam in LAMBDAS
        }
        for i in range(2 * FOLDS)
    ]
    got = nested(as_rows(counts), "arm")
    assert got[0] == got[FOLDS] == LAMBDAS[0]
    assert got[1:FOLDS] == [LAMBDAS[-1]] * (FOLDS - 1)
