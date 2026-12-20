"""E136b's targets, vocabulary and scene interval, on hand-made labels."""

import numpy as np
import pytest

from experiments.scripts.e130c_scannetpp import BENCH, STUFF, benchmark, vocabulary
from experiments.scripts.e136b_scannetpp_probe import interval, voted


def test_voted_leaves_out_objects_mainly_on_unnamed_pixels() -> None:
    """Object 0: 3 px unnamed, 2 px chair. All pixels: no class; named ones: chair."""
    ids = np.zeros((1, 1, 6), np.int64)
    ids[0, 0, 5] = 1
    true = np.array([[[7, 7, 7, 4, 4, 5]]])
    names = {4: "chair", 5: "table"}
    every = np.ones(ids.shape, bool)
    assert voted(ids, true, names, every) == {1: "table"}
    assert voted(ids, true, names, np.isin(true, [4, 5])) == {0: "chair", 1: "table"}


@pytest.mark.skipif(not BENCH.exists(), reason="ScanNet++ metadata not downloaded")
def test_benchmark_names_map_to_themselves() -> None:
    """Scoring maps the probe's benchmark names again, so that must change nothing."""
    remap, things = vocabulary()
    names = dict(enumerate(sorted(things | STUFF)))
    assert benchmark(names, remap, things) == names


def row(better: int) -> dict:
    """A scene of 10 chair points; current hits 5, the arm hits 5 + better."""
    return {
        "arms": {
            k: {"iou_counts": {"chair": {"intersection": n, "union": 10}}}
            for k, n in (("current", 5), ("arm", 5 + better))
        }
    }


def test_interval_of_a_constant_gain_is_that_gain() -> None:
    """Every scene gains 0.2, so every resample does."""
    assert np.allclose(interval([row(2)] * 6, "arm"), 0.2)


def test_interval_of_a_mixed_gain_spans_the_scenes() -> None:
    """Gains -0.2 and 0.4 average 0.1; the interval holds it and stays between them."""
    low, high = interval([row(-2), row(4)] * 4, "arm")
    assert -0.2 <= low < 0.1 < high <= 0.4
