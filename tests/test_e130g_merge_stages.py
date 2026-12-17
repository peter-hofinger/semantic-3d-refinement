import numpy as np

from experiments.scripts.e130c_scannetpp import STAGES
from experiments.scripts.e130g_merge_stages import tally, traces
from src.segmentation.base import ID_STRIDE, NO_INSTANCE
from tests.test_e130a_label_errors import perfect, truth
from tests.test_e130f_merges import merged


def per_view(labels: tuple[np.ndarray, dict[int, str]]) -> tuple[np.ndarray, dict]:
    """The same objects as one mask per view, with view-local ids."""
    ids, classes = labels
    view = np.arange(len(ids))[:, None, None]
    out = np.where(ids == NO_INSTANCE, NO_INSTANCE, view * ID_STRIDE + ids)
    return out.astype(np.int32), {
        v * ID_STRIDE + p: c for v in range(len(ids)) for p, c in classes.items()
    }


def test_absorbed_merge_is_traced_to_the_last_step() -> None:
    """A table named right until the last step, then joined to the chair."""
    steps = [per_view(perfect()), perfect(), perfect(), merged()]
    [one] = traces(steps, truth())
    assert one["true"] == "table"
    assert one["lost at"] == STAGES[-1]
    assert one["found"] == one["right"] == [True, True, True, False]
    assert one["own class before"] == "table"
    assert (one["taker class"], one["taker on"]) == ("chair", "chair")
    assert one["unlabelled"] == 0
    rows = [{"objects": [one]}]
    assert tally(rows)[STAGES[-1]] == {
        "lost": 1,
        "own right before": 1,
        "taker same class as own": 0,
        "regained later": 0,
    }
    assert tally(rows)[STAGES[0]]["lost"] == 0


def test_merge_in_the_masks_has_no_own_object_before() -> None:
    """A mask covering chair and table in every view: lost at the first stage."""
    steps = [per_view(merged()), merged(), merged(), merged()]
    [one] = traces(steps, truth())
    assert one["lost at"] == STAGES[0]
    assert one["own class before"] is None
    assert one["found"] == [False] * len(STAGES)


def test_nothing_merged_traces_nothing() -> None:
    """True labels at every stage: no merged object."""
    assert traces([per_view(perfect()), *[perfect()] * 3], truth()) == []
