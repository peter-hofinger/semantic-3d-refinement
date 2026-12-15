import numpy as np

from experiments.scripts.e130h_absorb import ARMS, kinds, summary
from tests.test_e130a_label_errors import BOXES, perfect, truth


def test_absorbed_objects_are_told_apart_by_their_true_object() -> None:
    """The chair is another true object (lost); a strip of the table is a piece."""
    ids, classes = perfect()
    ids = ids.copy()
    table = next(p for p, c in classes.items() if c == "table")
    chair = next(p for p, c in classes.items() if c == "chair")
    strip = max(classes) + 1
    ids[BOXES[1][1]][:, :4] = strip  # a strip of the table, named desk
    before = (ids, classes | {strip: "desk"})
    pairs = {chair: (table, 0.6, 0.05), strip: (table, 0.9, 0.2)}
    got = {a["own"]: a for a in kinds(before, pairs, truth())}
    assert got["chair"]["kind"] == "object"
    assert got["desk"]["kind"] == "piece"
    assert (got["desk"]["host"], got["desk"]["share"], got["desk"]["ratio"]) == (
        "table",
        0.9,
        0.2,
    )


def test_summary_averages_scene_means() -> None:
    """Two scenes: each metric and reader rule is the mean over scenes."""

    def row(v: float) -> dict:
        arm = {
            "metrics": dict.fromkeys(("pq", "pq_th", "ap", "miou"), v),
            "reader": {
                r: {"scores": {"q": [v, v]}} for r in ("strict", "grouped + extras")
            },
        }
        return {"arms": dict.fromkeys(ARMS, arm)}

    got = summary([row(0.2), row(0.4)])
    assert set(got) == set(ARMS)
    assert np.isclose(got["off"]["pq"], 0.3)
