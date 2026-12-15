import numpy as np

from experiments.scripts.e130a_label_errors import fix_merged
from experiments.scripts.e130f_merges import (
    ARMS,
    CLEAN,
    KINDS,
    kind,
    kinds,
    merged_objects,
    scene,
)
from tests.test_e130a_label_errors import perfect, same, truth
from tests.test_e130e_vocabulary import cloud


def merged() -> tuple[np.ndarray, dict[int, str]]:
    """The table read as part of the chair."""
    ids, classes = perfect()
    return np.where(ids == 11, 10, ids), {i: c for i, c in classes.items() if i != 11}


def bled() -> tuple[np.ndarray, dict[int, str]]:
    """The chair also covers half of the table, which is still found on its own."""
    ids, classes = perfect()
    ids = ids.copy()
    ids[:, 4:28, 34:46] = 10
    return ids, classes


def test_flags_off_keep_e130a_merged_fix() -> None:
    """Without flags the piece keeps the merger's class, as in E130a."""
    ids, classes = fix_merged(merged(), truth())
    assert sorted(classes.values()) == ["chair", "chair", "lamp"]
    assert not same((ids, classes))


def test_named_merged_fix_rebuilds_a_merge() -> None:
    """With the true class, cutting a merged object apart gives the true labels."""
    assert same(fix_merged(merged(), truth(), named=True))
    assert same(ARMS[CLEAN](merged(), truth()))


def test_lost_only_leaves_a_found_object_alone() -> None:
    """A share of a found object is cut by default, not with lost_only."""
    labels = bled()
    assert len(fix_merged(labels, truth())[1]) == len(labels[1]) + 1
    assert fix_merged(labels, truth(), lost_only=True)[1] == labels[1]


def test_kinds_and_merged_counts() -> None:
    """A merge gives a lost piece of the wrong class; bleed a found one."""
    assert [kind(p) for p in kinds(merged(), truth())] == [KINDS[1]]
    assert [kind(p) for p in kinds(bled(), truth())] == [KINDS[3]]
    assert merged_objects(merged(), truth()) == (1, 1)
    assert merged_objects(bled(), truth()) == (0, 0)


def test_scene_scores_clean_fix_and_leave_one_out_as_true_labels() -> None:
    """On a merge the clean fix and all-but-merged both reach the true labels' score."""
    out = scene(merged(), truth(), cloud())
    best = out["scores"]["true labels"]
    assert out["scores"][CLEAN] == best
    assert out["scores"]["all but merged"] == best
    assert out["scores"]["merged"] != best
    assert out["merged"] == out["merged with a piece"] == 1
