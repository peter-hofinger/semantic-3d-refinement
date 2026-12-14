import numpy as np

from experiments.scripts.e130c_scannetpp import VAGUE_NAME
from experiments.scripts.e130e_vocabulary import RULES, grouping, left_out, readings
from src.segmentation.base import NO_INSTANCE
from tests.test_e130a_label_errors import BOXES, SHAPE, perfect, truth


def test_grouping_joins_classes_sharing_a_named_nyu40_class_only() -> None:
    """A shared NYU40 class groups; a shared catch-all or a missing entry does not."""
    things = frozenset({"chair", "office chair", "mouse", "laptop", "marker", "tv"})
    table = {
        "chair": "chair",
        "office chair": "chair",
        "mouse": "otherprop",
        "laptop": "otherprop",
        "tv": "television",
    }
    out = grouping(things, table)
    assert out == {
        "chair": "chair",
        "office chair": "chair",
        "mouse": "mouse",
        "laptop": "laptop",
        "marker": "marker",
        "tv": "tv",
    }


def test_identity_groups_read_as_strict() -> None:
    """With no group of two, the grouped reading equals the strict one."""
    group = {c: c for c, _ in BOXES.values()}
    scores, gone = readings(perfect(), truth(), cloud(), group)
    assert scores[RULES[0]] == scores[RULES[1]] == scores[RULES[2]]
    assert gone == []


def test_grouping_turns_a_synonym_confusion_into_a_right_object() -> None:
    """Chair read as office chair: wrong strictly, right once both are one group."""
    ids, classes = perfect()
    labels = (ids, classes | {10: "office chair"})
    group = {c: c for c, _ in BOXES.values()} | {"office chair": "chair"}
    scores, _ = readings(labels, truth(), cloud(), group)
    assert scores[RULES[0]]["outcomes"]["wrong class"] == 1
    assert scores[RULES[1]]["outcomes"]["wrong class"] == 0
    assert (
        scores[RULES[1]]["scores"]["none"] == scores[RULES[1]]["scores"]["true labels"]
    )


def test_left_out_drops_only_objects_on_vague_true_objects() -> None:
    """An object on a vague true object turns vague; one on no label stays."""
    true, names, valid = truth()
    names = names | {2: VAGUE_NAME}
    ids, classes = perfect()
    ids = ids.copy()
    ids[:, 60:, :] = 13
    true = true.copy()
    true[:, 60:, :] = NO_INSTANCE
    (_, out), gone = left_out((ids, classes | {13: "box"}), (true, names, valid))
    assert gone == [12]
    assert out[12] == VAGUE_NAME
    assert out[13] == "box"
    assert out[10] == classes[10]


def cloud() -> np.ndarray:
    """A plane of points one per pixel, 1 cm apart, the same in every view."""
    r, c = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[2]), indexing="ij")
    plane = np.stack([0.01 * c, 0.01 * r, np.zeros_like(r, float)], axis=-1)
    return np.broadcast_to(plane, (*SHAPE, 3)).astype(np.float64)
