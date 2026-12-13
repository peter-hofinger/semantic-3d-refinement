import numpy as np
import pytest

from experiments.scripts.e130a_label_errors import (
    FIXES,
    fix_all,
    fix_bleed,
    fix_class,
    fix_extras,
    fix_incomplete,
    fix_merged,
    fix_missed,
    fix_split,
    fix_split_views,
    outcomes,
)
from src.evaluation.reader import accuracy, answers, objects, summary
from src.loaders.ground_truth import STUFF_BASE
from src.segmentation.base import NO_INSTANCE, count_pairs

WALL = STUFF_BASE + 1
SHAPE = (3, 64, 64)
BOXES = {
    0: ("chair", np.s_[:, 4:28, 4:28]),
    1: ("table", np.s_[:, 4:28, 34:58]),
    2: ("lamp", np.s_[:, 34:58, 4:58]),
}


def truth() -> tuple[np.ndarray, dict[int, str], np.ndarray]:
    """Three boxes on a wall, seen whole in three views."""
    ids = np.full(SHAPE, WALL, np.int32)
    for i, (_, box) in BOXES.items():
        ids[box] = i
    names = {i: c for i, (c, _) in BOXES.items()} | {WALL: "wall"}
    return ids, names, np.ones(SHAPE, bool)


def perfect() -> tuple[np.ndarray, dict[int, str]]:
    """Predicted labels equal to the truth, with other ids and no wall."""
    ids = truth()[0]
    out = np.where(ids == WALL, NO_INSTANCE, ids + 10).astype(np.int32)
    return out, {i + 10: c for i, (c, _) in BOXES.items()}


def same(labels: tuple[np.ndarray, dict[int, str]]) -> bool:
    """The labels name the true objects one to one, with their classes, and no more."""
    ids, classes = labels
    true, names, _ = truth()
    a, b, _ = count_pairs(ids.ravel(), true.ravel())
    pairs = {(p, g) for p, g in zip(a.tolist(), b.tolist(), strict=True)}
    things = {(p, g) for p, g in pairs if g != WALL}
    return (
        all(p == NO_INSTANCE for p, g in pairs if g == WALL)
        and len({p for p, _ in things}) == len(things) == len(BOXES)
        and all(p != NO_INSTANCE for p, _ in things)
        and all(classes.get(p) == names[g] for p, g in things)
    )


def test_every_fix_leaves_perfect_labels_unchanged() -> None:
    labels = perfect()
    assert same(labels)
    for fix in [*FIXES.values(), fix_all]:
        assert same(fix(labels, truth())), fix.__name__
    assert outcomes(labels, truth())["right"] == len(BOXES)


@pytest.mark.parametrize(
    ("corrupt", "error", "fix"),
    [
        (lambda i, c: (i, c | {11: "desk"}), "wrong class", fix_class),
        (lambda i, c: (np.where(i == 12, NO_INSTANCE, i), c), "missed", fix_missed),
        (
            lambda i, c: (np.where(i == 11, 10, i), c),
            "merged into another",
            lambda x, t: fix_class(fix_merged(x, t), t),
        ),
        (
            lambda i, c: (
                np.where((i == 10) & (np.arange(3) == 2)[:, None, None], 20, i),
                c | {20: "chair"},
            ),
            "split across views",
            fix_split_views,
        ),
        (
            lambda i, c: (
                np.where((i == 10) & (np.arange(64) < 16)[None, None], 20, i),
                c | {20: "chair"},
            ),
            "split in a view",
            fix_split,
        ),
    ],
)
def test_each_fix_recovers_its_own_corruption(corrupt, error, fix) -> None:  # noqa: ANN001
    labels = corrupt(*perfect())
    assert not same(labels)
    assert outcomes(labels, truth())[error] == 1
    assert same(fix(labels, truth()))
    assert same(fix_all(labels, truth()))


def test_a_split_inside_a_view_is_not_joined_as_one_across_views() -> None:
    ids, classes = perfect()
    ids = np.where((ids == 10) & (np.arange(64) < 16)[None, None], 20, ids)
    labels = (ids, classes | {20: "chair"})
    assert not same(fix_split_views(labels, truth()))


def test_extras_bleed_and_holes_are_repaired() -> None:
    ids, classes = perfect()
    extra = ids.copy()
    extra[:, 58:64, :] = 30
    assert outcomes((extra, classes | {30: "chair"}), truth())["extra objects"] == 1
    assert same(fix_extras((extra, classes | {30: "chair"}), truth()))
    bled = ids.copy()
    bled[:, 28:30, 4:28] = 10
    assert same(fix_bleed((bled, classes), truth()))
    holed = np.where((ids == 10) & (np.arange(64) < 16)[None, None], -1, ids)
    assert same(fix_incomplete((holed, classes), truth()))


def test_the_reader_scores_the_truth_perfectly_and_a_known_miss() -> None:
    true, names, valid = truth()
    cloud = np.random.default_rng(0).normal(size=(*SHAPE, 3))
    for i, (_, box) in BOXES.items():
        cloud[box] += 3 * i
    real = objects(true, names, cloud, valid)
    assert summary([answers(real, real)]) == {
        "count": 100.0,
        "size": 100.0,
        "distance": 100.0,
        "mean": 100.0,
    }
    assert accuracy(0.78, 1.0) == pytest.approx(0.6)
    gone = {c: v for c, v in real.items() if c != "lamp"}
    assert np.mean(answers(real, gone)["count"]) == pytest.approx(2 / 3)


def test_extras_are_binned_by_what_the_truth_has_under_them() -> None:
    from experiments.scripts.e130b_extras import extras  # noqa: PLC0415

    true, names, valid = truth()
    true = true.copy()
    true[:, 58:64, :32] = NO_INSTANCE
    true[:, 58:64, 32:] = 7
    names = names | {7: "otherprop"}
    ids, classes = perfect()
    ids = ids.copy()
    ids[:, 58:64, :32] = 30
    ids[:, 58:64, 32:] = 31
    ids[:, 30:34, :] = 32
    labels = (ids, classes | {30: "lamp", 31: "box", 32: "shelves"})
    assert sorted(extras(labels, (true, names, valid))) == [
        ("no label", "lamp"),
        ("vague class", "box"),
        ("wall / floor / ceiling", "shelves"),
    ]
