"""The best masks are the best, linking cannot beat them, and losses land on a step."""

from itertools import product

import numpy as np
import pytest

from experiments.scripts.e173a_lost_objects import (
    CAUSES,
    STEPS,
    band,
    best_choice,
    first_failure,
    last_failure,
    look_up,
    true_masks,
)
from src.evaluation.labeled import NONE, overlaps
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import ID_STRIDE, Segmentation

SHAPE = (4, 12, 12)
THING, OTHER, WALL = 5, 6, -2


def test_best_choice_equals_the_best_of_all_choices() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        view = np.repeat(np.arange(4), 3)
        inter = rng.integers(0, 30, 12)
        area = inter + rng.integers(0, 60, 12)
        size = int(inter.sum() + rng.integers(1, 40))
        every = [
            [3 * v + k for v, k in enumerate(pick) if k < 3]
            for pick in product(range(4), repeat=4)
        ]
        brute = max(inter[c].sum() / (size + (area - inter)[c].sum()) for c in every)
        iou, chosen = best_choice(size, view, inter, area)
        assert iou == pytest.approx(brute, abs=1e-12)
        assert np.bincount(view[chosen], minlength=4).max() <= 1


def test_a_view_whose_mask_hurts_is_left_out() -> None:
    view, inter, area = np.array([0, 1]), np.array([90, 10]), np.array([90, 500])
    iou, chosen = best_choice(100, view, inter, area)
    assert iou == pytest.approx(0.9)
    assert chosen.tolist() == [True, False]


def noisy(seed: int) -> tuple[np.ndarray, Segmentation, Segmentation]:
    """Random truth with void; per-view masks, and the same masks linked at random."""
    rng = np.random.default_rng(seed)
    true = rng.choice([NONE, WALL, THING, OTHER], SHAPE)
    local = np.where(
        rng.random(SHAPE) < 0.7, np.maximum(true, NONE), rng.integers(-1, 7, SHAPE)
    )
    view = np.arange(SHAPE[0])[:, None, None]
    masks = np.where(local >= 0, view * ID_STRIDE + local, NONE)
    order = np.stack([rng.permutation(7) for _ in view])
    linked = np.where(local >= 0, order[view, local], NONE)
    return (
        true,
        Segmentation(masks, dict.fromkeys(np.unique(masks[masks >= 0]).tolist(), "a")),
        Segmentation(linked, dict.fromkeys(range(7), "a")),
    )


def test_linked_masks_never_beat_the_best_choice() -> None:
    for seed in range(20):
        true, masks, linked = noisy(seed)
        bound = look_up(masks, true, [THING, OTHER], per_view=True)
        got = look_up(linked, true, [THING, OTHER], per_view=False)
        assert all(got[i][0] <= bound[i][0] + 1e-12 for i in got)


def test_iou_is_the_one_of_panoptic_quality() -> None:
    """Void pixels leave the segment's size, everything is one class."""
    true, _, linked = noisy(3)
    names = dict.fromkeys(range(7), "a")
    ov = overlaps(
        true.ravel(), dict.fromkeys((WALL, THING, OTHER), "a"),
        linked.instance_ids.ravel(), names,
    )  # fmt: skip
    got = look_up(linked, true, [THING, OTHER], per_view=False)
    for g in (THING, OTHER):
        every = [
            n / (ov.pred_size[q] - ov.pred_void.get(q, 0) + ov.gt_size[g] - n)
            for (q, h), n in ov.inter.items()
            if h == g
        ]
        assert got[g][0] == pytest.approx(max(every))


def test_true_masks_lose_nothing_at_the_first_step() -> None:
    rng = np.random.default_rng(1)
    ids = rng.choice([-2, -1, 3, 9, 1_000_004], SHAPE).astype(np.int32)
    depth = (rng.random(SHAPE) < 0.9).astype(np.float32)
    names = {3: "chair", 9: "table", 1_000_004: "wall"}
    masks = true_masks(GroundTruth(ids, depth, names), names)
    true = np.where(depth > 0, np.maximum(ids, NONE), NONE)
    got = look_up(masks, true, [3, 9], per_view=True)
    assert [got[i][0] for i in (3, 9)] == [1.0, 1.0]


@pytest.mark.parametrize(
    ("mine", "expected"),
    [
        ([1] * 2 + [2] * 8, CAUSES[0]),
        ([1] * 2 + [3] * 8, CAUSES[1]),
        ([3] * 10, CAUSES[1]),
        ([1] * 2 + [NONE] * 8, CAUSES[2]),
        ([1] * 10, CAUSES[3]),
    ],
)
def test_the_largest_loss_is_the_cause(mine: list[int], expected: str) -> None:
    """Ten pixels of the object, then thirty of another thing."""
    true = np.array([THING] * 10 + [OTHER] * 30).reshape(1, 1, -1)
    rest = [1] * 30 if expected == CAUSES[3] else [NONE] * 20 + [3] * 10
    seg = Segmentation(
        np.array(mine + rest).reshape(1, 1, -1), {1: "chair", 2: "table", 3: "wall"}
    )
    assert look_up(seg, true, [THING], per_view=False)[THING][1] == expected


def test_losses_land_on_a_step() -> None:
    cases = [
        ([0.9, 0.9, 0.9, 0.9, 0.9], None, None),
        ([0.4, 0.3, 0.6, 0.6, 0.6], None, None),
        ([0.4, 0.3, 0.3, 0.3, 0.3], STEPS[0], STEPS[0]),
        ([0.9, 0.3, 0.6, 0.2, 0.2], STEPS[1], STEPS[3]),
        ([0.9, 0.9, 0.9, 0.9, 0.0], STEPS[4], STEPS[4]),
    ]
    for iou, first, last in cases:
        assert (first_failure(iou), last_failure(iou)) == (first, last)


def test_bands_cover_their_ends() -> None:
    edges = (0, 500, 2000)
    assert [band(x, edges) for x in (0, 499, 500, 1999, 2000)] == [
        "0-499", "0-499", "500-1999", "500-1999", "2000+",
    ]  # fmt: skip
