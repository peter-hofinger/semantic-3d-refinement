"""Crops cover what they claim, counts equal a plain count, more masks never hurt."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from experiments.scripts import e173b_sam3_losses
from experiments.scripts.e173a_lost_objects import look_up
from experiments.scripts.e173b_sam3_losses import (
    LOW,
    SETTINGS,
    WORKING,
    brought_back,
    check,
    chosen,
    corners,
    ious,
    is_cut,
    name_of,
    same_masks,
    scenes_of,
    tally,
    tally_owned,
)
from src.evaluation.labeled import NONE
from src.segmentation.base import ID_STRIDE, Segmentation
from src.segmentation.sam3 import resolve_overlaps

VIEWS, SHAPE = 3, (12, 16)
THINGS = [5, 9]


def drawn(seed: int) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Random truth with void and a wall, and overlapping scored masks a view."""
    rng = torch.Generator().manual_seed(seed)
    pick = torch.randint(0, 4, (VIEWS, *SHAPE), generator=rng)
    true = torch.tensor([NONE, -2, *THINGS])[pick]
    masks = [torch.rand((7, *SHAPE), generator=rng) < 0.3 for _ in range(VIEWS)]
    scores = [torch.rand(7, generator=rng) * 0.9 + 0.05 for _ in range(VIEWS)]
    return true, masks, scores


def test_crops_hold_every_small_box_and_cut_masks_are_seen() -> None:
    height, width = 336, 504
    crops = corners(height, width)
    assert {(r.stop - r.start, c.stop - c.start) for r, c in crops} == {(210, 315)}
    small = (height // 4, width // 4)
    for y in range(0, height - small[0] + 1, 7):
        for x in range(0, width - small[1] + 1, 7):
            assert any(
                r.start <= y and y + small[0] <= r.stop
                and c.start <= x and x + small[1] <= c.stop
                for r, c in crops
            )  # fmt: skip
    masks = torch.zeros(5, 210, 315, dtype=torch.bool)
    masks[0, 0, 5] = masks[1, 5, 0] = masks[2, -1, 5] = masks[3, 5, -1] = True
    masks[4, 5, 5] = True
    first = is_cut(masks, crops[0], (height, width))
    last = is_cut(masks, crops[-1], (height, width))
    assert first.tolist() == [False, False, True, True, False]
    assert last.tolist() == [True, True, False, False, False]


def test_counts_equal_a_plain_count() -> None:
    true, masks, scores = drawn(0)
    things = torch.tensor(THINGS)
    area, inter = tally(masks[0], true[0], things)
    owner = resolve_overlaps(masks[0], scores[0])
    own_area, own_inter = tally_owned(owner, true[0], things, 7)
    for k, mask in enumerate(masks[0]):
        assert area[k] == (mask & (true[0] != NONE)).sum()
        assert own_area[k] == ((owner == k) & (true[0] != NONE)).sum()
        for t, i in enumerate(THINGS):
            assert inter[k, t] == (mask & (true[0] == i)).sum()
            assert own_inter[k, t] == ((owner == k) & (true[0] == i)).sum()


def test_owners_in_bands_are_the_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    _, masks, scores = drawn(3)
    monkeypatch.setattr(e173b_sam3_losses, "ROWS", 5)
    expected = resolve_overlaps(masks[0], scores[0])
    assert torch.equal(e173b_sam3_losses.owners(masks[0], scores[0]), expected)


def test_a_room_without_things_still_counts_its_masks() -> None:
    true, masks, scores = drawn(0)
    nothing = torch.tensor([], dtype=torch.long)
    whole = tally(masks[0], true[0], nothing)
    owned = tally_owned(resolve_overlaps(masks[0], scores[0]), true[0], nothing, 7)
    for area, inter in (whole, owned):
        assert area.sum() > 0
        assert inter.shape == (7, 0)
    assert ious(np.array([]), [whole, owned]).shape == (0,)


def test_the_overlap_rule_gives_e173as_first_step() -> None:
    true, masks, scores = drawn(1)
    things = torch.tensor(THINGS)
    owners = [resolve_overlaps(m, s) for m, s in zip(masks, scores, strict=True)]
    counts = [tally_owned(o, t, things, 7) for o, t in zip(owners, true, strict=True)]
    sizes = np.array([int((true == i).sum()) for i in THINGS])
    ids = np.stack([
        np.where(o >= 0, v * ID_STRIDE + o, NONE) for v, o in enumerate(owners)
    ])  # fmt: skip
    seg = Segmentation(ids, dict.fromkeys(np.unique(ids[ids >= 0]).tolist(), "a"))
    before = look_up(seg, true.numpy(), THINGS, per_view=True)
    assert ious(sizes, counts) == pytest.approx([before[i][0] for i in THINGS])


def test_settings_nest_and_more_masks_never_hurt() -> None:
    """The asserts of a run, on random masks; the working setting has the fewest."""
    assert SETTINGS[0] == WORKING
    assert len(set(SETTINGS)) == 16
    true, masks, scores = drawn(2)
    things = torch.tensor(THINGS)
    source = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    best = {}
    for setting in SETTINGS:
        counts = []
        for m, s, t in zip(masks, scores, true, strict=True):
            at = chosen(setting, s, source)
            assert not (chosen(WORKING, s, source) & ~at).any()
            if "overlap" in setting:
                counts.append(tally(m[at], t, things))
            else:
                owner = resolve_overlaps(m[at], s[at])
                counts.append(tally_owned(owner, t, things, int(at.sum())))
        sizes = np.array([int((true == i).sum()) for i in THINGS])
        best[name_of(setting)] = ious(sizes, counts)
    check(best)
    best["overlap + threshold"] = best["overlap"] - 0.1
    with pytest.raises(AssertionError):
        check(best)


def test_the_threshold_compares_as_sam3_does() -> None:
    """0.3 rounds up in bfloat16, and `detect` leaves out a score equal to it."""
    score = torch.tensor([0.3, 0.31, LOW, 0.2], dtype=torch.bfloat16)
    source = torch.zeros(4, dtype=torch.long)
    detected = score > 0.3
    assert chosen(WORKING, score.float(), source).tolist() == detected.tolist()


def test_equal_masks_agree_whatever_their_ids() -> None:
    rng = np.random.default_rng(0)
    owner = rng.integers(-1, 5, SHAPE)
    stored = np.where(owner >= 0, 100 - owner, -1)
    assert same_masks(owner, stored) == owner.size
    stored[owner == 2] = -1
    assert same_masks(owner, stored) == (owner != 2).sum()


def test_only_large_misses_can_be_brought_back() -> None:
    def thing(pixels: int, working: float, arm: float) -> dict:
        return {"pixels": pixels, "iou": {"working": working, "crops": arm}}

    room = {
        "objects": [
            thing(900, 0.2, 0.7), thing(900, 0.2, 0.4), thing(900, 0.8, 0.1),
            thing(90, 0.2, 0.7),
        ]
    }  # fmt: skip
    assert brought_back([room], "crops").tolist() == [[2, 1]]


def test_train_rooms_are_twenty_and_never_scored_ones() -> None:
    for name in ("scannetpp", "hypersim"):
        train = {s.split("_cam_")[0] for s in scenes_of(name, "train")}
        assert len(train) == 20
        splits = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())["splits"]
        scored = {str(s) for k, v in splits.items() if "train" not in k for s in v}
        assert len(scored) > 20
        assert not train & scored
