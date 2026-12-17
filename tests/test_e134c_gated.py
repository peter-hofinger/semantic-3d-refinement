"""E134c's SAM 3 object score and gates, on hand-made objects with known answers."""

import numpy as np

from experiments.scripts.e134a_naming import changes
from experiments.scripts.e134b_siglip import shares
from experiments.scripts.e134c_gated import arms, confidence, gated
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation


def test_confidence_is_the_area_weighted_mean_score_of_kept_masks() -> None:
    """Object 5: 0.9 on 30 px and 0.3 on 10 px give 0.75; dropped masks don't count."""
    ids = np.full((2, 10, 10), NO_INSTANCE, np.int32)
    ids[0, :3] = 0
    ids[1, :1] = ID_STRIDE
    ids[1, 5:] = ID_STRIDE + 1
    scores = {0: 0.9, ID_STRIDE: 0.3, ID_STRIDE + 1: 0.1}
    masks = Segmentation(ids, dict.fromkeys(scores, "chair"), scores)
    got = confidence(masks, {0: 5, ID_STRIDE: 5})
    assert got.keys() == {5}
    assert np.isclose(got[5], 0.75)


def test_shares_are_area_weighted_and_sum_to_one() -> None:
    """Chair 0.6 on 10 px and 0.1 on 30 px: chair share (6 + 3) / 40."""
    p = np.array([[0.6, 0.4], [0.1, 0.9]])
    got = shares(p, np.array([10.0, 30.0]), [1, 1], {"chair": "chair", "sofa": "sofa"})
    assert np.isclose(got[1]["chair"], 9 / 40)
    assert np.isclose(sum(got[1].values()), 1)


def test_gated_renames_only_where_every_gate_opens() -> None:
    """Object 1 sure, 2 unsure SigLIP, 3 wall, 4 SAM 3 sure; no SigLIP share keeps 5."""
    current = {1: "chair", 2: "chair", 3: "wall", 4: "chair", 5: "lamp"}
    share = {
        1: {"sofa": 0.8, "chair": 0.2},
        2: {"sofa": 0.6, "chair": 0.4},
        3: {"sofa": 0.9, "chair": 0.1},
        4: {"sofa": 0.9, "chair": 0.1},
    }
    sam = {1: 0.4, 2: 0.4, 3: 0.4, 4: 0.6, 5: 0.4}
    assert gated(current, share, sam) == {
        1: "sofa",
        2: "sofa",
        3: "sofa",
        4: "sofa",
        5: "lamp",
    }
    got = gated(current, share, sam, sure=0.7, unsure=0.5, keep=frozenset({"wall"}))
    assert got == {1: "sofa", 2: "chair", 3: "wall", 4: "chair", 5: "lamp"}
    assert gated(current, share, sam, sure=1.0) == current


def test_arms_are_one_gate_each_on_top_of_masked() -> None:
    """Masked renames all four; sure 0.9 only the 0.9 shares; unsure skips object 4."""
    current = {1: "chair", 2: "chair", 3: "wall", 4: "chair"}
    share = {
        1: {"sofa": 0.8, "chair": 0.2},
        2: {"sofa": 0.6, "chair": 0.4},
        3: {"sofa": 0.9, "chair": 0.1},
        4: {"sofa": 0.9, "chair": 0.1},
    }
    got = arms(current, share, {1: 0.4, 2: 0.4, 3: 0.4, 4: 0.6})
    renamed = {k: sorted(o for o in v if v[o] != current[o]) for k, v in got.items()}
    assert renamed == {
        "masked": [1, 2, 3, 4],
        "things": [1, 2, 4],
        "sure 0.5": [1, 2, 3, 4],
        "sure 0.7": [1, 3, 4],
        "sure 0.9": [3, 4],
        "unsure": [1, 2, 3],
        "both": [1, 3],
    }


def test_changes_counts_renames_made_right_and_made_wrong() -> None:
    """Truth sofa / chair / lamp: 1 fixed, 2 broken, 3 wrong both ways, 4 off truth."""
    before = {1: "chair", 2: "chair", 3: "chair", 4: "chair"}
    after = {1: "sofa", 2: "sofa", 3: "sofa", 4: "sofa"}
    main = {1: 10, 2: 11, 3: 12, 4: NO_INSTANCE}
    names = {10: "sofa", 11: "chair", 12: "lamp"}
    assert changes(after, before, main, names) == [1, 1]
    assert changes(before, before, main, names) == [0, 0]
