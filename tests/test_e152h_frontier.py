import numpy as np

from experiments.scripts.e152h_frontier import (
    PRICE,
    caption_arms,
    cost,
    pct_gap,
    pct_size,
    prompt,
    scored,
)


def test_percentile_box_ignores_one_flying_point_and_matches_a_clean_box() -> None:
    """A 1 m cube's percentile box is ~0.96 m; one point 10 m away moves no side."""
    cube = np.random.default_rng(0).uniform(0, 1, (20000, 3))
    assert abs(pct_size(cube) - 0.96) < 0.01
    flying = np.vstack([cube, [[10.0, 0.5, 0.5]]])
    assert abs(pct_size(flying) - pct_size(cube)) < 1e-3
    apart = cube + np.array([3.0, 0.0, 0.0])
    assert abs(pct_gap(cube, apart) - (3.0 - 0.96)) < 0.02
    assert pct_gap(cube, cube) == 0.0


def test_answers_score_by_kind_and_a_missing_answer_scores_zero() -> None:
    """The truth answered exactly scores 1, a missing line 0, in question order."""
    asked = {
        "count": [["chair", 4], ["table", 1]],
        "size": [["table", 120.0]],
        "distance": [["table", "door", 250.0]],
    }
    text = prompt([["chair", [0, 0, 0], [50, 50, 90]]], asked)
    assert "Q4: How far apart are the table and the door" in text
    got = scored("Q1: 4\nQ2: 1\nQ3: 120\n", asked)
    assert got == {"count": [1.0, 1.0], "size": [1.0], "distance": [0.0], "missing": 1}


def test_caption_arms_keep_synonyms_and_revert_other_classes() -> None:
    """A caption in the true class's group is a synonym; one in another is not."""
    ids = np.array([[0, 1, 2]])
    truth = (ids, {0: "office chair", 1: "table", 2: "vague"})
    near = {"desk chair": "chair", "stool": "chair"}
    group = {"office chair": "chair", "chair": "chair", "table": "table"}
    captions = {0: "desk chair", 1: "stool", 2: "stool"}
    (_, syn), (_, every) = caption_arms(truth, captions, near, group)
    assert syn == {0: "desk chair", 1: "table", 2: "vague"}
    assert every == {0: "desk chair", 1: "stool", 2: "stool"}


def test_cost_bills_thinking_as_output() -> None:
    """One million prompt tokens and one million thoughts cost both prices."""
    usage = {"prompt": 10**6, "candidates": 0, "thoughts": 10**6}
    assert cost(usage) == sum(PRICE)
