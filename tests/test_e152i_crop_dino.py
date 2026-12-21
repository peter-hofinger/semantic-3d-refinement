import numpy as np

from experiments.scripts.e152i_crop_dino import (
    coverage,
    gemini_error,
    hard_and_twins,
    isolated,
    pooled,
    rescued,
)


def test_isolated_crop_hides_the_surroundings_and_pools_only_the_object() -> None:
    """Pixels outside the mask are grey; pooled tokens come from covered patches."""
    image = np.full((100, 120, 3), 255, np.uint8)
    mask = np.zeros((100, 120), bool)
    mask[40:60, 50:70] = True
    image[mask] = 10
    crop, m = isolated(image, mask)
    assert crop.shape == (224, 224, 3) and m.shape == (224, 224)  # noqa: PT018
    assert (crop[:12] == 128).all() and (crop[:, -12:] == 128).all()  # noqa: PT018
    assert np.abs(crop[~m].astype(int) - 128).mean() < 20
    assert abs(m.mean() - (1 / 1.2) ** 2) < 0.03
    cover = coverage(m, 16)
    tokens = np.where(cover[:, None] > 0, 1.0, 50.0) * np.ones((196, 4))
    assert np.allclose(pooled(tokens, cover), 1.0)


def test_rescue_needs_a_shared_group_with_a_clean_twin() -> None:
    """A misnamed chair seen as well as a named one is hard; its twin rescues it."""
    s = {
        "label": np.array(["chair", "chair", "table"]),
        "sam3": np.array(["office chair", "table", "table"]),
        "known": np.array([True, True, True]),
        "best": np.array([900, 400, 800]),
    }
    hard = hard_and_twins(s, {"office chair": "chair", "table": "table"})
    assert [(i, t.tolist()) for i, t in hard] == [(1, [0])]
    assert rescued(np.array([0, 0, 1]), hard) == [True]
    assert rescued(np.array([0, 1, 1]), hard) == [False]


def test_gemini_count_error_is_relative_and_missing_counts_as_zero() -> None:
    """Answers 4 and nothing for kinds of 2 and 3 err by 1.0 and 1.0."""
    assert gemini_error("Q1: 4", [("chair", 2), ("lamp", 3)]) == 1.0
