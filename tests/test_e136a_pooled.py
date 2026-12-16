"""E136a's pooling and probe, on hand-made features with known answers."""

import numpy as np

from experiments.scripts.e136a_pooled import (
    NONE,
    fit,
    inputs,
    mask_pooled,
    patch_pooled,
    predict,
    stacked,
)


def test_patch_pooled_gives_each_pixel_its_patch_token() -> None:
    """2 x 2 patches over 6 x 6 px: object 3's 9 px lie 4, 2, 2, 1 in patches 0-3."""
    tokens = np.arange(4, dtype=np.float32).reshape(2, 2, 1)
    ids = np.full((6, 6), -1)
    ids[1:4, 1:4] = 3
    ids[5, 5] = 7
    sums, counts = patch_pooled(tokens, ids, [3, 7])
    assert counts.tolist() == [9, 1]
    assert sums[:, 0].tolist() == [0 * 4 + 1 * 2 + 2 * 2 + 3 * 1, 3]


def test_patch_pooled_mean_of_a_constant_map_is_that_constant() -> None:
    """378 x 504 px over 24 x 32 patches: a constant token pools to itself."""
    tokens = np.full((24, 32, 5), 2.5, np.float32)
    ids = np.random.default_rng(0).integers(0, 4, (378, 504))
    sums, counts = patch_pooled(tokens, ids, [0, 1, 2, 3])
    assert counts.sum() == 378 * 504
    assert np.allclose(sums / counts[:, None], 2.5)


def test_mask_pooled_weights_masks_by_area() -> None:
    """Object 1: (1, 0) on 30 px and (0, 1) on 10 px give (0.75, 0.25)."""
    e = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    got = mask_pooled(e, np.array([30.0, 10.0, 5.0]), [1, 1, 2])
    assert np.allclose(got[1], [0.75, 0.25])
    assert np.allclose(got[2], [1.0, 1.0])


def test_fit_separates_separable_classes() -> None:
    """Two well separated clusters are named exactly, also on new points."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-3, 1, (20, 4)), rng.normal(3, 1, (20, 4))])
    y = ["chair"] * 20 + ["sofa"] * 20
    probe = fit(x, y, np.ones(40), 1e-4)
    assert predict(probe, x) == y
    assert predict(probe, np.array([[-3.0] * 4, [3.0] * 4])) == ["chair", "sofa"]


def test_fit_with_huge_lambda_names_everything_the_heaviest_class() -> None:
    """W -> 0, so the bias names the class with the most area, not the most objects."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 3))
    y = ["chair"] * 20 + ["bed"] * 10
    w = np.array([1.0] * 20 + [5.0] * 10)
    probe = fit(x, y, w, 1e6)
    assert np.abs(probe.weight).max() < 1e-4
    assert set(predict(probe, x)) == {"bed"}


def test_fit_is_invariant_to_scaling_features() -> None:
    """Standardization: features times 1000 plus 7 give the same names."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 3))
    y = ["a" if v > 0 else "b" for v in x[:, 0] + 0.3 * rng.normal(size=40)]
    w = np.ones(40)
    assert predict(fit(x, y, w, 1e-2), x) == predict(
        fit(1000 * x + 7, y, w, 1e-2), 1000 * x + 7
    )


def test_stacked_drops_untargeted_objects_and_appends_sam_one_hot() -> None:
    """The object over no true object leaves; +sam appends SAM 3's class one-hot."""
    cache = {
        "siglip": np.array([[1.0], [2.0], [3.0]], np.float32),
        "dino": np.zeros((3, 2), np.float32),
        "current": np.array(["bed", "chair", "bed"]),
        "target": np.array(["bed", NONE, "lamp"]),
        "area": np.array([4.0, 5.0, 6.0]),
    }
    x, y, w = stacked([cache], "siglip+sam", ["bed", "chair"])
    assert x.tolist() == [[1, 1, 0], [3, 1, 0]]
    assert y == ["bed", "lamp"]
    assert w.tolist() == [4, 6]
    assert inputs(cache, "dino", None).shape == (3, 2)
