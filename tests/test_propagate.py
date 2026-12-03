import numpy as np

from experiments.scripts.e106a_propagate import best_match, iou
from src.geometry import Geometry
from src.segmentation.propagate import box, carry_mask, interior, prompt_points

H, W, F = 40, 60, 50.0


def look_from(x: float) -> np.ndarray:
    """Camera-to-world of a camera at (x, 0, 0) looking down +z."""
    pose = np.eye(4, dtype=np.float32)
    pose[0, 3] = x
    return pose


def two_cameras(depth: np.ndarray) -> Geometry:
    """Two pinholes 0.5 m apart along x, the given depth maps (2, H, W)."""
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], np.float32)
    return Geometry(
        depth=depth.astype(np.float32),
        confidence=np.ones_like(depth, np.float32),
        intrinsics=np.stack([k, k]),
        cam_to_world=np.stack([look_from(0.0), look_from(0.5)]),
    )


def test_carrying_a_mask_into_its_own_view_returns_it() -> None:
    rng = np.random.default_rng(0)
    geometry = two_cameras(rng.uniform(1, 4, (2, H, W)))
    mask = rng.random((H, W)) < 0.3
    carried, conflict = carry_mask(mask, 0, geometry)
    np.testing.assert_array_equal(carried[0], mask)
    assert not conflict[0].any()


def test_an_occluder_in_the_target_view_is_conflict_not_object() -> None:
    # back plane at z = 4 m seen by both; in view 1 a near plane at z = 1 m covers
    # the left third of the image and hides part of the back plane's square
    depth = np.full((2, H, W), 4.0)
    depth[1, :, : W // 3] = 1.0
    geometry = two_cameras(depth)
    mask = np.zeros((H, W), bool)
    mask[10:30, 10:30] = True  # a square on the back plane in view 0
    carried, conflict = carry_mask(mask, 0, geometry)
    # the square moves by -F * 0.5 / 4 = -6.25 px in view 1
    expected = np.zeros((H, W), bool)
    expected[10:30, 4:24] = True
    hidden = expected.copy()
    hidden[:, W // 3 :] = False
    assert carried[1].sum() > 0
    assert not (carried[1] & hidden).any()  # occluded pixels are never the object
    np.testing.assert_array_equal(carried[1], expected & ~hidden)
    # near-plane pixels on the square's line of sight: lifted they land inside the
    # square in view 0 but at 1 m, not 4 m
    assert conflict[1].any()
    assert (conflict[1] <= (depth[1] == 1.0)).all()


def test_prompt_points_lie_in_the_mask_and_are_seeded() -> None:
    mask = np.zeros((H, W), bool)
    mask[5:25, 8:40] = True
    core = interior(mask)
    assert core.any()
    assert (core <= mask).all()
    a = prompt_points(core, 3, np.random.default_rng(1))
    b = prompt_points(core, 3, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (3, 2)
    assert mask[(a[:, 1] - 0.5).astype(int), (a[:, 0] - 0.5).astype(int)].all()
    np.testing.assert_array_equal(box(mask), [8, 5, 40, 25])


def test_iou_and_matching_follow_their_definitions() -> None:
    valid = np.ones((H, W), bool)
    empty = np.zeros((H, W), bool)
    a = empty.copy()
    a[:10, :10] = True
    b = empty.copy()
    b[:10, 5:15] = True
    assert iou(empty, empty, valid) == 1.0
    assert iou(a, empty, valid) == 0.0
    assert iou(a, b, valid) == 50 / 150
    ids = np.full((H, W), -1)
    ids[a] = 7
    ids[b & ~a] = 9
    assert best_match(ids, a, 0.5) == 7
    assert best_match(ids, b, 0.5) == 9  # 7: 50 / 150, 9: 50 / 100
    assert best_match(ids, b, 0.6) is None
