"""E152k's helpers: extents of a known box, keyframe cover, marks, false merges."""

import numpy as np

from experiments.scripts.e152k_som import (
    clipped,
    extents,
    false_merges,
    json_names,
    keyframes,
    marked,
    up_of,
)


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation about a unit axis."""
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def test_extents_of_a_rotated_box_on_a_tilted_floor() -> None:
    """A 2 x 1 x 0.5 box 0.3 above the floor reads back, in any frame."""
    g = np.random.default_rng(0)
    box = g.uniform(0, 1, (20000, 3)) * [2.0, 1.0, 0.5] + [0, 0, 0.3]
    turn = rotation(np.array([0.0, 0.0, 1.0]), 0.7)
    tilt = rotation(np.array([1.0, 0.0, 0.0]), 0.4)
    cloud, up = box @ turn.T @ tilt.T, tilt @ [0.0, 0.0, 1.0]
    w, d, h, b = extents(cloud, up, 0.0)
    assert np.allclose([w, d, h], [1.92, 0.96, 0.48], atol=0.02)  # P2-P98 of U(0, L)
    assert abs(b - (0.3 + 0.02 * 0.5)) < 0.01


def test_up_from_cameras() -> None:
    """Cameras whose image y points down the world z give up = +z."""
    c = np.tile(np.eye(4), (3, 1, 1))
    c[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    assert np.allclose(up_of(c), [0, 0, 1])


def test_keyframes_cover_every_object_once() -> None:
    """Every object lands in a chosen view where it has at least COVER of its best."""
    area = np.array([[10, 0, 1], [0, 8, 8], [3, 9, 0], [0, 0, 5.0]])
    chosen, view = keyframes(area)
    assert set(view.tolist()) <= set(chosen)
    assert (area[np.arange(4), view] >= 0.25 * area.max(1)).all()


def test_clipped_share() -> None:
    """A mask on the border is fully clipped, one in the middle not at all."""
    m = np.zeros((20, 20), bool)
    m[0:2, 5:9] = True
    assert clipped(m) == 1.0
    m[:] = False
    m[8:12, 8:12] = True
    assert clipped(m) == 0.0


def test_marked_draws_outline_and_label_inside() -> None:
    """The outline is in the mask's colour and the label box sits over the mask."""
    image = np.zeros((60, 80, 3), np.uint8)
    m = np.zeros((60, 80), bool)
    m[10:50, 20:70] = True
    out = marked(image, [(m, "1", (255, 0, 0))])
    assert (out[10, 30] == [255, 0, 0]).all()
    white = (out == 255).all(2)
    assert white.any()
    assert m[white].all()


def test_false_merges() -> None:
    """Only pairs whose names differed and now agree count; kinds decide falseness."""
    before = {1: "tv", 2: "television", 3: "chair", 4: "stool"}
    after = {1: "tv", 2: "tv", 3: "seat", 4: "seat"}
    kind = {1: "tv", 2: "tv", 3: "chair", 4: "stool"}
    got = false_merges(before, after, kind)
    assert got["merged pairs"] == 2
    assert got["false pairs"] == 1
    assert got["objects in a false merge"] == 2


def test_json_names_tolerates_fences() -> None:
    """A fenced JSON answer parses; garbage gives an empty map."""
    assert json_names('```json\n{"1": "lamp", "2": "desk"}\n```') == {
        "1": "lamp",
        "2": "desk",
    }
    assert json_names("no json here") == {}
