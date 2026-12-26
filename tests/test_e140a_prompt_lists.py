import numpy as np

from experiments.scripts.e140a_prompt_lists import (
    CHOSEN,
    concrete,
    drawn,
    found,
    is_thing,
    ordered,
    summary,
)
from src.loaders.ground_truth import NO_MESH, STUFF_BASE
from src.segmentation.base import NO_INSTANCE


def test_concrete_drops_only_names_made_of_abstract_words() -> None:
    names = ["edge", "window frame", "exterior view", "car", "front panel", "room"]
    assert concrete(names) == ["window frame", "car"]


def test_truth_against_itself_is_found_everywhere() -> None:
    truth = np.random.default_rng(0).integers(-2, 5, size=(3, 8, 9))
    got = found(truth, np.where(truth >= 0, truth, NO_INSTANCE))
    assert set(got) == set(range(5))
    assert all(best == 1 for _, best in got.values())


def test_one_good_view_finds_an_object_but_not_over_the_scene() -> None:
    truth = np.zeros((4, 2, 10), dtype=np.int32)
    masks = np.full_like(truth, NO_INSTANCE)
    masks[0, :, :6] = 7
    assert found(truth, masks)[0] == (20, 0.6)
    flat = found(truth.reshape(1, -1, 10), masks.reshape(1, -1, 10))
    assert flat[0] == (80, 12 / 80)


def test_unlabelled_pixels_count_against_a_mask_and_missed_mesh_does_not() -> None:
    truth = np.array([[[3, 3, NO_INSTANCE, NO_INSTANCE, NO_MESH, NO_MESH]]])
    assert found(truth, np.zeros_like(truth))[3] == (2, 0.5)
    assert found(truth, np.full_like(truth, NO_INSTANCE))[3] == (2, 0)


def test_things_are_neither_stuff_nor_structure() -> None:
    assert is_thing(26010, "car")
    assert not is_thing(STUFF_BASE + 7, "road")
    assert not is_thing(4, "Wall")
    assert not is_thing(5, "split")


def test_summary_pools_objects_over_scenes() -> None:
    row = {"class": "car", "in top100": False, "pixels": 10, "scene IoU": 0.1}
    rest = {"precision": 0.5, "prompts": 2, "masks": 3, "objects after merging": 1}
    scenes = {
        "a": {"rows": [row | {"thing": True, "view IoU": 0.5}], **rest},
        "b": {"rows": [row | {"thing": True, "view IoU": 0.4}] * 3, **rest},
    }
    got = summary(scenes)
    assert got["things"] == got["things outside top100"] == (1, 4)
    assert got["things in top100"] == (0, 0)
    assert got["things, scene IoU"] == (0, 4)


def test_scenes_are_ordered_by_their_gain_over_top100() -> None:
    def scene(hits: int) -> dict:
        row = {"thing": True, "in top100": False}
        return {"rows": [row | {"view IoU": float(k < hits)} for k in range(4)]}

    arms = {
        "top100": {"a": scene(1), "b": scene(0), "c": scene(2)},
        CHOSEN: {"a": scene(3), "b": scene(4), "c": scene(2)},
    }
    assert ordered(arms) == ["c", "a", "b"]


def test_only_found_things_are_drawn() -> None:
    truth = np.array([[1, 1, 2, 2, 3, 3]])
    masks = np.array([[5, 5, 6, NO_INSTANCE, 7, 7]])
    image = np.zeros((1, 6, 3), dtype=np.uint8)
    picture, hits = drawn(image, truth, np.where(masks == 6, 7, masks), {1, 2, 3})
    assert hits == 2
    assert (picture[0, 3] == picture[0, 3, 0]).all()
    assert (picture[0, 0] != picture[0, 4]).any()
