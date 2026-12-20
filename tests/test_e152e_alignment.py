import numpy as np

from experiments.scripts.e152e_alignment import SYNONYMS, fragmented, jumps, rim
from src.evaluation.reader import answers, box_gap, box_size


def test_box_measures_read_a_unit_cube_and_its_neighbour() -> None:
    """A unit cube has side 1; one 2 m along x is 1 m away; an overlap is 0 away."""
    cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    assert box_size(cube) == 1.0
    assert box_gap(cube, cube + np.array([2.0, 0, 0])) == 1.0
    assert box_gap(cube, cube + np.array([0.5, 0.5, 0])) == 0.0
    real = {"bed": [cube], "chair": [cube + np.array([3.0, 0, 0])]}
    got = answers(real, real, box_size, box_gap)
    assert got == {"count": [1.0, 1.0], "size": [1.0, 1.0], "distance": [1.0]}


def test_fragmenting_renames_a_share_of_repeated_classes_only() -> None:
    """Four chairs and one bed: half the chairs get the two synonyms, the bed stays."""
    ids = np.repeat(np.arange(5), 600).reshape(1, 30, 100).astype(np.int32)
    classes = {0: "chair", 1: "chair", 2: "chair", 3: "chair", 4: "bed"}
    _, out = fragmented((ids, classes), np.ones_like(ids, bool), 0.5, 0)
    assert out[4] == "bed"
    renamed = sorted(out[i] for i in range(4) if out[i] != "chair")
    assert renamed == sorted(SYNONYMS["chair"])
    _, every = fragmented((ids, classes), np.ones_like(ids, bool), 1.0, 0)
    assert all(every[i] in SYNONYMS["chair"] for i in range(4))


def test_rim_and_jumps_find_edges_and_ignore_holes() -> None:
    """A square's border is its rim; a depth step is a jump, a hole beside it is not."""
    ids = np.full((1, 6, 6), -1, np.int32)
    ids[0, 1:5, 1:5] = 0
    assert rim(ids).sum() == 12  # 16 pixels, 4 inside
    depth = np.ones((1, 4, 6))
    depth[0, :, 3:] = 2.0
    depth[0, 0, 0] = 0.0
    hit = jumps(depth)
    assert hit[0, 1, 2]
    assert hit[0, 1, 3]
    assert not hit[0, 1, 0]
    assert not hit[0, 0, 0]
