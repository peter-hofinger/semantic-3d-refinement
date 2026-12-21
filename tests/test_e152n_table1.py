"""E152n's runner: Sim(3) onto the truth, Chamfer invariance, PanSt3R's class names."""

import ast
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.scripts.e130c_scannetpp import VAGUE_NAME, benchmark
from experiments.scripts.e152n_table1 import chamfer, onto_truth
from src.evaluation.labeled import ground_truth_cloud
from src.segmentation.sam3 import load_prompts

PREDICT = Path("experiments/scripts/e144a_panst3r_predict.py")


def sim3(points: np.ndarray, seed: int) -> np.ndarray:
    """A random similarity applied to (..., 3) points."""
    rng = np.random.default_rng(seed)
    r = Rotation.random(random_state=seed).as_matrix()
    return 1.7 * points @ r.T + rng.normal(size=3)


def scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two 6 x 8 views of a slanted wall: depth, intrinsics, camera-to-world."""
    v, u = np.mgrid[0:6, 0:8]
    depth = np.stack([2.0 + 0.1 * u + 0.05 * v, 3.0 - 0.05 * u]).astype(np.float32)
    k = np.array([[8.0, 0, 4], [0, 8.0, 3], [0, 0, 1]])
    pose = np.stack([np.eye(4), np.eye(4)])
    pose[1, :3, 3] = (0.3, 0.0, 0.1)
    return depth, np.stack([k, k]), pose


def test_onto_truth_recovers_a_similarity() -> None:
    """Points moved by a Sim(3) come back onto the truth exactly."""
    truth = np.random.default_rng(0).normal(size=(2, 6, 8, 3))
    valid = np.ones((2, 6, 8), bool)
    back = onto_truth(sim3(truth, 1), truth, valid)
    np.testing.assert_allclose(back, truth, atol=1e-9)


def test_chamfer_is_zero_on_the_truth_and_similarity_invariant() -> None:
    """The truth's own points score 0 cm, and so does any similarity of them."""
    depth, k, pose = scene()
    ids = np.zeros(depth.shape, np.int32)
    cloud = ground_truth_cloud(depth, ids, {0: "wall"}, k, pose)
    points = np.zeros((*depth.shape, 3))
    points[cloud.pixels] = cloud.points
    assert chamfer(points, cloud) < 1e-9
    assert chamfer(sim3(points, 2), cloud) < 1e-6


def test_panst3r_names_prompts_as_sam3_does(tmp_path: Path) -> None:
    """The predictor's prompt parser (its own environment) equals `load_prompts`."""
    source = PREDICT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "prompts_of"
    )
    space: dict = {"Path": Path}
    exec(compile(ast.Module([node], []), str(PREDICT), "exec"), space)  # noqa: S102 - the predictor's own function, no third-party import
    path = tmp_path / "prompts.txt"
    path.write_text(
        "# comment\nchair\noffice chair = chair\n\ntable  # tail\nchair = table\n"
        "trash can = trash bin\n",
        encoding="utf-8",
    )
    assert space["prompts_of"](path) == load_prompts([path])


def test_benchmark_maps_both_methods_alike() -> None:
    """A class name maps to the same benchmark class whichever method gave it."""
    remap = {"office chair": "chair", "trash can": "trash bin"}
    things = frozenset({"chair", "trash bin"})
    sam3 = {0: "office chair", 1: "wall", 2: "plant"}
    panst3r = {7: "office chair", 8: "wall", 9: "plant"}
    a, b = benchmark(sam3, remap, things), benchmark(panst3r, remap, things)
    assert list(a.values()) == list(b.values()) == ["chair", "wall", VAGUE_NAME]
