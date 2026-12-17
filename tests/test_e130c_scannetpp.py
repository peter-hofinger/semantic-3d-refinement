from experiments.scripts.e130c_scannetpp import VAGUE_NAME, benchmark
from src.evaluation.reader import VAGUE


def test_benchmark_maps_synonyms_keeps_stuff_and_drops_the_rest() -> None:
    """A synonym takes its benchmark class; out-of-vocabulary labels become vague."""
    remap = {"power socket": "socket", "trash bin": "trash can"}
    things = frozenset({"socket", "trash can", "table"})
    raw = {0: "power socket", 1: "table", 2: "wall", 3: "doorframe", 4: "SPLIT"}
    out = benchmark(raw, remap, things)
    assert out == {0: "socket", 1: "table", 2: "wall", 3: VAGUE_NAME, 4: VAGUE_NAME}
    assert VAGUE_NAME in VAGUE
