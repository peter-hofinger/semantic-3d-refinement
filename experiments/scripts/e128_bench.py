"""E128a and the latency of every later arm: cold, on-the-fly seconds and peak memory.

The living room's 100-frame trajectory, 10 to 40 views. Images are uint8 arrays in memory,
weights are on the GPU, kernels are warm from another scene (the bedroom); nothing is read
from disk and nothing survives between repeats. Every stage ends in a GPU synchronization.
Two totals: `ResDBA` (everything after the backbone) and `Backbone + ResDBA`.

`uv run python -m experiments.scripts.e128_bench <arm> [views ...]`
"""

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch

from experiments.scripts.e128_common import (
    Cameras,
    DepthAnything,
    DepthProPredictor,
    SceneMatcher,
    chosen_pairs,
    lattice,
    living_room,
    matched,
    refined,
    roma,
    shared,
    similarity,
)

from experiments.scripts.e102af_train import rig_of  # isort: skip
from experiments.scripts.e128_helpers import Arm, arms, fast_rig, sharp_prior
from src.backbone.dejaview import DejaViewBackbone
from src.loaders import Views

OUT = Path("runs/e128/bench")
T = TypeVar("T")
COUNTS, REPEATS = (10, 20, 30, 40), 3
WARM = Path("data/processed/hypersim/ai_006_007_cam_00/views_n4of20_uniform_504.npz")


class Clock:
    """Seconds and peak gigabytes of named stages."""

    def __init__(self) -> None:
        """Start empty."""
        self.seconds: dict[str, float] = {}
        self.peak: dict[str, float] = {}

    def __call__(self, name: str, fn: Callable[..., T], *args: object) -> T:
        """Run one stage between two synchronizations."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        out = fn(*args)
        torch.cuda.synchronize()
        self.seconds[name] = time.perf_counter() - begin
        self.peak[name] = torch.cuda.max_memory_allocated() / 1e9
        return out


def once(
    arm: Arm, views: Views, backbone: DejaViewBackbone, prior: Callable | None
) -> Clock:
    """One cold run from images in memory to refined depth in memory."""
    clock = Clock()
    geometry = clock("backbone", backbone.predict, views)
    if arm.matcher == "pairwise":
        depth, cameras = clock("backbone cameras", rig_of, geometry)
    else:
        depth, k, pose = clock("backbone cameras", fast_rig, geometry)
        cameras = Cameras(k, pose)
    cameras, depth = shared(cameras), depth.float()
    images = clock(
        "upload", lambda: torch.from_numpy(views.images).cuda().float() / 255
    )
    scene = similar = None
    if arm.matcher == "scene":
        scene = SceneMatcher(
            roma(),
            size=arm.size,
            stride=arm.last,
            batch=arm.batch,
            coarse=arm.coarse,
        )
        similar = clock("encode", lambda: similarity(scene.encode(images)))
    pairs = clock("graph", chosen_pairs, arm, depth, cameras, similar)
    found = clock("match", matched, arm, images, pairs, scene)
    scene = None
    torch.cuda.empty_cache()
    far = None
    if arm.snap == "depthpro":
        far = clock("edge prior", lambda: torch.stack([prior(i) for i in images]))
        far = far.clamp_min(1e-3)
    elif arm.snap.startswith("anything"):
        far = clock("edge prior", lambda: sharp_prior(prior(images), depth))
    clock("solve and snap", refined, arm, images, depth, cameras, found, far)
    clock.seconds["pairs"], clock.seconds["matches"] = len(pairs), len(found)
    return clock


def main() -> None:
    """Time one arm at every view count and print the medians."""
    name, *counts = sys.argv[1:]
    arm = arms(Path("configs/e128.yaml"), [name])[name]
    OUT.mkdir(parents=True, exist_ok=True)
    backbone = DejaViewBackbone()
    lattice_on = arm.matcher == "scene"
    roma()
    lattice(on=lattice_on)
    prior: Callable | None = None
    if arm.snap == "depthpro":
        prior = DepthProPredictor(torch.device("cuda"))
    elif arm.snap.startswith("anything"):
        prior = DepthAnything(arm.snap.removeprefix("anything-").title())
    begin = time.perf_counter()
    once(arm, Views.load(WARM), backbone, prior)
    log: dict = {
        "arm": repr(arm),
        "warm-up s": time.perf_counter() - begin,
        "weights GB": torch.cuda.memory_allocated() / 1e9,
    }
    for count in [int(c) for c in counts] or COUNTS:
        views, runs = living_room(count), []
        torch.cuda.empty_cache()
        try:
            runs = [once(arm, views, backbone, prior) for _ in range(REPEATS)]
        except torch.OutOfMemoryError as error:
            log[count] = {"out of memory": str(error)[:120]}
            torch.cuda.empty_cache()
            print(name, count, log[count], flush=True)
            continue
        stages = {
            s: float(np.median([r.seconds[s] for r in runs])) for s in runs[0].seconds
        }
        sizes = {"pairs", "matches"}
        before = {"backbone", "backbone cameras"}
        totals = [
            [sum(v for s, v in r.seconds.items() if s not in skip) for r in runs]
            for skip in (sizes | before, sizes)
        ]
        log[count] = {
            "seconds": stages,
            "peak GB": {s: max(r.peak[s] for r in runs) for s in runs[0].peak},
            "ResDBA s": float(np.median(totals[0])),
            "Backbone + ResDBA s": float(np.median(totals[1])),
            "runs s": totals,
        }
        print(name, count, json.dumps(log[count]), flush=True)
        (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))
    (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
