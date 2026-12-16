"""E128b: LoopMap's accelerated schedules against the release it replaces.

The version is the clone on PYTHONPATH: `data/third_party/loopmap` (55eeb37, arm `old`)
or `data/third_party/loopmap_accel` (08f4522, pull request 13). Every arm runs E102ae's
setting, the 1024 x 768 originals at 768 x 576 for 8 fixed passes.

`bench` times cold forward passes on the living room, images in memory and weights on
the GPU, warmed up on the bedroom; `score` is the Chamfer distance on dev and val.

PYTHONPATH=data/third_party/loopmap_accel uv run python -m \
  experiments.scripts.e128_loopmap bench|score auto
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e128_common import STEM, folders, frames, living_room

from experiments.scripts.e102af_sweep import scorer  # isort: skip
from experiments.scripts.e102af_train import rig_of  # isort: skip
from src.backbone.loopmap import CHECKPOINT, REVISION, to_geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

OUT = Path("runs/e128/loopmap")
SIZE, PASSES, REPEATS = (576, 768), 8, 3
COUNTS = (10, 20, 30, 40)


def mapper(arm: str) -> object:
    """Load the weights on the GPU under one schedule."""
    from loopmap import LoopMapper  # noqa: PLC0415 - chosen by PYTHONPATH

    where = {"revision": REVISION, "device": "cuda"}
    if arm != "old":
        return LoopMapper.from_pretrained(CHECKPOINT, accelerate=arm, **where)
    from loopmap.models.memory_efficient_inference import (  # noqa: PLC0415
        MemoryEfficientInference,
    )

    out = LoopMapper.from_pretrained(CHECKPOINT, **where)
    out.model.memory_efficient_inference = MemoryEfficientInference()
    return out


def run(model: object, images: np.ndarray) -> object:
    """Resize uint8 originals on the GPU and loop."""
    x = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, SIZE, mode="bicubic", antialias=True).clamp(0, 1)
    return model.loop(x, max_steps=PASSES, adaptive_stopping=False).stop_result


def bench(arm: str) -> dict:
    """Seconds and peak memory against the number of views."""
    begin = time.perf_counter()
    model = mapper(arm)
    log: dict = {
        "load s": time.perf_counter() - begin,
        "weights GB": torch.cuda.memory_allocated() / 1e9,
    }
    warm = folders("dev")[1]
    begin = time.perf_counter()
    run(model, frames(Views.load(warm / f"{STEM}.npz"), warm.name[:10])[:4])
    torch.cuda.synchronize()
    log["first call s"] = time.perf_counter() - begin
    for count in COUNTS:
        images = frames(living_room(count), "ai_010_007")
        seconds = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(REPEATS):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                run(model, images)
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - begin)
        except torch.OutOfMemoryError:
            log[count] = None
            continue
        log[count] = {
            "seconds": seconds,
            "peak GB": torch.cuda.max_memory_allocated() / 1e9,
        }
        print(arm, count, log[count], flush=True)
    return log


def score(arm: str) -> dict:
    """Chamfer distance in cm on dev and val, with the backbone's own cameras."""
    model, log = mapper(arm), {}
    for split in ("dev", "val"):
        for folder in folders(split):
            views = Views.load(folder / f"{STEM}.npz")
            images = frames(views, folder.name[:10])
            out = run(model, images).to_numpy()
            geometry = to_geometry(
                out["depth"],
                out["intrinsics"],
                out["camera_to_world"],
                views.images.shape[1:3],
            )
            truth = GroundTruth.load(folder / f"gt_{STEM}.npz")
            depth, rig = rig_of(geometry)
            log[folder.name] = scorer(views, truth)(rig, depth)
            if arm == "auto":
                geometry.save(folder / f"loopmap768auto_{STEM}.npz")
            print(arm, split, folder.name, round(log[folder.name], 3), flush=True)
    return log


def main() -> None:
    """Run one mode for one arm and merge its result into the log."""
    mode, arm = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"bench": bench, "score": score}[mode](arm)
    (OUT / f"{mode}_{arm}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
