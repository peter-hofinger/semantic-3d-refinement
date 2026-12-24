"""E159: label scores of stored segmentations, by E158's scorer, rooms in parallel.

`uv run python -m experiments.scripts.e159_scores <folder> [<folder> ...]` scores every
`<scene>__<arm>__<run>.npz` below `runs/e159/<folder>/labels` that has no score yet and
prints, per dataset and arm, the mean over rooms of each run's score and the largest
difference between two runs of one room. The labels alone are scored: E159 moves no
point, so the clouds are E158's.
"""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.scripts import e152n_table1 as t1
from experiments.scripts.e158_surface import context, label_scores
from src.segmentation.base import Segmentation

OUT = Path("runs/e159")
KEYS = ("miou", "pq", "pq_th", "pq_agnostic", "floor right", "floor empty")
WORKERS = 8


def split_of(scene: str) -> str:
    """The split a scene is in; E159 reads dev, and val once."""
    for name in ("scannetpp", "hypersim"):
        for split in ("dev", "val"):
            if scene in t1.scenes_of(t1.dataset(name), split):
                return split
    msg = f"{scene} is in neither dev nor val"
    raise ValueError(msg)


def scored(scene: str, paths: list[Path]) -> None:
    """Score all stored labels of one room, runs that agree in every pixel once."""
    torch.set_num_threads(2)
    ctx, known = context(scene, split_of(scene)), {}
    for path in paths:
        seg = Segmentation.load(path)
        same = seg.instance_ids.tobytes(), str(seg.classes), str(seg.scores)
        if same not in known:
            seg.classes = ctx["data"].names(seg.classes)
            known[same] = json.dumps(label_scores(seg, ctx))
        path.with_suffix(".json").write_text(known[same])


def table(folder: str) -> None:
    """Print a folder's means over rooms and spreads over runs."""
    found: dict = defaultdict(lambda: defaultdict(dict))
    for path in sorted((OUT / folder / "labels").glob("*.json")):
        scene, arm, run = path.stem.split("__")
        data = "Hypersim" if scene.startswith("ai_") else "ScanNet++"
        row = json.loads(path.read_text())
        found[data, arm][scene][run] = [row[k] for k in KEYS]
    print(f"\n{folder} | {' | '.join(KEYS)} | largest spread of a room")
    for (data, arm), rooms in sorted(found.items()):
        full = [np.array(list(runs.values())) for runs in rooms.values()]
        mean = np.nanmean([x.mean(0) for x in full], 0)
        spread = np.nanmax([np.ptp(x, 0) for x in full])
        cells = " | ".join(f"{x:.4f}" for x in mean)
        print(f"{data} ({len(rooms)}), {arm} | {cells} | {spread:.4f}")


def main() -> None:
    """Score what is missing, then print."""
    jobs = defaultdict(list)
    for folder in sys.argv[1:]:
        for path in sorted((OUT / folder / "labels").glob("*.npz")):
            if not path.with_suffix(".json").is_file():
                jobs[path.stem.split("__")[0]].append(path)
    if jobs:
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
            list(pool.map(scored, jobs, jobs.values()))
    for folder in sys.argv[1:]:
        table(folder)


if __name__ == "__main__":
    main()
