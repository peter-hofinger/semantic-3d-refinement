"""E102aj: labels linked with Déjà View's, LoopMap's and the true geometry.

`uv run python -m experiments.scripts.e102aj_link_bound`
"""

import json
from pathlib import Path

import numpy as np

from experiments.scripts.e59a_pq_loss import scores as pq_scores
from experiments.scripts.e102af_train import STEM
from src.analysis.filters import pixel_footprint
from src.evaluation.labeled import ground_truth_cloud
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

STUFF = {"wall", "floor", "ceiling"}


def main() -> None:
    """Score every arm on every scene and print the split means."""
    log: dict = {}
    for folder in sorted(Path("data/processed").glob("hypersim*/*_cam_*")):
        path = folder / f"sam3image-nyu40-t0.3_{STEM}.npz"
        if not path.is_file():
            continue
        views, gt = (
            Views.load(folder / f"{STEM}.npz"),
            GroundTruth.load(folder / f"gt_{STEM}.npz"),
        )
        truth = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        masks = Segmentation.load(path)
        guesses = {"true": gt_geometry(views, gt)}
        for name, stem in {
            "Déjà View": "dejaview_k16",
            "LoopMap": "loopmap768",
        }.items():
            if (folder / f"{stem}_{STEM}.npz").is_file():
                guesses[name] = Geometry.load(folder / f"{stem}_{STEM}.npz")
        row = {}
        for name, g in guesses.items():
            linked = working_associator().associate(masks, g)
            row[f"{name}, linked"] = linked
            if name != "true":
                side = 4 * pixel_footprint(g.depth, g.intrinsics)
                row[f"{name}, merged"] = absorb_parts(
                    merge_touching(linked, g, side, 0.3),
                    g,
                    side,
                    (0.5, 0.1),
                    set(linked.classes.values()) - STUFF,
                )
        scores = {}
        for name, seg in row.items():
            m = pq_scores(truth, seg)
            scores[name] = {k: float(m[k]) for k in ("pq", "pq_th", "ap", "miou")}
        log[f"{folder.parent.name}/{folder.name}"] = scores
        print(
            folder.name,
            {n: round(s.get("pq_sc", s.get("pq", 0)), 3) for n, s in scores.items()},
            flush=True,
        )
        Path("runs/e102aj_link_bound.json").write_text(json.dumps(log, indent=1))
    for split in ("hypersim/", "hypersim_val/"):
        rows = [s for n, s in log.items() if n.startswith(split)]
        for name in dict.fromkeys(k for r in rows for k in r):
            keep = [r[name] for r in rows if name in r]
            print(
                "link",
                split,
                f"{name:20s}",
                len(keep),
                {k: round(float(np.nanmean([r[k] for r in keep])), 3) for k in keep[0]},
                flush=True,
            )


if __name__ == "__main__":
    main()
