"""E152o-p side diagnostic: Chamfer without points far outside the room.

PanSt3R v2's point maps hold a handful of points hundreds of room radii away (Hypersim:
at most 0.0045 % of its points); the protocol's least-squares Sim(3) follows them, so
its Chamfer is theirs. Here every arm's points farther from their median than 10 x
their 90th-percentile radius are dropped (set non-finite: out of the Sim(3) fit and
out of the Chamfer), the same rule for every arm. Not pre-registered and not the table
number; it shows how much of PanSt3R's gap the outliers make.

`uv run python -m experiments.scripts.e152o_far_points <scannetpp|hypersim>`
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e152n_table1 import (
    ARMS,
    SIDE,
    dataset,
    raw_geometry,
    refined_geometry,
    rig_of,
    scenes_of,
)
from src.evaluation.labeled import (
    LabeledCloud,
    align_output,
    ground_truth_cloud,
    nearest_distances,
    surface_scores,
)
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import lift

FAR = 10.0  # x the 90th-percentile radius around the median


def far(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(V, H, W) points farther from the valid points' median than FAR x their r90."""
    r = np.linalg.norm(points - np.median(points[valid], 0), axis=-1)
    return r > FAR * np.percentile(r[valid], 90)


def chamfer(points: np.ndarray, target: LabeledCloud) -> float:
    """E128's Chamfer (cm) on the finite aligned points only."""
    aligned = align_output(target, points)[0]
    aligned = aligned[np.isfinite(aligned).all(1)]
    there = nearest_distances(target.points, aligned)
    back = nearest_distances(aligned, target.points)
    return float(surface_scores(there, back)["chamfer_cm"])


def dropped(points: np.ndarray, valid: np.ndarray, target: LabeledCloud) -> tuple:
    """Share of valid points dropped and the Chamfer without them."""
    gone = far(points, valid)
    kept = np.where(gone[..., None], np.nan, points)
    return float(gone[valid].mean()), chamfer(kept, target)


def main() -> None:
    """Every val scene and arm; per-scene rows and means written beside E152o."""
    data = dataset(sys.argv[1])
    rows: dict = {}
    for scene in scenes_of(data, "val"):
        folder = data.folder("val", scene)
        views = Views.load(folder / f"{STEM}.npz")
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        valid = gt.depth > 0
        target = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        row = {}
        for arm, (name, refined) in ARMS.items():
            if name in SIDE:
                continue
            geo = (
                refined_geometry(name, scene, data.out)
                if refined
                else raw_geometry(name, folder, data)
            )
            rig, depth = rig_of(geo, refined=refined)
            row[arm] = dropped(lift(depth.float(), rig).double().numpy(), valid, target)
        with np.load(data.out / "panst3r" / f"{scene}.npz") as f:
            row["5 panst3r"] = dropped(f["points"].astype(np.float64), valid, target)
        rows[scene] = row
        print(scene, json.dumps(row), flush=True)
    means = {
        a: {
            "mean": float(np.mean([r[a][1] for r in rows.values()])),
            "median": float(np.median([r[a][1] for r in rows.values()])),
            "most dropped": max(r[a][0] for r in rows.values()),
        }
        for a in rows[scene]
    }
    out = Path(f"runs/e152o/far_points_{data.name}.json")
    out.write_text(json.dumps({"means": means, "scenes": rows}, indent=1))
    print(json.dumps(means, indent=1))


if __name__ == "__main__":
    main()
