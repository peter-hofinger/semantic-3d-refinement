"""E152o's read-only label breakdown: monitors named tv, and floor left unnamed.

E152n found the dev label gap to PanSt3R v2 on one office, where SAM 3's top-100
prompts call monitors *tv* and leave the floor unlabelled. Per val scene and method
(Déjà View + ResDBA's lifted labels, PanSt3R v2), on the true valid pixels:

- tv share: of the pixels whose true benchmark class is *monitor*, those named *tv*;
- floor miss: of the pixels whose true class is *floor*, those not named *floor*
  (unlabelled or another class).

The plan's rule: the mIoU gap PanSt3R - ours is explained by these two only if
dropping every scene where either share differs by more than 0.3 between the methods
removes the gap's sign. Nothing here changes a label or a score.

`uv run python -m experiments.scripts.e152o_breakdown`
"""

import json
from pathlib import Path

import numpy as np

from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e152n_table1 import (
    dataset,
    lifted,
    refined_geometry,
    scenes_of,
)
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import Segmentation

OUT = Path("runs/e152o/breakdown.json")
APART = 0.3  # share difference that marks a scene as driven by naming (plan)


def shares(true: np.ndarray, named: np.ndarray) -> dict[str, float]:
    """Tv share of true monitors and floor miss of true floor; nan where absent."""
    monitor, floor = true == "monitor", true == "floor"
    return {
        "tv share": float((named[monitor] == "tv").mean()) if monitor.any() else np.nan,
        "floor miss": float((named[floor] != "floor").mean())
        if floor.any()
        else np.nan,
    }


def names_at(seg: Segmentation, names: dict[int, str], valid: np.ndarray) -> np.ndarray:
    """Each valid pixel's name ('' where unlabelled)."""
    ids = seg.instance_ids[valid].tolist()
    return np.array([names.get(i, "") for i in ids], dtype=object)


def main() -> None:
    """Every val scene: both shares per method and the mIoU gap; the plan's rule."""
    data = dataset("scannetpp")
    rows = {}
    for scene in scenes_of(data, "val"):
        folder = data.folder("val", scene)
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        valid = gt.depth > 0
        true = names_at(
            Segmentation(gt.instance_ids, dict(gt.classes)),
            data.names(gt.classes),
            valid,
        )
        ours = lifted(
            folder / data.segments, refined_geometry("dv", scene, data.out), valid
        )
        theirs = Segmentation.load(data.out / "panst3r" / f"{scene}.npz")
        arms = json.loads((data.out / "score" / "val" / f"{scene}.json").read_text())
        rows[scene] = {
            "ours": shares(true, names_at(ours, data.names(ours.classes), valid)),
            "panst3r": shares(
                true, names_at(theirs, data.names(theirs.classes), valid)
            ),
            "miou gap": arms["arms"]["5 panst3r"]["miou"]
            - arms["arms"]["2 dv resdba"]["miou"],
            "pq_th gap": arms["arms"]["5 panst3r"]["pq_th"]
            - arms["arms"]["2 dv resdba"]["pq_th"],
        }
        print(scene, json.dumps(rows[scene]), flush=True)
    apart = [
        s
        for s, r in rows.items()
        if any(abs(r["ours"][k] - r["panst3r"][k]) > APART for k in r["ours"])
    ]
    kept = [s for s in rows if s not in apart]
    summary = {
        "apart": apart,
        "miou gap, all": float(np.mean([rows[s]["miou gap"] for s in rows])),
        "miou gap, kept": float(np.mean([rows[s]["miou gap"] for s in kept])),
        "pq_th gap, all": float(np.mean([rows[s]["pq_th gap"] for s in rows])),
        "pq_th gap, kept": float(np.mean([rows[s]["pq_th gap"] for s in kept])),
        "kept": len(kept),
        "means": {
            m: {
                k: float(np.nanmean([rows[s][m][k] for s in rows]))
                for k in ("tv share", "floor miss")
            }
            for m in ("ours", "panst3r")
        },
    }
    OUT.write_text(json.dumps({"summary": summary, "scenes": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
