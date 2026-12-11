"""E102af: the joint energy's match weight and free view scale on the calibration scenes.

Chamfer distance over 200,000 seeded pixels per cloud, aligned on all scored pixels.

`uv run python -m experiments.scripts.e102af_sweep`
"""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.evaluation.labeled import ground_truth_cloud, umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift

from resdba.cameras import Cameras  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_sweep.json")
ARMS = {
    f"matches x {w}": {"data_weight": w}
    for w in (1.0, 0.01, 0.03, 0.05, 0.1, 0.3, 3.0, 10.0)
} | {f"view scale {s}": {"sigma_view": s} for s in (0.01, 0.03)}


def scorer(views: Views, gt: GroundTruth) -> Callable[[Cameras, torch.Tensor], float]:
    """The scene's Chamfer distance in cm as a function of cameras and depth."""
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    pick = np.random.default_rng(0).permutation(len(truth.points))[:200000]
    target = truth.points[pick]
    tree = cKDTree(target)

    def score(cams: Cameras, d: torch.Tensor) -> float:
        rig = RepoCameras(cams.k.float(), cams.world_to_cam.float())
        p = lift(d.float(), rig).double().cpu().numpy()[truth.pixels]
        s, r, t = umeyama(p, truth.points)
        p = s * p[pick] @ r.T + t
        back = cKDTree(p).query(target, workers=-1)[0].mean()
        return 50 * float(tree.query(p, workers=-1)[0].mean() + back)

    return score


def main() -> None:
    """Score every arm on every scene and print the mean, the median and the wins."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            score = scorer(views, gt)
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            matches = Matches(**{f: t.cuda() for f, t in saved.items()})

            row = {"scene": scene, "backbone": score(rig, depth)}
            for arm, change in ARMS.items():
                cfg = replace(JointConfig(), **change)
                row[arm] = score(
                    *solve(images, rig, depth, matches, cfg, iters=5, cg=30)[:2]
                )
            rows.append(row)
            print(
                name,
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()},
                flush=True,
            )
            del matches
            torch.cuda.empty_cache()
        log[name] = rows
        for arm in ("backbone", *ARMS):
            x, base = (
                np.array([r[arm] for r in rows]),
                np.array([r["matches x 1.0"] for r in rows]),
            )
            print(
                f"{name:12s} {arm:16s} mean {x.mean():.3f} median {np.median(x):.3f} better than x 1 on {(x < base).sum()}",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
