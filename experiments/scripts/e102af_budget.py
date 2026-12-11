"""E102af: energy left over and seconds by the joint loop's iteration budget, on train.

`uv run python -m experiments.scripts.e102af_budget`
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102ae_rethink import timed
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_budget.json")
CFG = JointConfig(sigma_pose=0.003)
BUDGETS = (
    (30, 200),
    (2, 30),
    (3, 100),
    (5, 30),
    (5, 100),
    (5, 300),
    (10, 30),
    (10, 100),
    (20, 30),
)


def main() -> None:
    """Print the energy gap to the longest run, the seconds and the Chamfer distance."""
    log: list = []
    for name in ("dejaview_k16", "loopmap768"):
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            run = partial(solve, images, shared(rig), depth, m, CFG, tol=0.0)
            row: dict = {"backbone": name, "scene": scene}
            for iters, cg in BUDGETS:
                (cams, found, costs), seconds = timed(run, iters=iters, cg=cg)
                row[f"{iters} x {cg}"] = (
                    costs[-1],
                    seconds,
                    score(cams, found),
                    len(costs) - 1,
                )
            log.append(row)
            del m, saved, run
            torch.cuda.empty_cache()
            print(name, scene, flush=True)
            OUT.write_text(json.dumps(log, indent=1))
        rows = [r for r in log if r["backbone"] == name]
        for iters, cg in BUDGETS:
            key = f"{iters} x {cg}"
            gap = [100 * (r[key][0] / r["30 x 200"][0] - 1) for r in rows]
            print(
                f"{name} {key}: energy +{np.median(gap):.3f} % (worst {max(gap):.3f}), "
                f"{np.mean([r[key][1] for r in rows]):.2f} s, "
                f"Chamfer {np.mean([r[key][2] for r in rows]):.3f} / {np.median([r[key][2] for r in rows]):.3f}, "
                f"steps {np.mean([r[key][3] for r in rows]):.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
