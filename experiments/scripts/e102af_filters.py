"""E102af: ablate ResDBA's match filters on the calibration scenes.

`uv run python -m experiments.scripts.e102af_filters`
"""

import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import solve
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102af_resolution import CFG, NAMES, match
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_filters.json")
ARMS = {
    "all filters": {},
    "no cycle check": {"cycle_max": 1e6},
    "no overlap check": {"overlap_min": 1e-9},
    "neither": {"cycle_max": 1e6, "overlap_min": 1e-9},
    "cycle within 1 px": {"cycle_max": 1.0},
    "precision unclamped": {"precision_min": 1e-6, "precision_max": 1e6},
    "precision one constant": {"precision_min": 1.0, "precision_max": 1.0},
}


def main() -> None:
    """Score every arm on every scene and print the means."""
    model, log = load_roma(), []
    for scene in SCENES:
        folder = next(ROOT.glob(f"{scene}_cam_*"))
        views = Views.load(folder / f"{STEM}.npz")
        score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
        rigs = {}
        for name in NAMES:
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            rigs[name] = (depth, shared(rig))
        depth, rig = rigs[NAMES[0]]
        pairs = ranked_pairs(covisibility(depth, rig, CFG.covis_depth).cpu(), 19)
        images = torch.from_numpy(views.images).cuda().float() / 255
        row: dict = {"scene": scene}
        for label, change in ARMS.items():
            model.cuda()
            found = match(
                model,
                images,
                pairs,
                (512, 0),
                images.shape[1:3],
                replace(CFG, **change),
            )
            model.cpu()
            torch.cuda.empty_cache()
            row[label] = {"matches": len(found)}
            try:
                m = Matches(*(getattr(found, f.name).cuda() for f in fields(Matches)))
                for name, (d, c) in rigs.items():
                    row[label][name] = score(
                        *solve(images, c, d, m, CFG, iters=5, cg=30)[:2]
                    )
            except torch.OutOfMemoryError:
                row[label] |= dict.fromkeys(NAMES, float("nan"))
            m = found = None
            torch.cuda.empty_cache()
            print(
                scene,
                label,
                {k: round(v, 3) for k, v in row[label].items()},
                flush=True,
            )
        log.append(row)
        OUT.write_text(json.dumps(log, indent=1))
    for label in ARMS:
        line = {k: np.array([r[label][k] for r in log]) for k in NAMES}
        print(
            label,
            {
                k: (round(float(np.nanmean(x)), 3), int(np.isnan(x).sum()))
                for k, x in line.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
