"""E102af: RoMa v2 with fewer warp refiners, on the calibration scenes.

Each setting matches Déjà View's covisible pairs, then the joint energy with the camera
prior and one shared focal length is solved for both backbones.

`uv run python -m experiments.scripts.e102af_refiners`
"""

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102ae_rethink import timed
from experiments.scripts.e102af_oracle import targets
from experiments.scripts.e102af_resolution import match
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_refiners.json")
CFG = JointConfig(sigma_pose=0.003)
NAMES = ("dejaview_k16", "loopmap768")
SETTINGS = {  # input size, warp refiners by stride
    "512": (512, "421"),
    "512, no stride 1": (512, "42"),
    "512, stride 4 only": (512, "4"),
    "800": (800, "421"),
    "800, no stride 1": (800, "42"),
}


def main() -> None:
    """Score every setting on every scene."""
    model, log = load_roma(), []
    every = model.refiners
    for scene in SCENES:
        folder = next(ROOT.glob(f"{scene}_cam_*"))
        views = Views.load(folder / f"{STEM}.npz")
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        score = scorer(views, gt)
        rigs = {}
        for name in NAMES:
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            rigs[name] = (depth, shared(rig))
        depth, rig = rigs[NAMES[0]]
        pairs = ranked_pairs(covisibility(depth, rig, CFG.covis_depth).cpu(), 19)
        truth = torch.from_numpy(gt.depth).cuda()
        images = torch.from_numpy(views.images).cuda().float() / 255
        row: dict = {"scene": scene, "pairs": len(pairs)}
        for label, (low, strides) in SETTINGS.items():
            model.refiners = torch.nn.ModuleDict({k: every[k] for k in strides})
            model.cuda()
            found, seconds = timed(
                match,
                model,
                images,
                pairs,
                (low, 0),
                images.shape[1:3],
            )
            model.cpu()
            torch.cuda.empty_cache()
            m = Matches(*(getattr(found, f.name).cuda() for f in fields(Matches)))
            at, seen = targets(m, views, truth)
            error = (m.uv_j.double() - at).norm(dim=-1)[seen]
            row[label] = {
                "seconds per pair": seconds / len(pairs),
                "matches": len(m),
                "median px": float(error.median()),
                "over 3 px": float((error > 3).double().mean()),
                "hidden": float((~seen).double().mean()),
            }
            del at, seen, error
            for name, (d, c) in rigs.items():
                state = solve(images, c, d, m, CFG, iters=5, cg=30)[:2]
                row[label][name] = score(*state)
            del m, found
            torch.cuda.empty_cache()
            print(
                scene,
                label,
                {k: round(v, 3) for k, v in row[label].items()},
                flush=True,
            )
        log.append(row)
        OUT.write_text(json.dumps(log, indent=1))
    for label in SETTINGS:
        keys = log[0][label]
        mean = {k: round(float(np.mean([r[label][k] for r in log])), 3) for k in keys}
        print(label, mean, flush=True)


if __name__ == "__main__":
    main()
