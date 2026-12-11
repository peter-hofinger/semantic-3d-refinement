"""E102af: the final energy with one term left out at a time, on train, before the snap.

`uv run python -m experiments.scripts.e102af_terms_train`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_terms_train.json")
CFG = JointConfig(sigma_pose=0.003)
OFF = {
    "solved": {},
    "no robust cost": {"c_reproj": 1e3},
    "no anchor": {"sigma_anchor": 10.0},
    "no smoothness": {"sigma_smooth": 10.0},
    "no image edges": {"sigma_image": 10.0},
    "no camera prior": {"sigma_pose": float("inf")},
}


def main() -> None:
    """Score every arm on every scene and print the change it makes."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            one = torch.tensor([1.0, 0.0, 1.0]).to(m.precision)
            flat = replace(m, precision=one.expand_as(m.precision).clone())
            runs = {k: (m, replace(CFG, **v), True) for k, v in OFF.items()}
            runs |= {
                "no precision": (flat, CFG, True),
                "cameras fixed": (m, CFG, False),
            }
            row: dict = {"scene": scene, "backbone": score(rig, depth)}
            for label, (used, cfg, move) in runs.items():
                row[label] = score(
                    *solve(
                        images,
                        shared(rig),
                        depth,
                        used,
                        cfg,
                        iters=10,
                        cg=30,
                        tol=0.0,
                        move=move,
                    )[:2]
                )
            log.setdefault(name, []).append(row)
            print(name, row, flush=True)
            del m, flat, saved, used, runs
            torch.cuda.empty_cache()
        base = np.array([r["solved"] for r in log[name]])
        for label in [k for k in log[name][0] if k != "scene"]:
            x = np.array([r[label] for r in log[name]])
            print(
                f"train {name} {label}: mean {x.mean():.3f} median {np.median(x):.3f} change {(x - base).mean():+.3f} se {(x - base).std(ddof=1) / len(x) ** 0.5:.3f} worse on {(x > base + 1e-3).sum()}",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
