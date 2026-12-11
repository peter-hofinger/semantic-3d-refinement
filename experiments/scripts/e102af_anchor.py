"""E102af: the final energy with an anchor scaled by the scene, on train (H20).

`uv run python -m experiments.scripts.e102af_anchor`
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

OUT = Path("runs/e102af_anchor.json")
CFG = JointConfig(sigma_pose=0.003)
FIXED = (0.04, 0.02, 0.08, 0.16, 10.0)
FACTORS = (1, 2, 4, 8)


def main() -> None:
    """Score fixed and scaled anchors on every scene."""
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
            row: dict = {"scene": scene, "backbone": score(rig, depth)}
            for sigma in FIXED:
                cfg = replace(CFG, sigma_anchor=sigma)
                cams, found, _ = solve(
                    images, shared(rig), depth, m, cfg, iters=10, cg=30, tol=0.0
                )
                row["solved" if sigma == FIXED[0] else f"sigma {sigma}"] = score(
                    cams, found
                )
            _, height, width = depth.shape
            seen = torch.zeros(depth.numel(), dtype=torch.bool, device="cuda")
            seen[(m.view_i * height + m.uv_i[:, 1]) * width + m.uv_i[:, 0]] = True
            change = (found / depth).log().flatten()[seen]
            row["spread"] = float(1.4826 * (change - change.median()).abs().median())
            for k in FACTORS:
                cfg = replace(CFG, sigma_anchor=k * row["spread"])
                row[f"spread x {k}"] = score(
                    *solve(
                        images, shared(rig), depth, m, cfg, iters=10, cg=30, tol=0.0
                    )[:2]
                )
            log.setdefault(name, []).append(row)
            print(name, row, flush=True)
            del m, saved
            torch.cuda.empty_cache()
        base = np.array([r["solved"] for r in log[name]])
        for label in [k for k in log[name][0] if k not in ("scene", "spread")]:
            x = np.array([r[label] for r in log[name]])
            print(
                f"train {name} {label}: mean {x.mean():.3f} median {np.median(x):.3f} change {(x - base).mean():+.3f} se {(x - base).std(ddof=1) / len(x) ** 0.5:.3f} worse on {(x > base + 1e-3).sum()}",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
