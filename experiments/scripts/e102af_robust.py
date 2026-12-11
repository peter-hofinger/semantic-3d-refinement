"""E102af: robust costs, simpler terms and the last step on the calibration scenes.

`uv run python -m experiments.scripts.e102af_robust`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from experiments.scripts import e102ae_joint_map as jm
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_robust.json")
CFG = jm.JointConfig(sigma_pose=0.003)
CAUCHY = (jm.robust_cost, jm.robust_weight)
COSTS = {
    "cauchy": CAUCHY,
    "geman": (
        lambda s, c: s / (1 + s / c**2) / 2,
        lambda s, c: (1 + s / c**2) ** -2,
    ),
    "welsch": (
        lambda s, c: c**2 / 2 * (1 - (-s / c**2).exp()),
        lambda s, c: (-s / c**2).exp(),
    ),
}


def isotropic(m: Matches) -> Matches:
    """Every match at the scene's median precision, equal in both directions."""
    p = m.precision
    level = (p[:, 0] * p[:, 2] - p[:, 1] ** 2).clamp_min(0).sqrt().median()
    flat = torch.stack(
        (level.expand(len(p)), torch.zeros_like(p[:, 0]), level.expand(len(p))), -1
    )
    return replace(m, precision=flat)


def main() -> None:
    """Score every arm on every scene."""
    arms: dict = {"cauchy 3": {}}
    arms |= {f"cauchy {c}": {"c": c} for c in (1.0, 2.0, 5.0)}
    arms |= {
        f"{kind} {c}": {"cost": kind, "c": c}
        for kind in ("geman", "welsch")
        for c in (3.0, 6.0)
    }
    arms |= {
        "isotropic": {"iso": True},
        "uniform smoothness": {"flat": True},
        "isotropic, uniform": {"iso": True, "flat": True},
        "6 steps": {"iters": 6},
        "5 steps, depth last": {"last": True},
        "2 steps": {"iters": 2},
    }
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images: Tensor = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            row = {"scene": scene, "backbone": score(rig, depth)}
            for arm, kw in arms.items():
                jm.robust_cost, jm.robust_weight = COSTS[kw.get("cost", "cauchy")]
                cfg = replace(CFG, c_reproj=kw.get("c", CFG.c_reproj))
                if kw.get("flat"):
                    cfg = replace(cfg, sigma_image=1e3)
                used = isotropic(m) if kw.get("iso") else m
                cams, found = jm.solve(
                    images, rig, depth, used, cfg, iters=kw.get("iters", 5), cg=30
                )[:2]
                if kw.get("last"):
                    cams, found = jm.solve(
                        images,
                        replace(cams, world_to_cam=cams.world_to_cam),
                        depth,
                        used,
                        cfg,
                        iters=3,
                        cg=30,
                        move=False,
                    )[:2]
                row[arm] = score(cams, found)
            jm.robust_cost, jm.robust_weight = CAUCHY
            rows.append(row)
            print(
                name,
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()},
                flush=True,
            )
            del m, saved
            torch.cuda.empty_cache()
        log[name] = rows
        base = np.array([r["cauchy 3"] for r in rows])
        for arm in ("backbone", *arms):
            x = np.array([r[arm] for r in rows])
            print(
                f"{name:12s} {arm:20s} mean {x.mean():.3f} median {np.median(x):.3f} better than cauchy 3 on {(x < base).sum()}",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
