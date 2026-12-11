"""E102af: estimate one shared focal length from the matches.

All views come from one camera, so the backbone's per-view focal lengths are noisy
readings of one number: take their median, then rescale it to where the joint energy,
minimized over cameras and depth, is lowest (a parabola through three solves).

`uv run python -m experiments.scripts.e102af_selfcal`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import Cameras  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_selfcal.json")
CFG = JointConfig(sigma_pose=0.003)
STEP = 0.006  # log focal length


def shared(rig: Cameras, gain: float = 0.0) -> Cameras:
    """Cameras with the median focal lengths times exp(gain)."""
    k = rig.k.clone()
    for axis in range(2):
        k[:, axis, axis] = rig.k[:, axis, axis].median() * np.exp(gain)
    return replace(rig, k=k)


def focal_gain(
    images: torch.Tensor, rig: Cameras, depth: torch.Tensor, m: Matches
) -> float:
    """Return the log rescaling of the shared focal length that minimizes the energy."""
    low, mid, high = (
        solve(images, shared(rig, g), depth, m, CFG, iters=3, cg=30)[2][-1]
        for g in (-STEP, 0.0, STEP)
    )
    bend = low - 2 * mid + high
    if bend <= 0:
        return 0.0
    return float(np.clip(STEP * (low - high) / (2 * bend), -2 * STEP, 2 * STEP))


def main() -> None:
    """Compare the backbone's, the shared, the fitted and the true intrinsics."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            gain = focal_gain(images, rig, depth, m)
            k = torch.from_numpy(views.intrinsics).cuda().float()
            k[:, :2, 2] -= 0.5
            error = lambda c: 100 * float((c.k[:, 0, 0] / k[:, 0, 0]).log().median())  # noqa: E731 - local
            arms = {
                "own": rig,
                "shared": shared(rig),
                "fitted": shared(rig, gain),
                "true": replace(rig, k=k),
            }
            row = {
                "scene": scene,
                "shared error %": error(arms["shared"]),
                "fitted error %": error(arms["fitted"]),
            }
            for arm, cams in arms.items():
                row[arm] = score(
                    *solve(images, cams, depth, m, CFG, iters=5, cg=30)[:2]
                )
            rows.append(row)
            print(
                name,
                {a: round(b, 3) if isinstance(b, float) else b for a, b in row.items()},
                flush=True,
            )
            del m, saved
            torch.cuda.empty_cache()
        log[name] = rows
        for arm in ("shared error %", "fitted error %"):
            print(
                f"{name} {arm}: median size {np.median([abs(r[arm]) for r in rows]):.3f}"
            )
        for arm in ("own", "shared", "fitted", "true"):
            x, base = (
                np.array([r[arm] for r in rows]),
                np.array([r["own"] for r in rows]),
            )
            print(
                f"{name} {arm:8s} mean {x.mean():.3f} median {np.median(x):.3f} better than own on {(x < base).sum()}",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
