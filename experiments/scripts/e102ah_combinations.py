"""E102ah: every combination of smoothness, prior strength and edge snap.

A match sits on one pixel of each 2 x 2 block. Without smoothness it moves the whole
block; otherwise three pixels of four could not move at all.

`uv run python -m experiments.scripts.e102ah_combinations`
"""

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_joint_map import Joint, JointConfig, minimize
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import Cameras  # isort: skip
from resdba.edge_snap import snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102ah_combinations.json")
CFG = JointConfig(sigma_pose=0.003)


PRIORS = {
    "strong": {"sigma_anchor": 0.04},
    "weak": {"sigma_anchor": 1.0, "sigma_view": 10.0},
    "measured": {"sigma_anchor": 0.01},
}


def solved(
    images: Tensor, rig: Cameras, depth: Tensor, m: Matches, prior: str, *, smooth: bool
) -> tuple[Cameras, Tensor]:
    """Run the joint solve under one prior, with or without the smoothness."""
    cfg = replace(CFG, **PRIORS[prior], **({} if smooth else {"sigma_smooth": 10.0}))
    problem = Joint.build(images, rig, depth, m, cfg)
    pose, delta, _ = minimize(
        problem,
        rig.world_to_cam.double(),
        torch.zeros_like(problem.start),
        10,
        30,
        move=True,
        tol=0.0,
    )
    if not smooth:
        delta = delta[:, ::2, ::2].repeat_interleave(2, 1).repeat_interleave(2, 2)
    return replace(rig, world_to_cam=pose), (problem.start + delta).exp()


def flying(depth: Tensor, truth: Tensor) -> float:
    """Share (%) of pixels near a true edge that lie between its two sides."""
    valid = truth > 0
    ratio = (
        (truth / depth).masked_fill(~valid, torch.nan).flatten(1).nanmedian(1).values
    )
    x = (ratio[:, None, None] * depth).log()
    real = truth.clamp_min(1e-6).log()
    far = F.max_pool2d(real.masked_fill(~valid, -torch.inf)[:, None], 7, 1, 3)[:, 0]
    near = -F.max_pool2d((-real).masked_fill(~valid, -torch.inf)[:, None], 7, 1, 3)[
        :, 0
    ]
    edge = valid & (far - near > 0.1)
    gap = torch.full_like(x, torch.inf)
    padded = F.pad(
        real.masked_fill(~valid, torch.inf)[:, None], (3, 3, 3, 3), value=torch.inf
    )[:, 0]
    height, width = x.shape[1:]
    for v in range(7):
        for u in range(7):
            gap = gap.minimum((x - padded[:, v : v + height, u : u + width]).abs())
    between = (x > near + 0.03) & (x < far - 0.03) & (gap > 0.03)
    return 100 * float((between & edge).sum() / edge.sum())


def arms(
    images: Tensor, rig: Cameras, depth: Tensor, far: Tensor, m: Matches
) -> Iterator[tuple]:
    """Yield the name, cameras and depth of every combination."""

    def snap(d: Tensor) -> Tensor:
        return snap_edges(d, far, radius=CFG.snap_radius, tau=CFG.snap_tau)

    yield "backbone", rig, depth
    clean = snap(depth)
    yield "backbone, snap", rig, clean
    for prior in PRIORS:
        for smooth in (True, False):
            name = f"{prior} prior, {'smooth' if smooth else 'no smoothing'}"
            cams, d = solved(images, rig, depth, m, prior, smooth=smooth)
            yield name, cams, d
            yield f"{name}, snap last", cams, snap(d)
            if prior != "measured":
                yield (
                    f"{name}, snap first",
                    *solved(images, rig, clean, m, prior, smooth=smooth),
                )


def summary(log: dict) -> None:
    """Print the score of every combination and its paired gap to the best."""
    rows = [r for backbone in log.values() for r in backbone]
    names = [k for k in rows[0] if k != "scene"]
    score = {
        n: np.array([np.log(r[n][0] / r["backbone"][0]) for r in rows]) for n in names
    }
    best = min(names, key=lambda n: score[n].mean())
    for n in sorted(names, key=lambda n: score[n].mean()):
        gap = score[n] - score[best]
        se = gap.std(ddof=1) / len(gap) ** 0.5
        means = "  ".join(
            f"{np.mean([r[n][0] for r in b]):.3f} / {np.median([r[n][0] for r in b]):.3f} cm, {np.mean([r[n][1] for r in b]):.1f} % flying"
            for b in log.values()
        )
        tie = "tie" if gap.mean() <= se else ""
        print(
            f"comb {n:38s} {100 * np.expm1(score[n].mean()):+6.1f} %, gap {100 * gap.mean():5.1f} se {100 * se:4.1f} {tie:3s} | {means}",
            flush=True,
        )


def main() -> None:
    """Score every combination on every train scene."""
    log: dict = {}
    with ThreadPoolExecutor(2) as pool:
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            score, truth = scorer(views, gt), torch.from_numpy(gt.depth).cuda().float()
            images = torch.from_numpy(views.images).cuda().float() / 255
            far = (
                torch.from_numpy(
                    np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float32)
                )
                .cuda()
                .clamp_min(1e-3)
            )
            for name in ("dejaview_k16", "loopmap768"):
                depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
                saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")[
                    "matches"
                ]
                m = Matches(**{f: t.cuda() for f, t in saved.items()})
                with torch.no_grad():
                    waiting = {
                        k: (pool.submit(score, c, d), flying(d.float(), truth))
                        for k, c, d in arms(images, shared(rig), depth.float(), far, m)
                    }
                row = {k: (f.result(), share) for k, (f, share) in waiting.items()}
                log.setdefault(name, []).append({"scene": folder.name, **row})
                OUT.write_text(json.dumps(log, indent=1))
                print(
                    name,
                    folder.name,
                    {k: round(v[0], 2) for k, v in row.items()},
                    flush=True,
                )
                del m, saved, waiting
                torch.cuda.empty_cache()
    summary(log)


if __name__ == "__main__":
    main()
