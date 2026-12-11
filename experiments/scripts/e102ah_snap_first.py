"""E102ah: the edge snap before or after the joint solve, with and without smoothness.

`uv run python -m experiments.scripts.e102ah_snap_first`
"""

import json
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
from resdba.priors import DepthProPredictor, prior_depths  # isort: skip

OUT = Path("runs/e102ah_snap_first.json")
CFG = JointConfig(sigma_pose=0.003)
TAU = 0.05  # log-depth step that counts as an edge


def solved(
    images: Tensor, rig: Cameras, depth: Tensor, m: Matches, smoothing: str
) -> tuple[Cameras, Tensor]:
    """Run the joint solve with the smoothness on, off, or cut at the edges of `depth`."""
    cfg = replace(CFG, sigma_smooth=10.0) if smoothing == "off" else CFG
    problem = Joint.build(images, rig, depth, m, cfg)
    if smoothing == "cut":
        x, smooth = problem.start, problem.smooth
        across = (x[:, :, 1:] - x[:, :, :-1]).abs() < TAU
        down = (x[:, 1:] - x[:, :-1]).abs() < TAU
        problem = replace(
            problem,
            smooth=replace(
                smooth, across=smooth.across * across, down=smooth.down * down
            ),
        )
    pose, delta, _ = minimize(
        problem,
        rig.world_to_cam.double(),
        torch.zeros_like(problem.start),
        10,
        30,
        move=True,
        tol=0.0,
    )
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


def arms(images: Tensor, rig: Cameras, depth: Tensor, far: Tensor, m: Matches) -> dict:
    """Named cameras and depth of every order and smoothing."""

    def snap(d: Tensor) -> Tensor:
        return snap_edges(d, far, radius=CFG.snap_radius, tau=CFG.snap_tau)

    clean = snap(depth)
    moved = (clean != depth)[m.view_i, m.uv_i[:, 1], m.uv_i[:, 0]]
    fewer = Matches(**{f: getattr(m, f)[~moved] for f in m.__dataclass_fields__})
    out = {"backbone": (rig, depth), "backbone, snapped": (rig, clean)}
    for smoothing in ("on", "off", "cut"):
        cams, d = solved(images, rig, depth, m, smoothing)
        out[f"J, {smoothing}"] = (cams, d)
        out[f"J-3, {smoothing}"] = (cams, snap(d))
        cams, d = solved(images, rig, clean, m, smoothing)
        out[f"3-J, {smoothing}"] = (cams, d)
        out[f"3-J-3, {smoothing}"] = (cams, snap(d))
        out[f"3-J dropped, {smoothing}"] = solved(images, rig, clean, fewer, smoothing)
    return out


def main() -> None:
    """Score every arm on every train scene and print it against J-3 with smoothness."""
    folders = [next(ROOT.glob(f"{s}_cam_*")) for s in SCENES]
    predictor = None
    for folder in folders:
        path = folder / f"depthpro_{STEM}.npz"
        if not path.is_file():
            predictor = predictor or DepthProPredictor(torch.device("cuda"))
            images = (
                torch.from_numpy(Views.load(folder / f"{STEM}.npz").images)
                .cuda()
                .float()
                / 255
            )
            np.savez_compressed(path, depth=prior_depths(images, predictor).numpy())
    del predictor
    torch.cuda.empty_cache()
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        for folder in folders:
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            score, truth = scorer(views, gt), torch.from_numpy(gt.depth).cuda().float()
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            far = (
                torch.from_numpy(
                    np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float32)
                )
                .cuda()
                .clamp_min(1e-3)
            )
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            with torch.no_grad():
                row = {
                    k: (score(c, d), flying(d.float(), truth))
                    for k, (c, d) in arms(
                        images, shared(rig), depth.float(), far, m
                    ).items()
                }
            log.setdefault(name, []).append({"scene": folder.name, **row})
            OUT.write_text(json.dumps(log, indent=1))
            print(
                name,
                folder.name,
                {k: round(v[0], 2) for k, v in row.items()},
                flush=True,
            )
            del m, saved
            torch.cuda.empty_cache()
        base = np.array([r["J-3, on"] for r in log[name]])
        for label in [k for k in log[name][0] if k != "scene"]:
            x = np.array([r[label] for r in log[name]])
            gap = x[:, 0] - base[:, 0]
            print(
                f"snap {name} {label:18s} Chamfer {x[:, 0].mean():.3f} / {np.median(x[:, 0]):.3f} cm, {gap.mean():+.3f} se {gap.std(ddof=1) / len(x) ** 0.5:.3f}, worse on {(gap > 1e-3).sum()}; flying {x[:, 1].mean():.1f} %",
                flush=True,
            )


if __name__ == "__main__":
    main()
