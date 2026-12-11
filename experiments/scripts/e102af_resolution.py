"""E102af: RoMa v2 by input resolution and passes, on the calibration scenes.

Each setting matches Déjà View's covisible pairs, then the joint energy with the camera
prior and one shared focal length is solved for both backbones.

`uv run python -m experiments.scripts.e102af_resolution`
"""

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102ae_matching import map_confidence, ranked_pairs, remembered
from experiments.scripts.e102ae_rethink import timed
from experiments.scripts.e102af_loopmap_hq import frames
from experiments.scripts.e102af_oracle import targets
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip
from resdba.matches import DirectedWarp, Matches, grid_correspondences  # isort: skip

OUT = Path("runs/e102af_resolution.json")
CFG = JointConfig(sigma_pose=0.003)
NAMES = ("dejaview_k16", "loopmap768")
SETTINGS = {  # first pass, second pass or 0, from the 1024 x 768 originals
    "512": (512, 0, False),
    "512 originals": (512, 0, True),
    "800 originals": (800, 0, True),
    "512 > 1024": (512, 1024, False),
    "512 > 1024 originals": (512, 1024, True),
    "800 > 1280": (800, 1280, False),
    "800 > 1280 originals": (800, 1280, True),
}


@torch.inference_mode()
def match(
    model: torch.nn.Module,
    pictures: torch.Tensor,
    pairs: list,
    passes: tuple,
    size: tuple,
    cfg: JointConfig = CFG,
) -> Matches:
    """Match `pairs` of (V, H, W, 3) pictures; pixels are those of an image of `size`."""

    def square(side: int) -> tuple:
        x = pictures.permute(0, 3, 1, 2).split(1)
        return tuple(
            F.interpolate(i, (side, side), mode="bicubic", antialias=True) for i in x
        )

    low = square(passes[0])
    high = square(passes[1]) if passes[1] else (None,) * len(low)
    encoder, model.bidirectional, parts = model.f, True, []
    model.__dict__["_modules"].pop("f")
    model.f = remembered(encoder, {})
    for i, j in pairs:
        out = model(low[i], low[j], high[i], high[j])
        for key in ("warp_AB", "warp_BA", "confidence_AB", "confidence_BA"):
            coarse = out[key].permute(0, 3, 1, 2)
            if coarse.shape[-1] != (passes[1] or passes[0]):
                full = (passes[1] or passes[0],) * 2
                out[key] = F.interpolate(coarse, full, mode="bilinear").permute(
                    0, 2, 3, 1
                )
        warps = [
            DirectedWarp(
                out[f"warp_{w}"][0], *map_confidence(out[f"confidence_{w}"][0])
            )
            for w in ("AB", "BA")
        ]
        for a, b, (fwd, back) in ((i, j, warps), (j, i, warps[::-1])):
            at, to, precision = grid_correspondences(fwd, back, size, cfg)
            n = len(at)
            parts.append(
                (
                    torch.full((n,), a),
                    torch.full((n,), b),
                    at.cpu(),
                    to.cpu(),
                    precision.cpu(),
                )
            )
    del model.f
    model.f = encoder
    return Matches(*(torch.cat(p) for p in zip(*parts, strict=True)))


def main() -> None:
    """Score every setting on every scene."""
    model, log = load_roma(), []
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
        originals = torch.from_numpy(frames(views, scene)).cuda().float() / 255
        row: dict = {"scene": scene, "pairs": len(pairs)}
        for label, (low, high, full) in SETTINGS.items():
            model.cuda()
            found, seconds = timed(
                match,
                model,
                originals if full else images,
                pairs,
                (low, high),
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
