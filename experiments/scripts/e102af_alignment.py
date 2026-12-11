"""E102af: how much of the edge snap's gain is the evaluation's alignment.

Umeyama's least squares over all pixels follows far-off floaters, so removing them also
moves every other point. Scores the joint solution and its snaps under the alignment of
the other, and under one fitted without the farthest 20 % of pixels (three rounds).
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102ae_rethink import (
    Case,
    evidence_snap,
    joint,
    load_cases,
    stage3,
)
from src.evaluation.labeled import umeyama
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift

OUT = Path("runs/e102ae_rethink/alignment.json")


def points_of(case: Case, cams: object, depth: torch.Tensor) -> np.ndarray:
    """Scored pixels' points before alignment."""
    rig = RepoCameras(cams.k.float(), cams.world_to_cam.float())
    return lift(depth.float(), rig).double().cpu().numpy()[case.cache.inp.truth.pixels]


def chamfer(case: Case, points: np.ndarray, fit: tuple) -> float:
    """Chamfer distance in cm under one similarity."""
    scale, rotation, shift = fit
    moved = scale * points @ rotation.T + shift
    truth = case.cache.inp.truth.points
    there = case.cache.gt_tree.query(moved, workers=-1)[0].mean()
    back = cKDTree(moved).query(truth, workers=-1)[0].mean()
    return 50 * float(there + back)


def trimmed(points: np.ndarray, truth: np.ndarray) -> tuple:
    """Similarity fitted to the closest 80 % of pixel pairs."""
    keep = np.ones(len(points), dtype=bool)
    for _ in range(4):
        fit = umeyama(points[keep], truth[keep])
        gap = np.linalg.norm(fit[0] * points @ fit[1].T + fit[2] - truth, axis=1)
        keep = gap <= np.quantile(gap, 0.8)
    return fit


def main() -> None:
    """Score every dev case."""
    log = []
    for case in load_cases():
        with torch.no_grad():
            cams, depth = joint(case, case.cameras, case.depth)
            clouds = {
                "backbone": points_of(case, case.cameras, case.depth),
                "solved": points_of(case, cams, depth),
                "snapped": points_of(
                    case, cams, evidence_snap(case, cams, depth, mask="near", rounds=2)
                ),
                "snapped by DepthPro": points_of(
                    case, cams, stage3(case, cams, depth)[1]
                ),
            }
        truth = case.cache.inp.truth.points
        fits = {name: umeyama(p, truth) for name, p in clouds.items()}
        row = {"split": case.split, "scene": case.cache.name}
        for name, p in clouds.items():
            row[name] = chamfer(case, p, fits[name])
            row[f"{name}, trimmed fit"] = chamfer(case, p, trimmed(p, truth))
        row["solved, snapped's fit"] = chamfer(case, clouds["solved"], fits["snapped"])
        row["snapped, solved's fit"] = chamfer(case, clouds["snapped"], fits["solved"])
        log.append(row)
        print(
            {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()},
            flush=True,
        )
    for split in ("DV", "LM"):
        mean = {
            k: round(float(np.mean([r[k] for r in log if r["split"] == split])), 3)
            for k in log[0]
            if k not in ("split", "scene")
        }
        print(split, mean)
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
