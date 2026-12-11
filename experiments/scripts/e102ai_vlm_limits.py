"""E102ai: what limits answers about a room, its geometry or its labels.

A 3D-aware language model would read three things off our reconstruction: how many objects
of a class, how large one is, how far two are apart (the numeric questions of VSI-Bench,
Yang et al. 2025). No model is asked here: the answers are computed from the labelled
points and scored by VSI-Bench's mean relative accuracy, with geometry and labels swapped
for ground truth in turn. A class that occurs once names an object; a missing one scores 0.

`uv run python -m experiments.scripts.e102ai_vlm_limits`
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_train import STEM, rig_of
from experiments.scripts.e102ah_combinations import solved
from src.analysis.filters import pixel_footprint
from src.evaluation.labeled import umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import STUFF_BASE, GroundTruth
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

from resdba.edge_snap import snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102ai_vlm_limits.json")
LEAST = 500  # pixels over all views below which nothing counts as an object
VAGUE = {
    "otherstructure",
    "otherfurniture",
    "otherprop",
    "unknown",
    "wall",
    "floor",
    "ceiling",
}
LEVELS = np.arange(0.5, 0.96, 0.05)


def accuracy(guess: float, real: float) -> float:
    """VSI-Bench's mean relative accuracy of one number."""
    return float(np.mean(abs(guess - real) / real < 1 - LEVELS))


def objects(
    ids: np.ndarray, classes: dict, points: np.ndarray, valid: np.ndarray
) -> dict[str, list[np.ndarray]]:
    """Point sets per class, largest object first."""
    out: dict = {}
    kept = ids[valid]
    cloud = points[valid]
    for i, n in zip(*np.unique(kept[kept >= 0], return_counts=True), strict=True):
        if n >= LEAST and i < STUFF_BASE and classes[int(i)] not in VAGUE:
            out.setdefault(classes[int(i)], []).append(cloud[kept == i])
    return {c: sorted(v, key=len, reverse=True) for c, v in out.items()}


def size(cloud: np.ndarray) -> float:
    """Longest principal extent between the 2nd and 98th percentile."""
    cloud = cloud - cloud.mean(0)
    across = (
        cloud
        @ np.linalg.svd(cloud[:: max(1, len(cloud) // 5000)], full_matrices=False)[2].T
    )
    return float((np.percentile(across, 98, 0) - np.percentile(across, 2, 0)).max())


def apart(a: np.ndarray, b: np.ndarray) -> float:
    """Distance of the closest points, robust to a few flying ones."""
    d = cKDTree(b[:: max(1, len(b) // 5000)]).query(a[:: max(1, len(a) // 5000)])[0]
    return float(np.percentile(d, 1))


def answers(real: dict, guess: dict) -> dict[str, list[float]]:
    """Scores of every question of one scene."""
    once = sorted(c for c, v in real.items() if len(v) == 1)
    out: dict = {
        "count": [accuracy(len(guess.get(c, [])), len(v)) for c, v in real.items()]
    }
    out["size"] = [
        accuracy(size(guess[c][0]), size(real[c][0])) if c in guess else 0.0
        for c in once
    ]
    out["distance"] = []
    for a, b in combinations(once, 2):
        truth = apart(real[a][0], real[b][0])
        if truth > 0.2:
            out["distance"].append(
                accuracy(apart(guess[a][0], guess[b][0]), truth)
                if a in guess and b in guess
                else 0.0
            )
    return out


def main() -> None:
    """Score every scene with every pairing of geometry and labels."""
    log: dict = {}
    folders = sorted(Path("data/processed").glob("hypersim*/*_cam_*"))
    for folder in folders:
        seg_path = folder / f"sam3image-nyu40-t0.3_{STEM}.npz"
        if not seg_path.is_file():
            continue
        views, gt = (
            Views.load(folder / f"{STEM}.npz"),
            GroundTruth.load(folder / f"gt_{STEM}.npz"),
        )
        dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
        valid = gt.depth > 0
        truth = gt_geometry(views, gt)
        clouds = {"true": truth.world_points().astype(np.float64)}
        raw = dv.world_points().astype(np.float64)
        s, r, t = umeyama(raw[valid], clouds["true"][valid])
        clouds["Déjà View"] = s * raw @ r.T + t
        prior = folder / f"depthpro_{STEM}.npz"
        if prior.is_file():
            metric = float(np.median(np.load(prior)["depth"] / dv.depth))
            clouds["Déjà View, scale from DepthPro"] = metric * raw
            clouds["Déjà View, its own scale"] = raw
        stored = Path(f"runs/e102af_final/{folder.name}_dejaview_k16.pt")
        if stored.is_file():
            m = Matches(**{f: x.cuda() for f, x in torch.load(stored).items()})
            depth, rig = rig_of(dv)
            images = torch.from_numpy(views.images).cuda().float() / 255
            with torch.no_grad():
                cams, d = solved(
                    images, shared(rig), depth.float(), m, "strong", smooth=True
                )
                d = snap_edges(
                    d,
                    torch.from_numpy(np.load(prior)["depth"].astype(np.float32))
                    .cuda()
                    .clamp_min(1e-3),
                    radius=7,
                    tau=0.05,
                )
                p = (
                    lift(
                        d.float(),
                        RepoCameras(cams.k.float(), cams.world_to_cam.float()),
                    )
                    .double()
                    .cpu()
                    .numpy()
                )
            s, r, t = umeyama(p[valid], clouds["true"][valid])
            clouds["refined"] = s * p @ r.T + t
            del m
        linked = working_associator().associate(Segmentation.load(seg_path), dv)
        side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
        merged = absorb_parts(
            merge_touching(linked, dv, side, 0.3),
            dv,
            side,
            (0.5, 0.1),
            set(linked.classes.values()) - {"wall", "floor", "ceiling"},
        )
        labels = {
            "true": (gt.instance_ids, gt.classes),
            "SAM 3": (linked.instance_ids, linked.classes),
            "SAM 3, parts merged": (merged.instance_ids, merged.classes),
        }
        real = objects(*labels["true"], clouds["true"], valid)
        row: dict = {}
        for g, cloud in clouds.items():
            for name, (ids, classes) in labels.items():
                if g in ("true", "Déjà View", "refined") or name == "true":
                    row[f"{g} geometry, {name} labels"] = answers(
                        real, objects(ids, classes, cloud, valid)
                    )
        log[folder.name] = row
        print(
            folder.parent.name,
            folder.name,
            {k: len(v) for k, v in next(iter(row.values())).items()},
            {
                k: round(float(np.mean([x for q in v.values() for x in q])), 2)
                for k, v in row.items()
            },
            flush=True,
        )
        OUT.write_text(json.dumps(log, indent=1))
    for name in dict.fromkeys(k for r in log.values() for k in r):
        rows = [r[name] for r in log.values() if name in r]
        text = {
            q: round(100 * float(np.mean([np.mean(r[q]) for r in rows if r[q]])), 1)
            for q in ("count", "size", "distance")
        }
        print(
            f"vlm {name:55s} scenes {len(rows):2d} {text} all {np.mean(list(text.values())):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
