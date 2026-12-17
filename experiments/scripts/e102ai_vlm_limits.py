"""E102ai: what limits answers about a room, its geometry or its labels.

A 3D-aware language model would read three things off our reconstruction: how many objects
of a class, how large one is, how far two are apart (the numeric questions of VSI-Bench,
Yang et al. 2025). No model is asked here: the answers are computed from the labelled
points and scored by VSI-Bench's mean relative accuracy, with geometry and labels swapped
for ground truth in turn. A class that occurs once names an object; a missing one scores 0.

`uv run python -m experiments.scripts.e102ai_vlm_limits`
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_train import STEM, rig_of
from experiments.scripts.e102ah_combinations import solved
from src.analysis.filters import pixel_footprint
from src.evaluation.labeled import umeyama
from src.evaluation.reader import answers, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

from resdba.edge_snap import snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102ai_vlm_limits.json")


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
