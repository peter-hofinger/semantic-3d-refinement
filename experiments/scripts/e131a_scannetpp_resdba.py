"""E131a: ResDBA against Deja View on ScanNet++ scenes, real captures with laser-scan GT.

ResDBA is `peter-hofinger/resdba` at its pinned commit in `data/third_party/resdba`, run
unchanged with its default config (RoMa v2 matches, DepthPro prior) on the cached Deja
View K16 depth and pinhole cameras of each scene (E130d's prep). Both outputs, and
ResDBA before its edge snap, are scored like `scene_eval`: one Umeyama Sim(3) on the GT
pixels, then the surface scores and pose AUC against the GT cameras. The object list of
E102ai is read off each geometry with the true labels on both sides, so only the
geometry differs.

E131b: `--true-k` gives Deja View's geometry the true intrinsics before anything runs,
to test whether ResDBA's pose loss on ScanNet++ comes from Deja View's (its centred
principal point, its focal) that ResDBA cannot change.

`uv run python -m experiments.scripts.e131a_scannetpp_resdba --out=<json> [--true-k]
<folder> ...`
"""

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

for third_party in ("data/third_party/resdba", "data/third_party/romav2/src"):
    sys.path.insert(0, str(Path(third_party).resolve()))

from experiments.scripts.e102ai_vlm_limits import answers, objects
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    align_output,
    ground_truth_cloud,
    pose_auc,
    surface_metrics,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba import ResDBAConfig, refine  # isort: skip

STEM = "views_n20_uniform_504"
CACHE = Path("runs/e131a_cache")


def resdba(views: Views, dv: Geometry, cache: Path) -> tuple[Geometry, Geometry, float]:
    """ResDBA's output and its output before the edge snap, from Deja View's; seconds."""
    k = torch.from_numpy(dv.intrinsics.astype(np.float64))
    k[:, :2, 2] -= 0.5
    start = time.perf_counter()
    out = refine(
        torch.from_numpy(views.images).float() / 255,
        torch.from_numpy(dv.depth.astype(np.float64)),
        k,
        torch.linalg.inv(torch.from_numpy(dv.cam_to_world.astype(np.float64))),
        ResDBAConfig(),
        device="cuda",
        cache_dir=cache,
    )
    seconds = time.perf_counter() - start
    cam_to_world = torch.linalg.inv(out.world_to_cam).cpu().numpy().astype(np.float32)
    final, before = (
        Geometry(
            d.cpu().numpy().astype(np.float32),
            dv.confidence,
            dv.intrinsics,
            cam_to_world,
        )
        for d in (out.depth, out.depth_stage2)
    )
    return final, before, seconds


def scores(geometry: Geometry, views: Views, gt: GroundTruth, truth_list: dict) -> dict:
    """Surface scores, pose AUC and the object list of one output."""
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    points = geometry.world_points()
    pred, _, align = align_output(truth, points)
    out = surface_metrics(pred, truth, [])
    del out["surface_per_class"]
    out |= pose_auc(geometry.cam_to_world, views.cam_to_world)
    aligned = points.astype(np.float64) @ align[:3, :3].T + align[:3, 3]
    listed = answers(
        truth_list, objects(gt.instance_ids, gt.classes, aligned, gt.depth > 0)
    )
    out |= {
        f"list_{k}": float(np.mean(v)) if v else float("nan") for k, v in listed.items()
    }
    return out


def main() -> None:
    """Score every folder, writing the json after each scene."""
    out_arg = next(a for a in sys.argv[1:] if a.startswith("--out="))
    path = Path(out_arg.removeprefix("--out="))
    folders = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    log = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        views = Views.load(folder / f"{STEM}.npz")
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
        assert dv.depth.shape == gt.depth.shape == views.images.shape[:3], folder
        if "--true-k" in sys.argv:
            dv = dataclasses.replace(dv, intrinsics=views.intrinsics)
        refined, stage2, seconds = resdba(views, dv, CACHE / folder.name)
        real = Geometry(gt.depth, gt.depth, views.intrinsics, views.cam_to_world)
        truth_list = objects(
            gt.instance_ids, gt.classes, real.world_points(), gt.depth > 0
        )
        row = {
            name: scores(g, views, gt, truth_list)
            for name, g in (
                ("Deja View", dv),
                ("ResDBA", refined),
                ("ResDBA stage 2", stage2),
            )
        }
        row["seconds"] = seconds
        log["scenes"][folder.name] = row
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(log, indent=1))
        print(
            folder.name,
            f"{seconds:.0f} s",
            {
                n: round(r["chamfer_cm"], 3)
                for n, r in row.items()
                if isinstance(r, dict)
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
