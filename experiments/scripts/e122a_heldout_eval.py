"""E122a: Deja View against the MAP BA on a held-out dataset without labels.

The scenes are scored as `scene_eval` scores Hypersim, through the same functions: each
variant of the `dense_ba` file is run by `scene_eval.refine_variant` on the cached Deja
View geometry and RoMa v2 matches, its per-pixel points aligned onto the ground truth
by one Umeyama Sim(3) on the pixels and scored by `labeled.surface_metrics`, its poses
by `labeled.pose_auc`. Label scores are left out, as the dataset has none (as E35 kept
ETH3D apart from `scene_eval`). The scene needs no masks or normals: the MAP BA reads
neither, so they are left empty.

Writes `runs/<cfg>-<time>/run.yaml`: config, git hash, scores per scene and variant,
and their means.

uv run python experiments/scripts/e122a_heldout_eval.py --cfg configs/e122a_hiroom.yaml
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.analysis.scene_eval import (
    SceneInputs,
    git_hash,
    map_scene,
    refine_variant,
)
from src.evaluation.labeled import (
    LabeledCloud,
    ground_truth_cloud,
    mean,
    pose_auc,
    surface_metrics,
    umeyama,
)
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.splits import scene_folders
from src.loaders.views import Views
from src.refinement.multiview import RefineConfig, scene_from_geometry
from src.segmentation.base import Segmentation


def load_scene(raw: dict, name: str, device: torch.device) -> SceneInputs:
    """Load views, ground truth and geometry; masks and normals stay empty."""
    folder = Path(raw["root"]) / name
    views = Views.load(folder / f"{raw['views']}.npz")
    gt = GroundTruth.load(folder / f"gt_{raw['views']}.npz")
    geometry = Geometry.load(folder / f"{raw['backbone']}_{raw['views']}.npz")
    scene = scene_from_geometry(geometry).to(device)
    labels = Segmentation.empty(*gt.depth.shape)
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    normals = torch.zeros(*gt.depth.shape, 3, device=device)
    return SceneInputs(views, gt, geometry, scene, normals, labels, truth)


def score(
    truth: LabeledCloud, points: np.ndarray, poses: np.ndarray, gt: np.ndarray
) -> dict:
    """Align per-pixel points (V, H, W, 3) by Umeyama on the pixels; scene scores."""
    assert truth.pixels is not None
    pred = points[truth.pixels].astype(np.float64)
    found = np.isfinite(pred).all(1)
    s, rotation, t = umeyama(pred[found], truth.points[found])
    metrics = surface_metrics(s * pred @ rotation.T + t, truth, [])
    metrics.pop("surface_per_class")
    return metrics | pose_auc(poses, gt) | {"scale": float(s)}


def main() -> None:
    """Run and score every scene of the split; see the module docstring."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, required=True)
    args = parser.parse_args()
    raw = yaml.safe_load(args.cfg.read_text())
    raw |= yaml.safe_load(Path(raw["dense_ba"]).read_text())
    base = RefineConfig()
    device = torch.device(base.device)
    names = scene_folders(Path(raw["dataset"]), [raw["split"]])[raw["split"]]
    scores: dict[str, dict[str, dict]] = {}
    for name in names:
        inputs = load_scene(raw, name, device)
        shared = map_scene(raw, name, inputs)
        gt_poses = inputs.views.cam_to_world.astype(np.float64)
        scores[name] = {}
        for variant in raw["variants"]:
            seconds, _, _, points, poses = refine_variant(
                inputs, variant, base, None, shared
            )
            result = score(inputs.truth, points, poses, gt_poses)
            scores[name][variant["name"]] = result | {"refinement_s": seconds}
            shown = " | ".join(
                f"{k} {result[k]:.3f}"
                for k in (
                    "chamfer_cm",
                    "fscore_5cm",
                    "normal_consistency",
                    "pose_auc_3",
                )
            )
            print(f"{name} | {variant['name']} | {shown}", flush=True)
    means = {
        v["name"]: {
            k: mean([scores[n][v["name"]][k] for n in names])
            for k in scores[names[0]][v["name"]]
        }
        for v in raw["variants"]
    }
    for v, m in means.items():
        print(f"mean | {v} | chamfer {m['chamfer_cm']:.3f}", flush=True)
    out = Path(raw["output_dir"]) / f"{args.cfg.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    record = {"config": raw, "git": git_hash(), "scenes": scores, "mean": means}
    (out / "run.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
