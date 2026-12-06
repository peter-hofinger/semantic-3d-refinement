"""E102a: score the autoresearch run's photometric bundle adjustment on Hypersim (issue #102).

The method (`src/refinement/photo_ba.py`) adjusts Déjà View's depth, poses and focal
length against the images; this script feeds it a scene's cached inputs, lifts its
output with its own refined cameras and scores it as `scene_eval` scores every output:
one Umeyama Sim(3) on the pixels with ground truth, accuracy, completeness and
Chamfer (`evaluation.labeled`). Rows per scene:
  - `Déjà View`: the backbone's pinhole-fit rays, unclamped, exactly `scene_eval`'s row
    (dev mean 3.500 cm, E27a), the check that this script scores as the repo does;
  - `Déjà View, clamped`: the same depth clamped to the method's output range, the
    denominator of the protocol's ratio;
  - every arm of the config, its Chamfer over the clamped Déjà View's.
The per-scene ratio and its geometric mean over scenes are the protocol's score (issue
#102 used 12 SAGE-10k scenes and a t-test; three Hypersim dev scenes only give a mean
and the per-scene spread). Writes `runs/<cfg>-<time>/{run.yaml, results.npz}`, the
refined depth, poses and focal of every arm for the figures.

  uv run python -m experiments.scripts.e102a_run --cfg configs/e102a_photo_ba.yaml
"""

import argparse
import dataclasses
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from src.analysis.scene_eval import git_hash, split_scenes
from src.evaluation.labeled import (
    LabeledCloud,
    align_output,
    ground_truth_cloud,
    surface_metrics,
)
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry
from src.refinement.photo_ba import (
    BAInputs,
    PhotoBAConfig,
    refine,
    world_points,
)
from src.segmentation.base import Segmentation

BEDROOM = "ai_006_007_cam_00"
RAW, CLAMPED = "Déjà View", "Déjà View, clamped"
LIFT_TOLERANCE_M = 1e-3  # the pinhole lift against the scene's rays
WORKERS = 3  # scoring processes; each also uses every core for its KD-tree queries


def method_config(raw: dict, arm: dict) -> PhotoBAConfig:
    """Return the method's config with the arm's overrides, lists as tuples."""
    merged = raw["photo_ba"] | arm.get("photo_ba", {})
    return PhotoBAConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in merged.items()}
    )


def segment_ids(raw: dict, folder: Path, kind: str, shape: tuple) -> torch.Tensor:
    """Return (N, H, W) int64 instance ids: SAM 2.1's, SAM 3's, or one per view."""
    match kind:
        case "none":
            ids = np.zeros(shape, np.int64)
        case "sam2":
            ids = np.load(folder / f"sam2_{raw['views']}.npz")["instance_ids"]
        case "sam3":
            stem = raw["segmentations"]["sam3"]
            ids = Segmentation.load(folder / f"{stem}_{raw['views']}.npz").instance_ids
        case _:
            msg = f"unknown segments: {kind}"
            raise ValueError(msg)
    assert ids.shape == shape, (ids.shape, shape)
    return torch.from_numpy(ids.astype(np.int64))


def load_scene(raw: dict, name: str, device: torch.device) -> tuple[BAInputs, dict]:
    """Return the method's inputs for one scene (no ground truth) and its raw lift."""
    folder = Path(raw["root"]) / name
    views = Views.load(folder / f"{raw['views']}.npz")
    geometry = Geometry.load(folder / f"{raw['backbone']}_{raw['views']}.npz")
    scene = scene_from_geometry(geometry)
    n, h, w = scene.depth.shape
    c2w = torch.eye(4).repeat(n, 1, 1)
    c2w[:, :3, :3], c2w[:, :3, 3] = scene.rotation, scene.center
    lifted = world_points(scene.depth, scene.k, c2w)
    rays = points_from_rays(scene.depth.double(), scene.rays.double()).float()
    assert (lifted - rays).abs().max() < LIFT_TOLERANCE_M, "scene is not a pinhole"
    images = torch.from_numpy(views.images.astype(np.float32) / 255.0)
    gray = 0.299 * images[..., 0] + 0.587 * images[..., 1] + 0.114 * images[..., 2]
    normals = torch.from_numpy(
        np.load(folder / f"{raw['normals']}_{raw['views']}.npz")["normals"]
    )
    normals = torch.nn.functional.normalize(normals, dim=-1)
    normals = normals * torch.where(normals[..., 2:3] > 0, -1.0, 1.0)  # face the camera
    prior = np.load(folder / f"{raw['prior_depth']}_{raw['views']}.npz")["depth"]
    inputs = BAInputs(
        depth=scene.depth,
        confidence=scene.conf,
        k=scene.k,
        cam_to_world=c2w,
        gray=gray,
        normals=normals,
        prior_depth=torch.from_numpy(prior.astype(np.float32)).clamp_min(1e-3),
        segments=segment_ids(raw, folder, "none", (n, h, w)),
    )
    return inputs.to(device), {"points": rays.numpy().astype(np.float64)}


def score(truth: LabeledCloud, points: np.ndarray) -> dict[str, float]:
    """Return accuracy, completeness and Chamfer (cm) after one Umeyama on the pixels."""
    pred, _, _ = align_output(truth, points)
    out = surface_metrics(pred, truth, [])
    return {k: out[k] for k in ("accuracy_cm", "completeness_cm", "chamfer_cm")}


def lift(
    depth: torch.Tensor, k: torch.Tensor, cam_to_world: torch.Tensor
) -> np.ndarray:
    """Return the world points (N, H, W, 3) float64, lifted exactly on the CPU."""
    return world_points(
        depth.cpu().double(), k.cpu().double(), cam_to_world.cpu().double()
    ).numpy()


def main() -> None:
    """Score every arm on the splits' scenes; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["dev"])
    args = parser.parse_args()
    raw = yaml.safe_load(args.cfg.read_text())
    torch.set_float32_matmul_precision(raw["matmul_precision"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = [n for names in split_scenes_of(raw, args.splits).values() for n in names]
    out = Path(raw["output_dir"]) / f"{args.cfg.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    rows = [RAW, CLAMPED] + [a["name"] for a in raw["arms"]]
    jobs, logs, arrays = {}, {}, {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(WORKERS, mp_context=context) as pool:
        for name in scenes:
            folder = Path(raw["root"]) / name
            gt = GroundTruth.load(folder / f"gt_{raw['views']}.npz")
            views = Views.load(folder / f"{raw['views']}.npz")
            truth = ground_truth_cloud(
                gt.depth,
                gt.instance_ids,
                gt.classes,
                views.intrinsics,
                views.cam_to_world,
            )
            inputs, raw_lift = load_scene(raw, name, device)
            jobs[name, RAW] = pool.submit(score, truth, raw_lift["points"])
            clamp = inputs.depth.clamp(*PhotoBAConfig().depth_range)
            points = lift(clamp, inputs.k, inputs.cam_to_world)
            jobs[name, CLAMPED] = pool.submit(score, truth, points)
            for arm in raw["arms"]:
                cfg = method_config(raw, arm)
                ids = segment_ids(
                    raw, folder, arm["segments"], tuple(inputs.depth.shape)
                )
                arm_inputs = dataclasses.replace(inputs, segments=ids.to(device))
                if not logs:  # so the first arm's time is not the CUDA start
                    refine(arm_inputs, dataclasses.replace(cfg, levels=(1,), steps=1))
                result = refine(arm_inputs, cfg)
                points = lift(result.depth, result.k, result.cam_to_world)
                jobs[name, arm["name"]] = pool.submit(score, truth, points)
                logs[name, arm["name"]] = result.log
                key = f"{name}/{arm['name']}"
                arrays[f"{key}/depth"] = result.depth.cpu().numpy()
                arrays[f"{key}/cam_to_world"] = result.cam_to_world.cpu().numpy()
                arrays[f"{key}/k"] = result.k.cpu().numpy()
                print(
                    f"{name} | {arm['name']} | refined in {result.log['seconds']:.1f} s",
                    flush=True,
                )
            del inputs
            torch.cuda.empty_cache()
        scores = {key: job.result() for key, job in jobs.items()}
    for name in scenes:
        for arm in raw["arms"]:
            row = scores[name, arm["name"]]
            row["ratio"] = row["chamfer_cm"] / scores[name, CLAMPED]["chamfer_cm"]
        print(
            f"{name} | "
            + " | ".join(f"{r} {scores[name, r]['chamfer_cm']:.3f}" for r in rows),
            flush=True,
        )
    summary = summarize(raw, scenes, scores, logs)
    (out / "run.yaml").write_text(
        yaml.safe_dump(
            {"config": raw, "git": git_hash(), **summary},
            sort_keys=False,
            allow_unicode=True,
        )
    )
    np.savez_compressed(out / "results.npz", **arrays)
    print(f"wrote {out}")


def split_scenes_of(raw: dict, splits: list[str]) -> dict[str, list[str]]:
    """Return the scene folders per split; the cached views, ground truth and priors must exist."""
    shared = {
        "root": raw["root"],
        "views": raw["views"],
        "dataset": raw["dataset"],
        "backbone": raw["backbone"],
        "segmentation": raw["segmentations"]["sam3"],
        "normals": raw["normals"],
    }
    scenes = split_scenes(shared, splits)
    for names in scenes.values():
        for name in names:
            for stem in (raw["prior_depth"], raw["segmentations"]["sam2"]):
                path = Path(raw["root"]) / name / f"{stem}_{raw['views']}.npz"
                if not path.is_file():
                    raise FileNotFoundError(path)
    return scenes


def summarize(raw: dict, scenes: list[str], scores: dict, logs: dict) -> dict:
    """Return per-scene and mean scores per row, and the geometric mean of the ratios."""
    rows = [RAW, CLAMPED] + [a["name"] for a in raw["arms"]]
    out = {"scenes": {}, "mean": {}}
    for name in scenes:
        out["scenes"][name] = {
            r: scores[name, r] | logs.get((name, r), {}) for r in rows
        }
    for r in rows:
        mean = {
            k: float(np.mean([scores[n, r][k] for n in scenes]))
            for k in scores[scenes[0], r]
        }
        if "ratio" in mean:
            mean["ratio_geometric"] = float(
                np.exp(np.mean([np.log(scores[n, r]["ratio"]) for n in scenes]))
            )
            mean["seconds"] = float(np.mean([logs[n, r]["seconds"] for n in scenes]))
        out["mean"][r] = mean
        print(
            f"mean | {r} | " + " | ".join(f"{k} {v:.3f}" for k, v in mean.items()),
            flush=True,
        )
    return out


if __name__ == "__main__":
    main()
