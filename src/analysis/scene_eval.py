"""Score pipeline variants on the scenes of Hypersim's splits, all in the same way.

Per scene the inputs are cached: views, ground truth, backbone geometry, normals
(DSINE's from `dsine-predict`, or another source's `<normals>_<views>.npz` that the
config names, e.g. MoGe-3's in E21b) and per-view SAM 3 masks, linked across views on the backbone
geometry exactly as `run-pipeline` does. Every variant then refines the same backbone
geometry (`refiner: joint`, with the variant's overrides of `configs/refine.yaml`) or
keeps it (`refiner: none`), and its output, a labeled point per input pixel in the
first view's frame, is scored (`evaluation.labeled`): aligned onto the ground truth
by Umeyama on the pixels, then surface and label scores, per scene and per class. The
labels are the linked SAM 3 masks and are scored per pixel, so every variant has the
same label scores; refinement shows in the surface scores. A segmenter that links its
masks across views itself (SegVGGT) sets `linked: true`; its masks skip the association.
A joint variant's `segments` picks what the refiner groups by, for the segment ablation
(E8a): the linked masks (default), the ground truth's instances, none, or the linked
masks with their identities or boundaries corrupted (`variant_segments`); the labels
that are scored stay the linked masks.
A variant's `keep: q` cuts its output to the top fraction q of the pixels by instance
voxel density (`filters.instance_voxel_density`, E45's best filter), flagged on the
backbone's cloud: flag, refine every pixel, then drop the flagged (E27a). The dropped
pixels have no point, so they count for completeness only; the label scores are per
pixel and stay as they are. `keep_segments` picks the cut's instances as `segments`
picks the refiner's (`none`: plain voxel density, E86a). With `keep_by: <name>` the pixels are ranked instead by the
score `<name>_<views>.npz` holds in the scene's folder (key `keep`, higher keeps), such
as the 3D refiner's keep logit (issue #57), at the same fraction; `keep_with: density`
ranks by both scores (`filters.both`), and `keep_per: instance` cuts each instance to q.
With `fill` the pixels the cut drops are kept and get a new depth from their view's
kept pixels instead (`filters.fill_harmonic`, E58a): `plain`, `rgb` (edges weighted by
colour), `sam3` or `gt` (edges cut between the linked masks' or the ground truth's
instances).
The config names the splits that get an aggregate (`split_scores`) and those that keep
per-scene records. `surface: tsdf` with `tsdf: {voxel, trunc}` (metres) adds the fused
surface scores (`fused_*`, `evaluation.labeled`) next to the per-pixel ones; without
it (`surface: pixels`, the default) nothing changes.
Each output is also scored on its poses: pose AUC@3 and @30 against the GT cameras
(`evaluation.labeled.pose_auc`), the backbone's poses unless the variant moves them.
Every variant's `log` holds the refinement's own diagnostics, such as the disagreement
between overlapping views; it is not a score of the output.

`--dense-ba configs/map_ba.yaml` scores that file's variants instead: `refiner: map_ba`
runs `refinement.map_ba` up to the variant's `stage` on RoMa v2 matches (cached beside
the views), with the variant's overrides; its depth and poses replace the backbone's.
A `dmap` block and `refiner: dmap` run `refinement.dmap` the same way (E102m).
`refiner: file` scores a saved output, `file` with `{scene}` in its path (E102n).
The density cut counts the input depth's points, `keep_on: output` the refiner's (E102o).

`uv run python -m src.analysis.scene_eval --cfg configs/eval_hypersim.yaml --splits dev`
writes `runs/<cfg>-<time>/{run.yaml, results.npz}`; `scene_figures --run` draws it.
"""

import argparse
import dataclasses
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from src.analysis.filters import (
    both,
    fill_harmonic,
    instance_voxel_density,
    keep_top,
    keep_top_within,
    ranks,
)
from src.evaluation.labeled import (
    LabeledCloud,
    fused_metrics,
    ground_truth_cloud,
    pose_auc,
    score_output,
    split_scores,
    tsdf_points,
)
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.scene import NYU40
from src.loaders.kitti360.scene import CLASSES as KITTI360
from src.loaders.kitti360.scene import SKY
from src.loaders.splits import scene_folders
from src.loaders.views import Views
from src.refinement.cameras import Cameras
from src.refinement.dmap import DMapConfig, DMapScene, Rig, pixel_grid
from src.refinement.dmap import rays as pinhole_rays
from src.refinement.map_ba import MapBAConfig, MapScene
from src.refinement.multiview import (
    RefineConfig,
    Scene,
    disagreement_pct,
    find_matches,
    points_from_rays,
    refine_scene,
    scene_from_geometry,
    scene_normals,
)
from src.refinement.roma_matches import MATCHERS, cached_dense_matches
from src.refinement.schur_ba import SchurBAConfig, SchurScene
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.linked import working_associator

# A variant's scores have three tiers: `headline`, the paper's table; `supplementary`,
# every other scene-level score and the refinement's runtime; `debug`, the per-class
# scores and the alignment scale, for the team only.
HEADLINE = (
    "accuracy_cm",
    "completeness_cm",
    "chamfer_cm",
    "fscore_5cm",
    "normal_consistency",
    "pose_auc_3",
    "miou",
    "pq",
    "ap",
)
# every class a dataset labels with geometry, not a scene's
VOCABULARIES = {
    "hypersim": NYU40[1:],
    "kitti360": tuple(c for i, c in KITTI360.items() if i != SKY),
}
WORKERS = 6  # scoring processes; each also uses several threads


def git_hash() -> str:
    """Return HEAD, marked dirty if the tree has uncommitted changes."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head + ("-dirty" if dirty else "")


@dataclasses.dataclass(frozen=True)
class SceneInputs:
    """Everything a variant needs, loaded once per scene."""

    views: Views
    gt: GroundTruth
    geometry: Geometry
    scene: Scene
    normals: torch.Tensor  # (V, H, W, 3) DSINE's, in the frame of the scene's rays
    labels: Segmentation
    truth: LabeledCloud


def input_paths(raw: dict, name: str) -> dict[str, Path]:
    """Return the cached input files of one scene."""
    folder = Path(raw["root"]) / name
    return {
        "views": folder / f"{raw['views']}.npz",
        "gt": folder / f"gt_{raw['views']}.npz",
        "geometry": folder / f"{raw['backbone']}_{raw['views']}.npz",
        "masks": folder / f"{raw['segmentation']}_{raw['views']}.npz",
        "normals": folder / f"{raw.get('normals', 'dsine')}_{raw['views']}.npz",
    }


def split_scenes(raw: dict, splits: list[str]) -> dict[str, list[str]]:
    """Scene folders per split; every input must exist, as a gap would skew an aggregate."""
    scenes = scene_folders(Path(raw["dataset"]), splits)
    missing = [
        str(path)
        for names in scenes.values()
        for name in names
        for path in input_paths(raw, name).values()
        if not path.is_file()
    ]
    if missing:
        msg = f"missing inputs: {missing}"
        raise FileNotFoundError(msg)
    return scenes


def load_inputs(raw: dict, name: str, device: torch.device) -> SceneInputs:
    """Load one scene's cached inputs and link the SAM 3 masks."""
    paths = input_paths(raw, name)
    views, gt = Views.load(paths["views"]), GroundTruth.load(paths["gt"])
    geometry = Geometry.load(paths["geometry"])
    masks = Segmentation.load(paths["masks"])
    linked = raw.get("linked", False)
    labels = masks if linked else working_associator().associate(masks, geometry)
    scene = scene_from_geometry(geometry).to(device)
    normals = scene_normals(np.load(paths["normals"])["normals"], geometry, scene)
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    return SceneInputs(views, gt, geometry, scene, normals, labels, truth)


@dataclasses.dataclass(frozen=True)
class Fusion:
    """The fused-surface score's inputs: GT surface, output pinholes, TSDF settings."""

    truth: np.ndarray  # (M, 3) the ground truth's fused surface
    k: np.ndarray  # (V, 3, 3) the output's pinholes, pixel centers at integers
    cam_to_world: np.ndarray  # (V, 4, 4)
    tsdf: dict[str, float]  # voxel, trunc in metres


@dataclasses.dataclass(frozen=True)
class Scoring:
    """What scoring one scene's outputs needs; sent to the worker processes."""

    truth: LabeledCloud
    labels: Segmentation
    evaluated: list[str]
    fusion: Fusion | None = None  # `surface: tsdf` only
    cam_to_world: np.ndarray | None = None  # (V, 4, 4) GT poses, for the pose AUC


def score(
    scoring: Scoring, points: np.ndarray, cam_to_world: np.ndarray | None = None
) -> dict:
    """Score per-pixel points (V, H, W, 3) with the SAM 3 labels; `align` is s R | t.

    The fused score fuses the same pixels as the per-pixel one, those with GT depth.
    With the output's poses `cam_to_world` (V, 4, 4) and the GT's, the pose AUC too.
    """
    out = score_output(scoring.truth, points, scoring.labels, scoring.evaluated)
    if cam_to_world is not None:
        assert scoring.cam_to_world is not None, "the pose AUC needs the GT poses"
        out |= pose_auc(cam_to_world, scoring.cam_to_world)
    f = scoring.fusion
    if f is not None:
        cameras = (f.k, f.cam_to_world)
        scored = np.where(scoring.truth.pixels[..., None], points, np.nan)
        out |= fused_metrics(
            scored.astype(np.float64), cameras, out["align"], f.truth, f.tsdf
        )
    return out


def fusion(raw: dict, inputs: SceneInputs) -> Fusion | None:
    """Return the scene's Fusion if the config asks for `surface: tsdf`, else None."""
    surface = raw.get("surface", "pixels")
    assert surface in {"pixels", "tsdf"}, surface
    if surface == "pixels":
        return None
    tsdf = {"voxel": float(raw["tsdf"]["voxel"]), "trunc": float(raw["tsdf"]["trunc"])}
    gt_k = inputs.views.intrinsics.astype(np.float64).copy()
    gt_k[:, :2, 2] -= 0.5  # COLMAP's pixel centers at +0.5 to Open3D's at integers
    truth = tsdf_points(
        inputs.gt.depth.astype(np.float64),
        gt_k,
        inputs.views.cam_to_world.astype(np.float64),
        tsdf["voxel"],
        tsdf["trunc"],
    )
    scene = inputs.scene
    return Fusion(truth, scene.k.double().cpu().numpy(), poses_of(scene), tsdf)


def tiers(scores: dict) -> dict[str, dict]:
    """Sort a variant's flat scores into the three tiers (see HEADLINE), NaN if absent."""
    debug = {k: v for k, v in scores.items() if isinstance(v, dict) or k == "scale"}
    return {
        "headline": {k: scores.get(k, float("nan")) for k in HEADLINE},
        "supplementary": {
            k: v for k, v in scores.items() if k not in {*HEADLINE, *debug}
        },
        "debug": debug,
    }


def summary_line(label: str, variant: str, scores: dict) -> str:
    """One variant's headline scores and runtime, for the console."""
    values = " | ".join(f"{k} {scores.get(k, float('nan')):.3f}" for k in HEADLINE)
    return f"{label} | {variant} | {values} | {scores['refinement_s']:.1f} s"


def permute_per_view(ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Relabel each view's instances by its own random permutation of its ids.

    Grouping and boundaries within a view stay; which instance an id names across views
    is scrambled (one permutation for all views would be a no-op). NO_INSTANCE stays.
    """
    assert ids.ndim == 3 and ids.dtype == np.int32, (ids.shape, ids.dtype)  # noqa: PLR2004
    out = ids.copy()
    for view, view_ids in zip(out, ids, strict=True):
        labeled = view_ids != NO_INSTANCE
        own, index = np.unique(view_ids[labeled], return_inverse=True)
        view[labeled] = rng.permutation(own)[index]
    assert ((out == NO_INSTANCE) == (ids == NO_INSTANCE)).all()
    return out


def shift_per_view(
    ids: np.ndarray, pixels: int, rng: np.random.Generator
) -> np.ndarray:
    """Translate each view's id map by `pixels` along a random axis direction.

    The masks keep their ids and shapes but sit off the image's edges by `pixels`; the
    border they uncover gets NO_INSTANCE.
    """
    assert ids.ndim == 3 and ids.dtype == np.int32 and pixels > 0, ids.shape  # noqa: PLR2004
    out = np.full_like(ids, NO_INSTANCE)
    h, w = ids.shape[1:]
    for view in range(len(ids)):
        dy, dx = ((pixels, 0), (-pixels, 0), (0, pixels), (0, -pixels))[rng.integers(4)]
        out[view, max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = ids[
            view, max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
        ]
    return out


def segment_ids(
    kind: str, sam3: np.ndarray, gt: np.ndarray, variant: dict
) -> np.ndarray | None:
    """Return (V, H, W) int32 instance ids of the given kind, NO_INSTANCE for none.

    `kind` is `sam3` (the linked masks), `gt` (Hypersim's instances, the unlabeled and
    no-mesh pixels as none), `none` (None), or the linked masks corrupted: `permuted`
    (`permute_per_view`) or `shifted` by the variant's `shift_px` (`shift_per_view`),
    drawn with the variant's `seed`.
    """
    assert sam3.shape == gt.shape and sam3.dtype == np.int32, (sam3.shape, gt.shape)
    rng = np.random.default_rng(variant.get("seed", 0))
    match kind:
        case "none":
            return None
        case "sam3":
            return sam3
        case "gt":
            return np.where(gt < 0, NO_INSTANCE, gt).astype(np.int32)
        case "permuted":
            return permute_per_view(sam3, rng)
        case "shifted":
            return shift_per_view(sam3, variant["shift_px"], rng)
        case _:
            msg = f"unknown segments: {kind}"
            raise ValueError(msg)


def variant_segments(inputs: SceneInputs, variant: dict) -> torch.Tensor | None:
    """Return the refiner's segments (`segment_ids` of `segments`, default sam3) as int64."""
    ids = segment_ids(
        variant.get("segments", "sam3"),
        inputs.labels.instance_ids,
        inputs.gt.instance_ids,
        variant,
    )
    if ids is None:
        return None
    assert ids.shape == inputs.scene.depth.shape, (ids.shape, inputs.scene.depth.shape)
    return torch.from_numpy(ids.astype(np.int64))


def keep_ids(inputs: SceneInputs, variant: dict) -> np.ndarray:
    """Return the cut's instance ids: `segment_ids` of `keep_segments` (default sam3).

    `none` puts every pixel in one instance, which makes instance voxel density plain
    voxel density (the semantic ablation of the filter, E86a).
    """
    sam3 = inputs.labels.instance_ids
    kind = variant.get("keep_segments", "sam3")
    ids = segment_ids(kind, sam3, inputs.gt.instance_ids, variant)
    return np.full_like(sam3, NO_INSTANCE) if ids is None else ids


def map_scene(raw: dict, name: str, inputs: SceneInputs) -> MapScene | None:
    """Match the scene for MAP BA if the config has `map_ba`, else None."""
    if "map_ba" not in raw:
        return None
    scene = inputs.scene
    cfg = MapBAConfig(**raw["map_ba"])
    stem = "romagrid_s1" if cfg.stride == 1 else "romagrid"
    shared = MapScene(
        cfg,
        scene.depth,
        scene.conf,
        inputs.views.images,
        Cameras.from_centres(scene.k, scene.rotation, scene.center),
        Path(raw["root"]) / name / f"{stem}_{raw['backbone']}_{raw['views']}.npz",
    )
    print(f"{name} | {shared.record}", flush=True)  # noqa: T201
    return shared


def dmap_scene(raw: dict, name: str, inputs: SceneInputs) -> DMapScene | None:
    """Match the scene for DMap's solver if the config has `dmap`, else None."""
    if "dmap" not in raw:
        return None
    scene = inputs.scene
    matcher = raw.get("matcher", "romav2")
    cache = Path(raw["root"]) / name / f"{MATCHERS[matcher]}_{raw['views']}.npz"
    matches, seconds = cached_dense_matches(cache, inputs.views.images, matcher)
    print(f"{name} | {matcher} on all pairs: {seconds:.0f} s", flush=True)  # noqa: T201
    return DMapScene(
        DMapConfig(**raw["dmap"]),
        scene.depth,
        scene.conf,
        Cameras.from_centres(scene.k, scene.rotation, scene.center),
        matches,
    )


def schur_scene(raw: dict, name: str, inputs: SceneInputs) -> SchurScene | None:
    """Match the scene for Schur BA if the config has `schur_ba`, else None."""
    if "schur_ba" not in raw:
        return None
    scene = inputs.scene
    cfg = SchurBAConfig(**raw["schur_ba"])
    stem = "romagrid_s1" if cfg.stride == 1 else "romagrid"
    shared = SchurScene(
        cfg,
        scene.depth,
        inputs.views.images,
        Cameras.from_centres(scene.k, scene.rotation, scene.center),
        Path(raw["root"]) / name / f"{stem}_{raw['backbone']}_{raw['views']}.npz",
    )
    print(f"{name} | {shared.record}", flush=True)  # noqa: T201
    return shared


def calibrated(scene: Scene, rig: Rig) -> tuple[Scene, dict]:
    """Return the scene under DMap's cameras, with its rays, and the cameras."""
    rotation = rig.poses[:, :3, :3].mT
    centre = -(rotation @ rig.poses[:, :3, 3:])[..., 0]
    ray = pinhole_rays(pixel_grid(*scene.depth.shape[1:], scene.depth), rig.intr)
    directions = torch.einsum("vab,hwb->vhwa", rotation, ray)
    k = torch.zeros_like(scene.k)
    k[:, 0, 0] = k[:, 1, 1] = rig.intr[0]
    k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = rig.intr[1], rig.intr[2], 1
    new = dataclasses.replace(
        scene,
        rays=torch.cat([centre[:, None, None].expand_as(directions), directions], -1),
        k=k,
        rotation=rotation,
        center=centre,
    )
    return new, {
        "intr": rig.intr.cpu().tolist(),
        "rotation": rotation.cpu().tolist(),
        "center": centre.cpu().tolist(),
    }


def moved(scene: Scene, cameras: Cameras) -> tuple[Scene, dict]:
    """Return the scene's pinholes at the new poses/intrinsics, and how far they moved."""
    rotation, centre = cameras.rotation_centre()
    turn = rotation @ scene.rotation.mT
    angle = ((turn.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1).acos()
    if torch.allclose(cameras.k, scene.k):
        directions = torch.einsum("vab,vhwb->vhwa", turn, scene.rays[..., 3:])
        k_out, extra = scene.k, {}
    else:
        _, height, width = scene.depth.shape
        v, u = torch.meshgrid(
            torch.arange(height, dtype=scene.rays.dtype, device=scene.rays.device),
            torch.arange(width, dtype=scene.rays.dtype, device=scene.rays.device),
            indexing="ij",
        )
        grid = torch.stack([u, v, torch.ones_like(u)], -1)
        cam_dirs = torch.einsum("vab,hwb->vhwa", torch.linalg.inv(cameras.k), grid)
        directions = torch.einsum("vab,vhwb->vhwa", rotation, cam_dirs)
        k_out, extra = cameras.k, {"k": cameras.k.cpu().tolist()}
    origins = centre[:, None, None].expand_as(directions)
    new = dataclasses.replace(
        scene,
        rays=torch.cat([origins, directions], -1),
        k=k_out,
        rotation=rotation,
        center=centre,
    )
    return new, {
        "pose_translation_mean": float((centre - scene.center).norm(dim=-1).mean()),
        "pose_rotation_mean_deg": float(angle.rad2deg().mean()),
        "rotation": rotation.cpu().tolist(),
        "center": centre.cpu().tolist(),
        **extra,
    }


def filed(
    inputs: SceneInputs, variant: dict
) -> tuple[torch.Tensor, Scene, torch.Tensor, dict, float]:
    """Load a refiner's saved output: depth, moved scene, kept pixels, log, seconds.

    `file` is an npz of E102n; `output` picks its refined cloud (`refined`), the input
    depth under its pose warm-up (`warm`), the input on its working grid (`working`) or
    the input under the density cut without ids keeping as many pixels as the refined
    cloud (`density`, the non-semantic baseline of E86a).
    """
    saved = np.load(variant["file"])
    scene, depth = inputs.scene, inputs.scene.depth
    kept = np.ones(tuple(depth.shape), dtype=bool)
    record, seconds = {}, 0.0
    output = variant["output"]
    if output in {"refined", "warm"}:
        name = "world_to_cam" if output == "refined" else "world_to_cam_warm"
        pose = torch.from_numpy(saved[name]).to(depth)
        scene, record = moved(scene, Cameras(scene.k, pose))
        if output == "refined":
            depth = torch.from_numpy(saved["depth"]).to(depth)
            kept, seconds = saved["keep"], float(saved["seconds"])
    elif output == "working":
        kept = saved["sampled"]
    else:
        assert output == "density", variant
        start = points_from_rays(scene.depth.double(), scene.rays.double())
        density = instance_voxel_density(
            start.cpu().numpy(),
            depth.cpu().numpy(),
            scene.k.cpu().numpy(),
            np.full_like(inputs.labels.instance_ids, NO_INSTANCE),
        )
        kept = keep_top(ranks(density), float(saved["keep"].mean()))
    record["kept_share"] = float(kept.mean())
    return depth, scene, torch.from_numpy(kept), record, seconds


def bundled(
    inputs: SceneInputs, variant: dict, shared: MapScene
) -> tuple[torch.Tensor, Scene, dict, float]:
    """Run the variant's bundle adjustment: depth, moved scene, diagnostics, seconds."""
    cfg = dataclasses.replace(shared.cfg, **variant.get("map_ba", {}))
    depth, cameras, record = shared.run(variant["stage"], cfg)
    scene, poses = moved(inputs.scene, cameras)
    confident = keep_top(ranks(inputs.scene.conf.cpu().numpy()), 0.5)
    change = (depth.log() - inputs.scene.depth.log()).abs().cpu().numpy()
    record |= {
        "abs_log_depth_change_top50": float(change[confident].mean()),
        "abs_log_depth_change_bottom50": float(change[~confident].mean()),
    }
    seconds = record["stage1_s"] + record.get("stage2_s", 0.0)
    return depth, scene, record | poses, seconds


def solved(
    inputs: SceneInputs, variant: dict, shared: MapScene | DMapScene | SchurScene | None
) -> tuple[torch.Tensor, Scene, torch.Tensor | None, dict, float]:
    """Run or load a solver that moves cameras: depth, scene, mask, log, seconds."""
    if variant["refiner"] == "file":
        return filed(inputs, variant)
    if variant["refiner"] == "map_ba":
        assert isinstance(shared, MapScene), "map_ba variants need a map_ba block"
        depth, scene, record, seconds = bundled(inputs, variant, shared)
        return depth, scene, None, record, seconds
    if variant["refiner"] == "schur_ba":
        assert isinstance(shared, SchurScene), "schur_ba variants need a schur_ba block"
        cfg = dataclasses.replace(shared.cfg, **variant.get("schur_ba", {}))
        depth, cameras, record = shared.run(variant.get("stage", 2), cfg)
        scene, poses = moved(inputs.scene, cameras)
        seconds = record["stage1_s"] + record.get("stage2_s", 0.0)
        return depth, scene, None, record | poses, seconds
    assert variant["refiner"] == "dmap", variant
    assert isinstance(shared, DMapScene), "dmap variants need a dmap block"
    depth, rig, certain, record = shared.run(variant["stage"])
    scene, cameras = calibrated(inputs.scene, rig)
    seconds = sum(v for k, v in record.items() if k.endswith("_s"))
    return depth, scene, certain, record | cameras, seconds


def per_scene(variants: list[dict], name: str) -> list[dict]:
    """Return the variants with `{scene}` in a saved output's path filled in."""
    return [
        v | {"file": v["file"].format(scene=name)} if "file" in v else v
        for v in variants
    ]


def refine_variant(
    inputs: SceneInputs,
    variant: dict,
    base: RefineConfig,
    keep_score: np.ndarray | None = None,
    shared: MapScene | DMapScene | SchurScene | None = None,
) -> tuple[float, dict, np.ndarray, np.ndarray, np.ndarray]:
    """Refine (or not) as the variant says: runtime, log, depth, points, poses.

    The points are per pixel; the poses (V, 4, 4) camera-to-world, the backbone's
    unless the variant moves the cameras.

    `keep_score` (V, H, W) replaces instance voxel density as the cut's ranking.
    """
    scene = inputs.scene
    seconds, log_record = 0.0, {}
    depth, certain = scene.depth, None
    if variant["refiner"] == "joint":
        cfg = dataclasses.replace(base, **variant.get("refine", {}))
        segments = variant_segments(inputs, variant)
        t0 = time.perf_counter()
        depth, log, counts = refine_scene(scene, cfg, inputs.normals, segments)
        if depth.is_cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        log_record = {
            "gn_steps": len(log) - 1,
            **counts,
            "energy_initial": log[0],
            "energy_final": log[-1],
        }
    elif variant["refiner"] != "none":
        depth, scene, certain, log_record, seconds = solved(inputs, variant, shared)
    scale = scene.depth.median()
    matches = find_matches(scene, scale / scene.depth, scale, base.neighbors)
    log_record["disagreement_pct"] = disagreement_pct(depth, scene, matches)
    points = points_from_rays(depth.double(), scene.rays.double()).cpu().numpy()
    if variant.get("certain"):
        assert certain is not None, "only fused and saved outputs have a mask"
        points[~certain.cpu().numpy()] = np.nan
    if "keep" in variant:
        ids = keep_ids(inputs, variant)
        if keep_score is None or variant.get("keep_with") == "density":
            ranked = depth if variant.get("keep_on") == "output" else scene.depth
            start = points_from_rays(ranked.double(), scene.rays.double())
            density = instance_voxel_density(
                start.cpu().numpy(),
                ranked.cpu().numpy(),
                scene.k.cpu().numpy(),
                ids,
            )
            keep_score = density if keep_score is None else both(density, keep_score)
        assert keep_score.shape == points.shape[:3], keep_score.shape
        if variant.get("keep_per") == "instance":
            kept = keep_top_within(keep_score, ids, variant["keep"])
        else:
            kept = keep_top(ranks(keep_score), variant["keep"])
        if "fill" in variant:
            filled = fill_variant(inputs, variant["fill"], depth.cpu().numpy(), kept)
            depth = torch.from_numpy(filled).to(scene.rays.device)
            points = points_from_rays(depth.double(), scene.rays.double()).cpu().numpy()
        else:
            points[~kept] = np.nan
    return seconds, log_record, depth.cpu().numpy(), points, poses_of(scene)


def poses_of(scene: Scene) -> np.ndarray:
    """Return the scene's camera-to-world poses (V, 4, 4), float64."""
    cam_to_world = np.tile(np.eye(4), (len(scene.k), 1, 1))
    cam_to_world[:, :3, :3] = scene.rotation.double().cpu().numpy()
    cam_to_world[:, :3, 3] = scene.center.double().cpu().numpy()
    return cam_to_world


def fill_variant(
    inputs: SceneInputs, kind: str, depth: np.ndarray, kept: np.ndarray
) -> np.ndarray:
    """Depth with the flagged pixels filled from the kept ones, as `fill` says."""
    match kind:
        case "plain":
            return fill_harmonic(depth, kept)
        case "rgb":
            return fill_harmonic(depth, kept, images=inputs.views.images)
        case "sam3":
            return fill_harmonic(depth, kept, ids=inputs.labels.instance_ids)
        case "gt":
            return fill_harmonic(depth, kept, ids=inputs.gt.instance_ids)
        case _:
            msg = f"unknown fill: {kind}"
            raise ValueError(msg)


def report_bundle(name: str, variant: str, log: dict, seconds: float) -> None:
    """Print a bundle adjustment's diagnostics and runtime split; others: nothing."""
    if "before" not in log:
        return
    long = ("solves", "rotation", "center", "before", "after")
    rest = {k: v for k, v in log.items() if k not in long and not k.endswith("_s")}
    for when in ("before", "after"):
        shown = {k: round(v, 3) for k, v in log[when].items()}
        print(f"{name} | {variant} | {when}: {shown}", flush=True)  # noqa: T201
    print(f"{name} | {variant} | {rest}", flush=True)  # noqa: T201
    for block in log["solves"]:
        values = block["values"]
        done = {k: block[k] for k in ("block", "iterations", "evaluations", "rejected")}
        span = f"E {values[0]:.5f} -> {min(values):.5f}"
        print(f"{name} | {variant} | {done} {span}", flush=True)  # noqa: T201
    times = {k: round(v, 1) for k, v in log.items() if k.endswith("_s")}
    print(f"{name} | {variant} | {times}, total {seconds:.1f} s", flush=True)  # noqa: T201


def evaluate_scenes(
    raw: dict,
    splits: dict[str, list[str]],
    base: RefineConfig,
    evaluated: list[str],
) -> tuple[dict, dict, dict]:
    """Refine and score every scene: flat scores and logs per (scene, variant), arrays.

    Refinement runs here, on the GPU, one variant after another; the outputs are
    scored meanwhile by `WORKERS` processes on the CPU. Only `per_scene` splits keep
    arrays, for the figures.
    """
    device = torch.device(base.device)
    variants = [v["name"] for v in raw["variants"]]
    scores, logs, arrays, jobs = {}, {}, {}, {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(WORKERS, mp_context=context) as pool:
        for split, names in splits.items():
            for name in names:
                inputs = load_inputs(raw, name, device)
                if not jobs:  # so the first variant's time is not the CUDA start
                    refine_scene(
                        inputs.scene,
                        dataclasses.replace(base, gn_iters=1, cg_iters=1),
                        inputs.normals,
                    )
                scoring = Scoring(
                    inputs.truth,
                    inputs.labels,
                    evaluated,
                    fusion(raw, inputs),
                    inputs.views.cam_to_world.astype(np.float64),
                )
                shared = (
                    map_scene(raw, name, inputs)
                    or dmap_scene(raw, name, inputs)
                    or schur_scene(raw, name, inputs)
                )
                keep = split in raw["per_scene"]
                if keep:
                    arrays[f"{name}/labels"] = inputs.labels.instance_ids
                for i, variant in enumerate(per_scene(raw["variants"], name)):
                    score_file = (
                        Path(raw["root"])
                        / name
                        / (f"{variant.get('keep_by')}_{raw['views']}.npz")
                    )
                    keep_score = (
                        np.load(score_file)["keep"] if "keep_by" in variant else None
                    )
                    seconds, log, depth, points, poses = refine_variant(
                        inputs, variant, base, keep_score, shared
                    )
                    if keep:
                        arrays[f"{name}/{i}"] = depth.astype(np.float32)
                        arrays[f"{name}/{i}/kept"] = np.isfinite(points).all(-1)
                    scores[name, variants[i]] = {"refinement_s": seconds}
                    logs[name, variants[i]] = log
                    report_bundle(name, variants[i], log, seconds)
                    if variant["refiner"] in {"dmap", "schur_ba"}:
                        skip = ("rotation", "center")
                        shown = {k: v for k, v in log.items() if k not in skip}
                        print(f"{name} | {variants[i]} | {shown}", flush=True)  # noqa: T201
                    jobs[name, i] = pool.submit(score, scoring, points, poses)
        for (name, i), job in jobs.items():
            result = job.result()
            align = result.pop("align")
            if f"{name}/{i}" in arrays:
                arrays[f"{name}/{i}/align"] = align
            flat = scores[name, variants[i]] | result
            scores[name, variants[i]] = flat
            print(summary_line(name, variants[i], flat), flush=True)  # noqa: T201
    return scores, logs, arrays


def split_report(
    raw: dict, splits: dict[str, list[str]], scores: dict, logs: dict
) -> dict:
    """Return the tiers per split: its aggregate and scene records, as configured."""
    variants = [v["name"] for v in raw["variants"]]
    report = {}
    for split, names in splits.items():
        report[split] = {}
        if split in raw["aggregated"]:
            aggregate = {
                v: split_scores([scores[n, v] for n in names]) for v in variants
            }
            report[split]["aggregate"] = {v: tiers(a) for v, a in aggregate.items()}
            for v, a in aggregate.items():
                print(summary_line(split, v, a), flush=True)  # noqa: T201
        if split in raw["per_scene"]:
            report[split]["scenes"] = {
                n: {
                    "variants": {
                        v: tiers(scores[n, v]) | {"log": logs[n, v]} for v in variants
                    }
                }
                for n in names
            }
    return report


def main() -> None:
    """Score every variant on the scenes of the chosen splits; see the module docstring."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument(
        "--splits", nargs="+", default=["dev"], help="dev val test stress"
    )
    parser.add_argument(
        "--dense-ba", type=Path, help="score this file's bundle adjustment variants"
    )
    args = parser.parse_args()
    cfg_path: Path = args.cfg
    raw = yaml.safe_load(cfg_path.read_text())
    if args.dense_ba:
        raw |= yaml.safe_load(args.dense_ba.read_text())
    refine_raw = yaml.safe_load(Path(raw["refine"]).read_text())
    base = RefineConfig(**refine_raw["refine"])
    cuda = base.device == "cuda" and torch.cuda.is_available()
    base = dataclasses.replace(base, device="cuda" if cuda else "cpu")
    evaluated = list(VOCABULARIES[raw["vocabulary"]])
    splits = split_scenes(raw, args.splits)

    stem = args.dense_ba.stem if args.dense_ba else cfg_path.stem
    out = Path(raw["output_dir"]) / f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    scores, logs, arrays = evaluate_scenes(raw, splits, base, evaluated)
    summary = {
        "config": raw,
        "refine": refine_raw,
        "evaluated_classes": evaluated,
        "git": git_hash(),
        "splits": split_report(raw, splits, scores, logs),
    }
    (out / "run.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True)
    )
    np.savez_compressed(out / "results.npz", **arrays)
    print(f"wrote {out}")  # noqa: T201


if __name__ == "__main__":
    main()
