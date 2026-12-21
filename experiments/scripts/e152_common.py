"""E152: scenes, optical labels and the protocol's alignment shared by the E152 scripts.

Every prediction is scored as the protocol does: pinhole rays fitted to the backbone's
ray map, one Umeyama Sim(3) of all its GT pixels onto the GT cloud (`align_output`), and
the aligned point's z in the GT camera. Optical classes are read from GT names: NYU40
`mirror` and `window` on Hypersim, the glass-like names of ScanNet++ (frames, sills and
handles are opaque and left out).
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.evaluation.labeled import align_output, ground_truth_cloud
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.multiview import points_from_rays, scene_from_geometry

STEM = "views_n20_uniform_504"
DEV = ("ai_006_007", "ai_010_007", "ai_044_001")
CALIBRATION = (
    "ai_001_005", "ai_004_002", "ai_006_006", "ai_008_002", "ai_010_006", "ai_013_007",
    "ai_017_003", "ai_023_007", "ai_027_008", "ai_032_005", "ai_037_008", "ai_047_008",
)  # fmt: skip
SCANNETPP_DEV = ("7b6477cb95", "5ee7c22ba0", "5942004064", "825d228aec", "a24f64f7fb")
BLACK = "ai_003_001"  # all its images are black (E102ag)
BACKBONES = {"Déjà View": "dejaview_k16", "LoopMap": "loopmap768"}
MIRROR, GLASS = "mirror", "glass"
GLASS_NAMES = re.compile(
    r"^(window|glass|glass wall|glass pane|sliding window|french window|door window)$"
)


def folder(scene: str) -> Path:
    """The processed folder of a Hypersim scene of dev or train, or a ScanNet++ scene."""
    if not scene.startswith("ai_"):
        return Path("data/processed/scannetpp") / scene
    root = "hypersim" if scene in DEV else "hypersim_train"
    return next(Path("data/processed", root).glob(f"{scene}_cam_*"))


def tuning() -> list[str]:
    """The 15 scenes that decide: dev and the calibration train scenes."""
    return [*DEV, *CALIBRATION]


def fresh() -> list[str]:
    """The other 27 train scenes, read once at the end."""
    names = sorted(p.name[:10] for p in Path("data/processed/hypersim_train").iterdir())
    return [s for s in names if s not in CALIBRATION and s != BLACK]


def optical_kind(name: str) -> str | None:
    """MIRROR, GLASS or None for a GT class name."""
    if name == MIRROR:
        return MIRROR
    return GLASS if GLASS_NAMES.match(name) else None


def optical_masks(gt: GroundTruth) -> dict[str, np.ndarray]:
    """Per optical kind, the (V, H, W) bool mask of its GT instances."""
    out = {}
    for kind in (MIRROR, GLASS):
        ids = [i for i, n in gt.classes.items() if optical_kind(n) == kind]
        out[kind] = np.isin(gt.instance_ids, ids)
    return out


@dataclass(frozen=True)
class Aligned:
    """A backbone's prediction in the GT frame, by the protocol's one Sim(3)."""

    points: np.ndarray  # (V, H, W, 3) every pixel, GT frame, m
    depth: np.ndarray  # (V, H, W) z in the GT camera, m
    confidence: np.ndarray  # (V, H, W)
    scale: float


def aligned(geometry: Geometry, gt: GroundTruth, views: Views) -> Aligned:
    """Align all pixels of a prediction by the Sim(3) fitted on its GT pixels."""
    scene = scene_from_geometry(geometry)
    points = points_from_rays(scene.depth, scene.rays).double().numpy()
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    _, scale, align = align_output(truth, points)
    world = points @ align[:3, :3].T + align[:3, 3]
    c2w = views.cam_to_world.astype(np.float64)
    cam = np.einsum("vij,vhwj->vhwi", np.linalg.inv(c2w)[:, :3, :3], world)
    depth = cam[..., 2] + np.linalg.inv(c2w)[:, None, None, 2, 3]
    assert np.isfinite(world).all() and np.isfinite(depth).all()
    return Aligned(world, depth, geometry.confidence, scale)


def load(scene: str, backbones: tuple[str, ...] = tuple(BACKBONES)) -> tuple:
    """Views, GT and each available backbone's aligned prediction of a scene."""
    root = folder(scene)
    views = Views.load(root / f"{STEM}.npz")
    gt = GroundTruth.load(root / f"gt_{STEM}.npz")
    preds = {}
    for name in backbones:
        path = root / f"{BACKBONES[name]}_{STEM}.npz"
        if path.is_file():
            preds[name] = aligned(Geometry.load(path), gt, views)
    return views, gt, preds


def lift_gt(gt: GroundTruth, views: Views) -> np.ndarray:
    """GT points (V, H, W, 3) in the world, NaN where there is no GT."""
    k = torch.from_numpy(views.intrinsics).double()
    h, w = gt.depth.shape[1:]
    v, u = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], -1).double()
    rays = torch.einsum("vij,hwj->vhwi", torch.linalg.inv(k), pix).numpy()
    cam = rays * gt.depth[..., None]
    c2w = views.cam_to_world.astype(np.float64)
    world = np.einsum("vij,vhwj->vhwi", c2w[:, :3, :3], cam) + c2w[:, None, None, :3, 3]
    world[gt.depth <= 0] = np.nan
    return world
