"""E128: scenes, matching and refinement shared by the accuracy and latency scripts.

The method under test lives in the development tree of github.com/peter-hofinger/resdba,
`data/third_party/resdba_linear`, which still holds the former solver as the baseline.
Only this module puts it on the path, so the other scripts take resdba's names from here.
"""

import sys
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path("data/third_party/resdba_linear").resolve()))

import resdba  # noqa: F401 - binds the development tree before the older scripts load
from resdba.cameras import Cameras, covisibility
from resdba.edge_snap import snap_edges
from resdba.graph import covisible_fractions, sparse_pairs
from resdba.grid_ba import GridProblem, grid_bundle_adjust  # noqa: F401 - for e128_convergence
from resdba.matches import Matches
from resdba.priors import DepthProPredictor  # noqa: F401 - for the latency script
from resdba.roma import (
    SceneMatcher,
    consistent_matches,
    fuse_norms,
    lattice_correlation,
)

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102af_resolution import match as match_all
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_train import SCENES as CALIBRATION
from experiments.scripts.e102af_train import STEM, rig_of
from experiments.scripts.e128_helpers import Arm, one_camera, scorer
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.loaders.hypersim.prepare import build
from src.loaders.hypersim.scene import HypersimScene
from src.refinement.roma_matches import load_roma

RAW = Path("data/hypersim/raw")
BACKBONES = ("dejaview_k16", "loopmap768")
ROOTS = {
    "dev": "hypersim",
    "val": "hypersim_val",
    "train": "hypersim_train",
    "fresh": "hypersim_train",
}
BLACK = "ai_003_001"  # all its images are black (E102ag)


def settings(arm: Arm) -> JointConfig:
    """Return the solver's settings of an arm."""
    return JointConfig(
        **{
            "sigma_pose": 0.003,
            "stride": arm.stride,
            "grid": arm.grid,
            "match_weight": arm.match_weight,
            "gn_iters": arm.iters,
            **dict(arm.cfg),
        }
    )


def start_cameras(arm: Arm, cameras: Cameras, size: tuple[int, int]) -> Cameras:
    """Share the focal lengths, and with `center` the whole camera, between the views."""
    if arm.camera == "center":
        return replace(cameras, k=one_camera(cameras.k, *size))
    return shared(cameras)


@dataclass(frozen=True)
class Case:
    """One scene: images in [0, 1] and each backbone's depth and shared-focal cameras."""

    name: str
    images: torch.Tensor
    geometry: dict[str, tuple[torch.Tensor, Cameras]]
    raw: dict[str, Cameras]  # the backbone's own focal lengths
    folder: Path
    score: Any


def frames(views: Views, scene: str) -> np.ndarray:
    """The views' 1024 x 768 originals (V, H, W, 3), uint8."""
    out = []
    for name in views.names:
        camera, frame = name.split("/")
        folder = RAW / scene / "images" / f"scene_{camera}_final_preview"
        with Image.open(folder / f"{frame}.tonemap.jpg") as image:
            out.append(np.asarray(image.convert("RGB")))
    return np.stack(out)


def trajectory(count: int, scene: str = "ai_010_007") -> tuple[Views, GroundTruth]:
    """`count` views spread evenly over a scene's camera path, by default all 100."""
    path = Path(f"runs/e128/views/{scene}_{count}.npz")
    truth_path = path.with_name(f"gt_{path.name}")
    if not path.is_file():
        cfg = load_config(Path("configs/hypersim.yaml"))
        raw = HypersimScene(cfg.data_root, cfg.metadata_root, scene, "cam_00")
        views, truth = build(raw, replace(cfg.prepare, num_frames=count))
        path.parent.mkdir(parents=True, exist_ok=True)
        views.save(path)
        truth.save(truth_path)
    return Views.load(path), GroundTruth.load(truth_path)


def folders(split: str) -> list[Path]:
    """Scene folders of a split; `train` is the calibration set, `fresh` the rest."""
    names = load_config(Path("configs/hypersim.yaml")).scenes(
        ["train" if split == "fresh" else split]
    )
    root = Path("data/processed") / ROOTS[split]
    if split in {"train", "fresh"}:
        names = {
            s: c
            for s, c in names.items()
            if (s in CALIBRATION) == (split == "train") and s != BLACK
        }
    return [root / f"{s}_{c}" for s, c in names.items()]


def load_case(folder: Path) -> Case:
    """Read a scene's cached backbone predictions (accuracy runs only)."""
    views = Views.load(folder / f"{STEM}.npz")
    raw, geometry = {}, {}
    for name in BACKBONES:
        depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
        raw[name] = rig
        geometry[name] = (depth.float(), shared(rig))
    score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
    images = torch.from_numpy(views.images).cuda().float() / 255
    return Case(folder.name, images, geometry, raw, folder, score)


@cache
def roma() -> torch.nn.Module:
    """RoMa v2 with every refiner."""
    return load_roma()


def lattice(*, on: bool) -> None:
    """Switch RoMa's local correlation between E102's strips and the lattice.

    The lattice also fuses the refiners' batch norms, which stays for the process.
    """
    from romav2 import local_correlation  # noqa: PLC0415 - on the path after load_roma

    if not hasattr(local_correlation, "strips"):
        local_correlation.strips = local_correlation.native_torch_local_corr
    local_correlation.native_torch_local_corr = (
        lattice_correlation if on else local_correlation.strips
    )
    if on:
        for refiner in roma().refiners.values():
            fuse_norms(refiner)


def similarity(descriptors: torch.Tensor) -> torch.Tensor:
    """Cosine similarity of every two views."""
    return descriptors @ descriptors.mT


def chosen_pairs(
    arm: Arm, depth: torch.Tensor, cameras: Cameras, similar: torch.Tensor | None
) -> list[tuple[int, int]]:
    """Return the pairs an arm matches."""
    cfg = settings(arm)
    if arm.k == 0 and arm.k_visual == 0:
        every = covisibility(depth, cameras, cfg.covis_depth).cpu()
        return ranked_pairs(every, len(depth) - 1)
    assert similar is not None
    centre = torch.linalg.inv(cameras.world_to_cam.float())[:, :3, 3]
    apart = torch.cdist(centre, centre) > arm.baseline_min * depth.median()
    return sparse_pairs(
        covisible_fractions(depth, cameras, cfg.covis_depth),
        similar,
        k=arm.k,
        k_visual=arm.k_visual,
        covis_min=cfg.covis_min,
        distinct=apart,
    )


def matched(
    arm: Arm, images: torch.Tensor, pairs: list, scene: SceneMatcher | None
) -> Matches:
    """Match the pairs, upstream's way or scene-wise; the result stays on the GPU."""
    size, cfg = tuple(images.shape[1:3]), settings(arm)
    if scene is not None:
        return consistent_matches(scene.decode(pairs), size, cfg)
    model = roma()
    lattice(on=False)
    every = model.refiners
    model.refiners = torch.nn.ModuleDict(
        {k: m for k, m in every.items() if int(k) >= arm.last}
    )
    found = match_all(model, images, pairs, (arm.size, 0), size, cfg)
    model.refiners = every
    return found


def ramps(depth: torch.Tensor, tau: float) -> torch.Tensor:
    """Pixels whose 3 x 3 log-depth range exceeds `tau`, as the edge snap sees them."""
    from resdba.edge_snap import log_range  # noqa: PLC0415 - next to its only use

    return log_range(depth.log()) > tau


def refined(
    arm: Arm,
    images: torch.Tensor,
    depth: torch.Tensor,
    cameras: Cameras,
    matches: Matches,
    prior: torch.Tensor | None,
) -> tuple[Cameras, torch.Tensor, list[float]]:
    """Solve and snap; return cameras, depth and the energies."""
    cfg = settings(arm)

    def snap(d: torch.Tensor) -> torch.Tensor:
        if prior is None:
            return d
        return snap_edges(
            d.float(), prior.float(), radius=cfg.snap_radius, tau=cfg.snap_tau
        )

    if arm.snap_first:
        depth = snap(depth)
    matches = matches.to(depth.device)
    if not arm.edge_matches:
        steep = ramps(depth, cfg.snap_tau)
        keep = ~steep[matches.view_i, matches.uv_i[:, 1], matches.uv_i[:, 0]]
        matches = Matches(
            *(getattr(matches, f)[keep] for f in Matches.__dataclass_fields__)
        )
    if arm.solver == "joint":
        out = solve(
            images, cameras, depth, matches, cfg, iters=arm.iters, cg=30, tol=0.0
        )
        cams, d, energy = out[0], out[1], out[2]
    else:
        result = grid_bundle_adjust(images, cameras, depth, matches, cfg)
        cams, d, energy = result.cameras, result.depth, list(result.energy)
    return cams, snap(d) if arm.snap_last else d, energy


class DepthAnything:
    """Depth Anything V2 (Yang et al., NeurIPS 2024) on a batch of images, in bfloat16.

    It predicts inverse depth up to a scale and a shift per image. `sharp_prior` fits both
    to the depth being refined, so only the position of the edges is taken from it.
    """

    def __init__(self, variant: str = "Large", side: int = 518) -> None:
        """Load the weights on the GPU."""
        from transformers import AutoModelForDepthEstimation  # noqa: PLC0415 - heavy

        name = f"depth-anything/Depth-Anything-V2-{variant}-hf"
        model = AutoModelForDepthEstimation.from_pretrained(name, dtype=torch.bfloat16)
        self.model, self.side = model.cuda().eval(), side

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor, batch: int = 4) -> torch.Tensor:
        """Inverse depth (V, H, W) of (V, H, W, 3) images in [0, 1]."""
        height, width = images.shape[1:3]
        low = self.side // 14 * 14
        size = (low, round(low * width / height / 14) * 14)
        mean = images.new_tensor([0.485, 0.456, 0.406])
        spread = images.new_tensor([0.229, 0.224, 0.225])
        out = []
        for part in ((images - mean) / spread).permute(0, 3, 1, 2).split(batch):
            x = torch.nn.functional.interpolate(
                part, size, mode="bicubic", antialias=True
            )
            found = self.model(pixel_values=x.bfloat16()).predicted_depth.float()
            out.append(
                torch.nn.functional.interpolate(
                    found[:, None], (height, width), mode="bilinear"
                )[:, 0]
            )
        return torch.cat(out)
