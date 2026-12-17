"""E128's parts that need no matcher and no GPU: settings, camera fit, edge prior, report."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.evaluation.labeled import (
    align_output,
    ground_truth_cloud,
    nearest_distances,
    surface_scores,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras, lift


@dataclass(frozen=True)
class Arm:
    """One setting of the method; the defaults are the 60 s baseline of E102af."""

    matcher: str = (
        "pairwise"  # pairwise: upstream per pair; scene: encode once, batched
    )
    size: int = 800
    last: int = 2  # stride of the last warp refiner
    k: int = 0  # geometric neighbors per view, 0 for every covisible pair
    k_visual: int = 0
    baseline_min: float = 0.0  # least camera distance, in median depths, of a neighbor
    batch: int = 8
    coarse: int = 0  # input side of the attention, 0 for `size`
    solver: str = "joint"  # joint: per-pixel residual with CG; grid: coarse, Cholesky
    iters: int = 10
    stride: int = 2
    grid: int = 16
    match_weight: float = 1.0
    snap: str = "depthpro"
    snap_first: bool = False  # snap the input too
    snap_last: bool = True
    edge_matches: bool = True  # keep matches that start on a depth ramp
    camera: str = "focal"  # shared by all views: the focal length, or center as well
    oracle: str = "none"  # or clean, exact: matches corrected with the truth
    cfg: tuple = ()  # further (name, value) pairs of the solver's settings

    @classmethod
    def read(cls, values: dict) -> "Arm":
        """Build an arm from its YAML mapping."""
        extra = tuple(sorted(values.get("cfg", {}).items()))
        return cls(**{**values, "cfg": extra})


def one_camera(k: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Median focal lengths of `(V, 3, 3)` and the image center, for every view."""
    out = k.clone()
    out[:, 0, 0], out[:, 1, 1] = k[:, 0, 0].median(), k[:, 1, 1].median()
    out[:, 0, 2], out[:, 1, 2] = (width - 1) / 2, (height - 1) / 2
    return out


def arms(path: Path, names: list[str]) -> dict[str, Arm]:
    """Read arms from the config; each may start from another one."""
    table = yaml.safe_load(path.read_text())

    def values(name: str) -> dict:
        own = dict(table[name])
        parent = own.pop("from", None)
        base = values(parent) if parent else {}
        merged = {**base, **own}
        merged["cfg"] = {**base.get("cfg", {}), **own.get("cfg", {})}
        return merged

    return {name: Arm.read(values(name)) for name in names}


def paired(rows: list[dict], label: str, base: str) -> str:
    """Mean, median and the paired change against `base` with its standard error."""
    x = np.array([r[label] for r in rows])
    gap = x - np.array([r[base] for r in rows])
    error = gap.std(ddof=1) / len(gap) ** 0.5 if len(gap) > 1 else float("nan")
    return (
        f"mean {x.mean():.3f} median {np.median(x):.3f} | change {gap.mean():+.3f} "
        f"± {error:.3f}, better on {(gap < 0).sum()} of {len(x)}"
    )


def fast_rig(
    geometry: Geometry, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Depth, K and world-to-camera poses of `rig_of`, fitted for all views at once."""
    depth = torch.from_numpy(geometry.depth).to(device).float()
    pose = torch.from_numpy(geometry.cam_to_world).to(device).double()
    rays = torch.from_numpy(geometry.ray_directions).to(device).double().flatten(1, 2)
    centre = (
        torch.from_numpy(geometry.ray_origins).to(device).double().flatten(1, 2).mean(1)
    )
    local = rays @ pose[:, :3, :3]
    x = local[..., :2] / local[..., 2:]
    views, height, width = depth.shape
    v, u = torch.meshgrid(
        torch.arange(height, device=x.device),
        torch.arange(width, device=x.device),
        indexing="ij",
    )
    pixel = torch.stack((u, v), -1).double().flatten(0, 1)
    mean, middle = x.mean(1, keepdim=True), pixel.mean(0)
    focal = ((x - mean) * (pixel - middle)).sum(1) / (x - mean).square().sum(1)
    k = torch.eye(3, dtype=torch.double, device=x.device).repeat(views, 1, 1)
    k[:, 0, 0], k[:, 1, 1] = focal.unbind(1)
    k[:, :2, 2] = middle - focal * mean[:, 0]
    to_cam = torch.eye(4, dtype=torch.double, device=x.device).repeat(views, 1, 1)
    to_cam[:, :3, :3] = pose[:, :3, :3].mT
    to_cam[:, :3, 3] = -(pose[:, :3, :3].mT @ centre[..., None])[..., 0]
    return depth, k.float(), to_cam.float()


def sharp_prior(inverse: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Depth (V, H, W) of an affine-invariant inverse depth, fitted to `depth` per view.

    Two rounds of least squares in inverse depth, the second without the pixels that the
    first leaves more than three median errors off (they lie beside the edges).
    """
    x, y = inverse.flatten(1).double(), 1 / depth.flatten(1).double()
    weight = torch.ones_like(x)
    for _ in range(2):
        total = weight.sum(1, keepdim=True)
        mx, my = ((weight * t).sum(1, keepdim=True) / total for t in (x, y))
        slope = (weight * (x - mx) * (y - my)).sum(1, keepdim=True)
        slope = slope / (weight * (x - mx) ** 2).sum(1, keepdim=True)
        fit = my + slope * (x - mx)
        error = (fit - y).abs()
        weight = (error <= 3 * error.median(1, keepdim=True).values).double()
    least = 0.5 * y.amin(1, keepdim=True)
    return (1 / fit.clamp_min(least)).view_as(depth).float()


def scorer(views: Views, truth: GroundTruth) -> Callable[[Any, torch.Tensor], float]:
    """The scene's Chamfer distance in cm as a function of cameras and depth.

    The protocol of `src/evaluation/labeled.py` on every ground-truth pixel. E102af's
    sweeps score 200 000 sampled points, whose spacing alone adds about 0.7 cm.
    """
    target = ground_truth_cloud(
        truth.depth,
        truth.instance_ids,
        truth.classes,
        views.intrinsics,
        views.cam_to_world,
    )

    def score(cameras: Any, depth: torch.Tensor) -> float:  # noqa: ANN401 - resdba's
        rig = Cameras(cameras.k.float(), cameras.world_to_cam.float())
        points = lift(depth.float(), rig).double().cpu().numpy()
        points = align_output(target, points)[0]
        there = nearest_distances(target.points, points)
        back = nearest_distances(points, target.points)
        return surface_scores(there, back)["chamfer_cm"]

    return score
