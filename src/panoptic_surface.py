"""Label the surface of any posed reconstruction, one 3D point per pixel.

    posed depth maps -> (EB-ResDBA) -> SAM 3 masks, linked -> label energy -> (filter)

The input is depth, intrinsics and poses of V views, whoever predicted them. Every pixel
becomes a point, and every point gets the label of least energy given what all views
say about it (`segmentation/surface_labels.py`). Two steps are optional: refining
geometry that has cross-view drift first (`refinement/calibrated_ba.py`), and dropping
points that hang in the air last (`reconstruction/visible_points.py`). The filter never
changes a label, so the filtered cloud is a subset of the full one. Nothing is trained,
unless `--names` gives a probe that renames the finished objects the way a dataset names
them (`segmentation/naming.py`).

`uv run python -m src.panoptic_surface views.npz geometry.npz [--masks masks.npz]
[--prompts names.txt] [--names probe.npz] [--keyframes K | --coverage S] [--refine]
[--filter-visible] [--out cloud.ply]`
"""

import argparse
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.output import PointCloud
from src.reconstruction.visible_points import PointConfig, footprint, visible_points
from src.refinement.cameras import Cameras, lift
from src.refinement.normals import closer_neighbor_normals
from src.segmentation.base import Segmentation
from src.segmentation.linked import sam3_segmenter, working_associator
from src.segmentation.surface_labels import (
    LabelConfig,
    best_views,
    knots_of,
    label_points,
    observe,
)

CONFIG = Path("configs/panoptic_surface.yaml")
LIFTED = 10  # views whose points are in memory in several copies at once
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """The two parts of the config file."""

    labels: LabelConfig
    points: PointConfig

    @classmethod
    def load(cls, path: Path = CONFIG) -> "Settings":
        """Read a config; every value must be given."""
        read = yaml.safe_load(path.read_text())
        return cls(LabelConfig(**read["labels"]), PointConfig(**read["points"]))


@dataclass(frozen=True)
class PanopticSurface:
    """One labelled point per pixel, all arrays (V, H, W, ...)."""

    points: np.ndarray  # (V, H, W, 3), in the geometry's world frame
    normals: np.ndarray  # (V, H, W, 3), unit, towards the pixel's camera
    segmentation: Segmentation  # of all pixels, filtered or not
    keep: np.ndarray  # (V, H, W) bool, False where the filter dropped the point
    seconds: dict[str, float]  # of the stages

    def cloud(self, images: np.ndarray) -> PointCloud:
        """Return the kept points with the colours of images (V, H, W, 3) uint8."""
        return PointCloud(
            self.points[self.keep].astype(np.float32),
            images[self.keep],
            self.segmentation.instance_ids[self.keep],
            dict(self.segmentation.classes),
        )


def timed(work: Callable[..., Any], *args: object) -> tuple[Any, float]:
    """Return what `work` returns and its seconds, the GPU's queue included."""
    start = time.perf_counter()
    out = work(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def pinholes(geometry: Geometry) -> tuple[Tensor, Cameras]:
    """Depth and cameras of a geometry in double, pixel centres at integers.

    Where a backbone predicts rays, the focal lengths and the principal point are their
    least-squares fit and the centre is the mean origin: a ray map deviates from a
    pinhole in patch-sized steps, which would show in the normals.
    """
    depth = torch.from_numpy(geometry.depth).double()
    pose = torch.from_numpy(geometry.cam_to_world).double()
    k = torch.from_numpy(geometry.intrinsics).double().clone()
    k[:, :2, 2] -= 0.5
    rotation, centre = pose[:, :3, :3], pose[:, :3, 3]
    if geometry.ray_directions is not None and geometry.ray_origins is not None:
        rays = torch.from_numpy(geometry.ray_directions).double().flatten(1, 2)
        centre = torch.from_numpy(geometry.ray_origins).double().flatten(1, 2).mean(1)
        local = rays @ rotation
        x = local[..., :2] / local[..., 2:]
        height, width = depth.shape[1:]
        v, u = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        pixel = torch.stack((u, v), -1).double().flatten(0, 1)
        mean, middle = x.mean(1, keepdim=True), pixel.mean(0)
        focal = ((x - mean) * (pixel - middle)).sum(1) / (x - mean).square().sum(1)
        k[:, 0, 0], k[:, 1, 1] = focal.unbind(1)
        k[:, :2, 2] = middle - focal * mean[:, 0]
    return depth, Cameras.from_centres(k, rotation, centre)


def camera_normals(points: Tensor, cameras: Cameras) -> Tensor:
    """Return normals (V, H, W, 3) of the closer pixel neighbours, facing the camera."""
    normal = closer_neighbor_normals(points)
    ray = points - cameras.rotation_centre()[1][:, None, None]
    away = (normal * ray).sum(-1, keepdim=True) > 0
    return torch.where(away, -normal, normal)


def surface(depth: Tensor, cameras: Cameras) -> tuple[Tensor, Tensor]:
    """Points and normals (V, H, W, 3) of all pixels, a few views at once for memory."""
    parts = []
    for some in torch.arange(len(depth), device=depth.device).split(LIFTED):
        rig = Cameras(*(x[some] for x in cameras))
        points = lift(depth[some], rig)
        parts.append((points, camera_normals(points, rig)))
    points, normals = (torch.cat(x) for x in zip(*parts, strict=True))
    return points, normals


@torch.no_grad()
def keyframes(
    geometry: Geometry, cfg: LabelConfig, most: int, share: float
) -> list[int]:
    """Choose the views to show the segmenter (`best_views`), from geometry alone."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, rig = pinholes(geometry)
    depth, rig = depth.to(device), Cameras(*(x.to(device) for x in rig))
    points, normals = (x.reshape(-1, 3) for x in surface(depth, rig))
    spacing = footprint(depth, rig)
    knots = knots_of(points, normals, spacing, cfg)
    seen = observe(knots.point, knots.normal, spacing, depth, rig, cfg)
    return best_views(knots, seen, most, share)


@torch.no_grad()
def panoptic_surface(  # noqa: PLR0913 - the room, its masks, the settings, two options
    images: np.ndarray,
    geometry: Geometry,
    linked: Segmentation,
    cfg: Settings,
    *,
    filter_visible: bool = False,
    asked: list[int] | None = None,
) -> PanopticSurface:
    """Label every pixel's point; images (V, H, W, 3) uint8 serve only the filter.

    linked: masks whose ids name the same object in every view.
    asked: the views the segmenter was shown, None for all.
    """
    assert images.dtype == np.uint8, images.dtype
    assert images.shape == (*geometry.depth.shape, 3), images.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, rig = pinholes(geometry)
    where = depth.to(device), Cameras(*(x.to(device) for x in rig))
    (points, normals), lifted = timed(surface, *where)
    keep = torch.ones(depth.shape, dtype=bool)
    segmentation, spent = timed(
        label_points, points, normals, *where, linked, cfg.labels, asked
    )
    seconds = {"labels": lifted + spent}
    if filter_visible:
        shown = torch.from_numpy(images).to(device).double() / 255
        (keep, normals), spent = timed(visible_points, shown, *where, cfg.points)
        seconds["filter"] = spent
    out = PanopticSurface(
        points.cpu().numpy(),
        normals.cpu().numpy(),
        segmentation,
        keep.cpu().numpy(),
        seconds,
    )
    assert np.isfinite(out.points).all() and np.isfinite(out.normals).all()
    return out


def main() -> None:
    """Label one scene and write its cloud."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path, help="prepared views (.npz)")
    parser.add_argument("geometry", type=Path, help="a backbone's Geometry (.npz)")
    parser.add_argument(
        "--masks", type=Path, help="SAM 3's per-view masks (.npz); default: run SAM 3"
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        help="SAM 3's class names; default: ScanNet++'s top 100, from its metadata",
    )
    parser.add_argument(
        "--names",
        type=Path,
        help="rename the objects by a probe (.npz) fit on a dataset",
    )
    parser.add_argument(
        "--refine", action="store_true", help="refine the geometry first by EB-ResDBA"
    )
    parser.add_argument(
        "--filter-visible", action="store_true", help="drop points that hang in the air"
    )
    parser.add_argument(
        "--keyframes", type=int, help="show SAM 3 at most this many views; default: all"
    )
    parser.add_argument(
        "--coverage",
        type=float,
        help="show SAM 3 only as many views as see this share of the surface",
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, default=Path("outputs/panoptic.ply"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    start, cfg = time.perf_counter(), Settings.load(args.config)
    views, geometry = Views.load(args.views), Geometry.load(args.geometry)
    if args.refine:
        from src.refinement.calibrated_ba import refined_geometry  # noqa: PLC0415 - needs the ResDBA release

        geometry = refined_geometry(views.images, *pinholes(geometry))
    asked = None
    if args.keyframes or args.coverage:
        assert not args.masks, (
            "keyframes choose the views SAM 3 sees; --masks has run it"
        )
        most, share = args.keyframes or len(views), args.coverage or 1.0
        asked = keyframes(geometry, cfg.labels, most, share)
        log.info("SAM 3 sees views %s", asked)
    linked = (
        working_associator().associate(Segmentation.load(args.masks), geometry)
        if args.masks
        else sam3_segmenter([args.prompts] if args.prompts else None).segment(
            views, geometry, asked
        )
    )
    out = panoptic_surface(
        views.images,
        geometry,
        linked,
        cfg,
        filter_visible=args.filter_visible,
        asked=asked,
    )
    if args.names:
        from src.segmentation.naming import Dino, Namer  # noqa: PLC0415 - optional, loads DINOv3

        named, spent = timed(
            Namer.load(args.names), out.segmentation, views.images, Dino()
        )
        out = replace(out, segmentation=named)
        log.info("named in %.1f s", spent)
    cloud = out.cloud(views.images)
    cloud.save_ply(args.out)
    out.segmentation.save(args.out.with_name(f"{args.out.stem}_segmentation.npz"))
    run = asdict(cfg) | {
        "git": git_hash(),
        "command": {k: str(v) for k, v in vars(args).items()},
    }
    args.out.with_suffix(".yaml").write_text(yaml.safe_dump(run))
    log.info(
        "%d of %d points, %d segments, %.0f s -> %s", len(cloud), out.keep.size,
        len(out.segmentation.classes), time.perf_counter() - start, args.out,
    )  # fmt: skip


if __name__ == "__main__":
    main()
