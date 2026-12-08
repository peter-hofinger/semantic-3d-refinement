"""Turn HiRoom's rooms into backbone input and per-pixel ground truth.

HiRoom (DA3-BENCH) renders each room from about 23 cameras at 1024 x 1024 px with a
centred principal point. Per view it ships an image, a 16-bit depth PNG (metres =
value * 100 / 65535, DA3's `hiroom.py`), a world-to-camera pose in OpenCV axes and an
aliasing mask. Checked here on room 828738: view 10's depth, lifted and projected into
view 11, lands on view 11's depth within 0.05 % (median) in OpenCV axes and 42 % in
OpenGL axes, with pixel centres at +0.5 (COLMAP's convention, as Hypersim's).
Pixels the aliasing mask flags are left without ground truth, as DA3 scores them.

Writes, per room, `views_n<N>_<sampling>_<long side>.npz` (Views) and `gt_<stem>.npz`
(GroundTruth) into <output_root>/<date>-<room>-<camera set>/, the Hypersim layout, and
`splits.yaml` (val: every room of `selected_scene_list_val.txt`). The ground-truth depth
of a resized pixel is the source pixel under its centre (nearest, no mixing across
edges). HiRoom has no labels: a pixel with depth is unlabeled, one without is NO_MESH.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from src.loaders.frames import resize_view, select_frames, target_size
from src.loaders.ground_truth import NO_MESH, GroundTruth
from src.loaders.scannetpp.config import PrepareConfig
from src.loaders.views import Views
from src.segmentation.base import NO_INSTANCE

log = logging.getLogger(__name__)

DEPTH_SCALE = 100 / 65535  # metres per depth PNG unit
SCENE_LIST = "selected_scene_list_val.txt"


@dataclass
class HiroomConfig:
    """Where the unzipped benchmark is, where the output goes, and the settings."""

    raw_root: Path
    output_root: Path
    prepare: PrepareConfig = field(default_factory=PrepareConfig)


def load_config(path: Path) -> HiroomConfig:
    """Read a HiRoom config file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return HiroomConfig(
        raw_root=Path(raw["raw_root"]),
        output_root=Path(raw["output_root"]),
        prepare=PrepareConfig(**raw.get("prepare", {})),
    )


def nearest_resize(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Return the source pixel under each target pixel's centre; size is (w, h)."""
    height, width = values.shape
    new_w, new_h = size
    x = np.floor((np.arange(new_w) + 0.5) * width / new_w).astype(int)
    y = np.floor((np.arange(new_h) + 0.5) * height / new_h).astype(int)
    return values[y[:, None], x[None, :]]


def build(cfg: HiroomConfig, scene: str) -> tuple[Views, GroundTruth]:
    """Pick views, resize them, and read their depth without the aliased pixels."""
    folder = cfg.raw_root / "data" / scene
    names = sorted((p.stem for p in (folder / "image").glob("*.jpg")), key=int)
    world_to_cam = np.stack([np.load(folder / "pose" / f"{n}.npy") for n in names])
    cam_to_world = np.linalg.inv(world_to_cam.astype(np.float64))
    p = cfg.prepare
    picked = select_frames(cam_to_world[:, :3, 3], p.num_frames, p.sampling)
    k = np.load(folder / "cam_K.npy").astype(np.float64)
    images, ks, depths = [], [], []
    for i in picked:
        image = Image.open(folder / "image" / f"{names[i]}.jpg").convert("RGB")
        image = np.asarray(image)
        height, width = image.shape[:2]
        assert np.allclose(k[:2, 2], [width / 2, height / 2]), (k, image.shape)
        size = target_size(width, height, p.long_side, p.patch_size)
        resized, k_scaled = resize_view(image, k, size)
        raw = np.asarray(Image.open(folder / "depth" / f"{names[i]}.png"))
        assert raw.dtype == np.uint16, raw.dtype
        assert raw.shape == (height, width), raw.shape
        depth = raw.astype(np.float64) * DEPTH_SCALE
        mask = folder / "aliasing_mask" / f"{names[i]}.png"
        if mask.is_file():
            depth[np.asarray(Image.open(mask)) > 0] = 0
        images.append(resized)
        ks.append(k_scaled)
        depths.append(nearest_resize(depth, size))
    depth = np.stack(depths).astype(np.float32)
    views = Views(
        scene_id=scene.replace("/", "-"),
        names=[names[i] for i in picked],
        images=np.stack(images),
        intrinsics=np.stack(ks).astype(np.float32),
        cam_to_world=cam_to_world[picked].astype(np.float32),
    )
    ids = np.where(depth > 0, NO_INSTANCE, NO_MESH).astype(np.int32)
    return views, GroundTruth(instance_ids=ids, depth=depth, classes={})


def main() -> None:
    """Prepare every room of the benchmark's list (or the chosen ones)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hiroom.yaml"))
    parser.add_argument("--scenes", nargs="+", help="default: every listed room")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    listed = (cfg.raw_root / SCENE_LIST).read_text(encoding="utf-8").split()
    scenes = args.scenes or listed
    p = cfg.prepare
    stem = f"views_n{p.num_frames}_{p.sampling}_{p.long_side}"
    for scene in scenes:
        views, gt = build(cfg, scene)
        path = cfg.output_root / views.scene_id / f"{stem}.npz"
        views.save(path)
        gt.save(path.with_name(f"gt_{path.stem}.npz"))
        log.info(
            "%s: %d views %s, depth on %.0f%% of pixels, %.1f-%.1f m",
            views.scene_id,
            len(views),
            "x".join(map(str, views.images.shape[1:3])),
            100 * (gt.depth > 0).mean(),
            gt.depth[gt.depth > 0].min(),
            gt.depth[gt.depth > 0].max(),
        )
    splits = {"val": [s.replace("/", "-") for s in listed]}
    (cfg.output_root / "splits.yaml").write_text(yaml.safe_dump(splits))


if __name__ == "__main__":
    main()
