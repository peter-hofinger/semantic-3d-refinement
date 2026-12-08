"""Turn the Neural RGB-D rooms into backbone input and per-pixel ground truth.

Each room is a rendered camera trajectory at 640 x 480 px: `images/img<i>.png`,
noise-free depth `depth/depth<i>.png` (uint16, millimetres), one focal length
(`focal.txt`) with the principal point at the image centre, and camera-to-world poses
in OpenGL axes (`poses.txt`, 4 x 4 per frame). Checked here on breakfast_room: frame
0's depth, lifted and projected into frame 20, lands on frame 20's depth within 0.04 %
(median) with OpenGL axes and pixel centres at +0.5, 6.9 % with OpenCV axes. Frames
whose pose is not finite are skipped.

Writes, per room, `views_n<N>_<sampling>_<long side>.npz` (Views, OpenCV axes) and
`gt_<stem>.npz` (GroundTruth) into <output_root>/<room>/, the Hypersim layout, and
`splits.yaml` (val: every room). The ground-truth depth of a resized pixel is the source
pixel under its centre (nearest). NRGBD ships no labels: a pixel with depth is
unlabeled, one without is NO_MESH.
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
from src.loaders.hiroom.prepare import nearest_resize
from src.loaders.scannetpp.config import PrepareConfig
from src.loaders.views import Views
from src.segmentation.base import NO_INSTANCE

log = logging.getLogger(__name__)

DEPTH_SCALE = 1e-3  # metres per depth PNG unit
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # flips the camera's y and z axes


@dataclass
class NrgbdConfig:
    """Where the unzipped rooms are, where the output goes, the rooms and settings."""

    raw_root: Path
    output_root: Path
    scenes: list[str]
    prepare: PrepareConfig = field(default_factory=PrepareConfig)


def load_config(path: Path) -> NrgbdConfig:
    """Read an NRGBD config file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return NrgbdConfig(
        raw_root=Path(raw["raw_root"]),
        output_root=Path(raw["output_root"]),
        scenes=[str(s) for s in raw["scenes"]],
        prepare=PrepareConfig(**raw.get("prepare", {})),
    )


def build(cfg: NrgbdConfig, scene: str) -> tuple[Views, GroundTruth]:
    """Pick frames uniformly over the trajectory, resize them, read their depth."""
    folder = cfg.raw_root / scene
    poses = np.loadtxt(folder / "poses.txt").reshape(-1, 4, 4)
    valid = np.flatnonzero(np.isfinite(poses).all((1, 2)))
    cam_to_world = poses[valid] @ GL_TO_CV
    p = cfg.prepare
    picked = valid[select_frames(cam_to_world[:, :3, 3], p.num_frames, p.sampling)]
    focal = float((folder / "focal.txt").read_text())
    images, ks, depths = [], [], []
    for i in picked:
        image = np.asarray(Image.open(folder / "images" / f"img{i}.png").convert("RGB"))
        height, width = image.shape[:2]
        k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        size = target_size(width, height, p.long_side, p.patch_size)
        resized, k_scaled = resize_view(image, k, size)
        raw = np.asarray(Image.open(folder / "depth" / f"depth{i}.png"))
        assert raw.dtype == np.uint16, raw.dtype
        assert raw.shape == (height, width), raw.shape
        images.append(resized)
        ks.append(k_scaled)
        depths.append(nearest_resize(raw.astype(np.float64) * DEPTH_SCALE, size))
    depth = np.stack(depths).astype(np.float32)
    views = Views(
        scene_id=scene,
        names=[str(i) for i in picked],
        images=np.stack(images),
        intrinsics=np.stack(ks).astype(np.float32),
        cam_to_world=(poses[picked] @ GL_TO_CV).astype(np.float32),
    )
    ids = np.where(depth > 0, NO_INSTANCE, NO_MESH).astype(np.int32)
    return views, GroundTruth(instance_ids=ids, depth=depth, classes={})


def main() -> None:
    """Prepare every room of the config (or the chosen ones)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/nrgbd.yaml"))
    parser.add_argument("--scenes", nargs="+", help="default: every room")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    p = cfg.prepare
    stem = f"views_n{p.num_frames}_{p.sampling}_{p.long_side}"
    for scene in args.scenes or cfg.scenes:
        views, gt = build(cfg, scene)
        path = cfg.output_root / scene / f"{stem}.npz"
        views.save(path)
        gt.save(path.with_name(f"gt_{path.stem}.npz"))
        log.info(
            "%s: %d views %s, depth on %.0f%% of pixels, %.1f-%.1f m",
            scene,
            len(views),
            "x".join(map(str, views.images.shape[1:3])),
            100 * (gt.depth > 0).mean(),
            gt.depth[gt.depth > 0].min(),
            gt.depth[gt.depth > 0].max(),
        )
    (cfg.output_root / "splits.yaml").write_text(yaml.safe_dump({"val": cfg.scenes}))


if __name__ == "__main__":
    main()
