"""E161's previews: clouds with every pixel kept, side by side, in runs/e161_mda.

`uv run python -m experiments.scripts.e161_mda_figures bedframe [arm ...]`: the bedroom
from between its cameras and close to the bed's headboard, in the photographs' colours and
with the surface labels. Drawn by `e158_surface_figures`: one square of 1.5 pixels per
point, only points that face the camera, one Sim(3) per cloud onto the truth.
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from experiments.scripts import e158_surface_figures as f
from experiments.scripts import e161_mda as x
from src.analysis.render import Camera, intrinsics
from src.panoptic_surface import pinholes
from src.segmentation.base import Segmentation

BEDROOM = "ai_006_007_cam_00"
f.SIZE, f.OVER = (420, 600), 2


def camera(ctx: dict, view: int, aside: tuple, fov: float, turn: tuple) -> Camera:
    """An input camera moved aside (m) and turned right and down (deg)."""
    pose = np.linalg.inv(ctx["views"].cam_to_world[view].astype(np.float64))[:3]
    pose[:, 3] -= np.array(aside)
    right, down = np.radians(turn)
    yaw = [
        [np.cos(right), 0, -np.sin(right)],
        [0, 1, 0],
        [np.sin(right), 0, np.cos(right)],
    ]
    pitch = [
        [1, 0, 0],
        [0, np.cos(down), -np.sin(down)],
        [0, np.sin(down), np.cos(down)],
    ]
    size = f.OVER * f.SIZE[0], f.OVER * f.SIZE[1]
    return Camera(np.array(pitch) @ yaw @ pose, intrinsics(size[1], size[0], fov), size)


def cloud(room: f.Room, scene: str, arm: str) -> tuple[f.Cloud, Segmentation]:
    """An arm's stored cloud (`, filtered` for its filter) and labels."""
    name = arm.removesuffix(", filtered")
    files = x.OUT / "clouds" / f"{scene}__{name}"
    with np.load(files / "cloud.npz") as z:
        points, keep = z["points"], z["keep"]
    eyes = pinholes(x.geometry_of(scene, name))[1].rotation_centre()[1].numpy()
    got = f.cloud_of(room, points, eyes)
    if arm != name:
        stay = keep[got.keep]
        parts = (a[stay] for a in (got.points, got.normals, got.radii))
        got = f.Cloud(*parts, got.keep & keep)
    return got, Segmentation.load(files / "labels.npz")


def panels(
    scene: str, arms: list[str], cameras: list[Camera], *, labels: bool
) -> list[list[np.ndarray]]:
    """Rows of images, one per camera (and one more with labels), truth last."""
    room = f.room_of(scene)
    ctx, photo = room.ctx, room.ctx["views"].images / 255
    eyes = ctx["views"].cam_to_world[:, :3, 3].astype(np.float64)
    gt = ctx["gt"]
    some = [cloud(room, scene, a) for a in arms]
    some.append((
        f.cloud_of(room, f.true_points(ctx), eyes),
        Segmentation(gt.instance_ids, dict(gt.classes)),
    ))  # fmt: skip
    rows = []
    for one in cameras:
        rows.append([f.draw(c, photo, room, one, 1.0) for c, _ in some])
        if labels:
            row = []
            for c, seg in some:
                names = ctx["data"].names(seg.classes)
                names = {i: n for i, n in names.items() if n in ctx["data"].evaluated}
                table = f.instance_colours(seg, ctx, names)
                row.append(
                    f.draw(c, f.painted(seg.instance_ids, table), room, one, 0.45)
                )
            rows.append(row)
    return rows


def sheet(rows: list[list[np.ndarray]], heads: list[str], path: Path) -> None:
    """Panels in a plain grid."""
    fig, axes = plt.subplots(
        len(rows), len(heads), figsize=(5 * len(heads), 3.6 * len(rows)),
        layout="constrained", squeeze=False,
    )  # fmt: skip
    for line, row in zip(axes, rows, strict=True):
        for ax, image in zip(line, row, strict=True):
            ax.imshow(image)
            ax.set(xticks=[], yticks=[])
    for ax, head in zip(axes[0], heads, strict=True):
        ax.set_title(head)
    fig.savefig(path, dpi=100)
    print(path)


def main() -> None:
    """Draw the bedroom preview."""
    arms = sys.argv[2:] or ["LoopMap + EB", "LoopMap + EB, filtered", x.MDA]
    ctx = x.e.context(BEDROOM, "dev")
    cameras = [
        camera(ctx, 18, (0.3, -0.1, 0.0), 60.0, (0, 0)),
        camera(ctx, 18, (0.3, -0.1, 0.0), 28.0, (0, 0)),
    ]
    rows = panels(BEDROOM, arms, cameras, labels=True)
    sheet(rows, [*arms, "GT depth (drawn alike)"], x.OUT / "bedframe_check.png")


if __name__ == "__main__":
    main()
