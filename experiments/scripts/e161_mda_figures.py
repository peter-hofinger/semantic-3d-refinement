"""E161's previews: clouds with every pixel kept, side by side, in runs/e161_mda.

`uv run python -m experiments.scripts.e161_mda_figures`: the bedroom from between its
cameras and close to the bed's curved end, and two ScanNet++ dev rooms, in the photographs'
colours and with the surface labels. Drawn by `e158_surface_figures`: one square of 1.5 pixels per
point, only points that face the camera, one Sim(3) per cloud onto the truth.
"""

import json

import numpy as np
from matplotlib import pyplot as plt

from experiments.scripts import e158_surface_figures as f
from experiments.scripts import e161_mda as x
from src.analysis.render import Camera, intrinsics
from src.panoptic_surface import pinholes
from src.segmentation.base import Segmentation

ARMS = {  # row of `e161_mda`: head of its column
    "LoopMap + EB": "LoopMap + EB\nfull",
    "LoopMap + EB, filtered": "LoopMap + EB\n--filter-visible",
    x.MDA: "MDA\nunfiltered, 100 % of the points",
    "MDA by both": "MDA in LoopMap's cameras\nmode selected, 100 % of the points",
}
BLOCKS = {  # scene: title, shots (view, step aside in m, field of view, turn right and down)
    "ai_006_007_cam_00": ("bedroom ai_006_007 (Hypersim)", [
        (18, (0.3, -0.1, 0.0), 60.0, (0, 0)), (18, (0.3, -0.1, 0.0), 30.0, (14, 12)),
    ]),
    "7b6477cb95": ("office 7b6477cb95 (ScanNet++ dev)", [(17, (0.2, -0.1, 0.0), 80.0, (0, 0))]),
    "5942004064": ("flat 5942004064 (ScanNet++ dev)", [(18, (0.2, -0.1, 0.0), 80.0, (0, 0))]),
}  # fmt: skip
CAPTION = (
    "Look at the bed's curved end: the filter erases it, MDA keeps it but sprays points around it. "
    "On ScanNet++ MDA's own cameras fail, so the room falls apart;\nin LoopMap's cameras it holds "
    "and the spray looks thinner, but over twice as many points hang 5 cm before the surface. Numbers are of the room above them. "
    "Instances have the colour of the true one they cover best; gray: no label."
)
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


def numbers(row: str, scene: str) -> str:
    """One room's scores under its column."""
    r = json.loads(x.score_path(row, scene).read_text())
    return (
        f"Chamfer {r['chamfer']:.2f} cm   F@2cm {r['f2']:.1f} %\n"
        f"normals {r['normal']:.1f}°   flying {r['flying']:.1f} %   kept {r['kept']:.0f} %\n"
        f"mIoU {r['miou']:.3f}   PQ things {r['pq_th']:.3f}   CA-PQ {r['pq_agnostic']:.3f}"
    )


def main() -> None:
    """Draw every block and write the page."""
    rows, sides, feet = [], [], {}
    for scene, (title, shots) in BLOCKS.items():
        f.ROOMS[scene] = ("dev", title, shots[0][0], shots[0][1], shots[0][2])
        ctx = x.e.context(scene, "dev")
        for i, shot in enumerate(shots):
            drawn = panels(scene, list(ARMS), [camera(ctx, *shot)], labels=True)
            rows += drawn
            sides += [
                f"{title}\n{'close-up, ' if i else ''}{k}" for k in ("RGB", "instances")
            ]
        feet[len(rows) - 1] = [
            *(numbers(a, scene) for a in ARMS),
            "one Sim(3) per cloud",
        ]
    fig, axes = plt.subplots(
        len(rows), len(ARMS) + 1, figsize=(5 * len(ARMS) + 5, 3.7 * len(rows) + 1.5),
        layout="constrained",
    )  # fmt: skip
    for i, (line, row) in enumerate(zip(axes, rows, strict=True)):
        line[0].set_ylabel(sides[i], fontsize=13)
        for j, (ax, image) in enumerate(zip(line, row, strict=True)):
            ax.imshow(image)
            ax.set(xticks=[], yticks=[])
            if i in feet:
                ax.set_xlabel(feet[i][j], fontsize=13)
    for ax, head in zip(
        axes[0], [*ARMS.values(), "GT depth\n(drawn alike)"], strict=True
    ):
        ax.set_title(head, fontsize=16, weight="bold")
    fig.supxlabel(CAPTION, fontsize=14)
    path = x.OUT / "e161_mda_bedframe_and_scannet_dev.png"
    fig.savefig(path, dpi=100)
    print(path)


if __name__ == "__main__":
    main()
