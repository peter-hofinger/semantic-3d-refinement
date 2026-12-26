"""The README's figures of E158, as WebP 2000 px wide.

`uv run python -m experiments.scripts.e158_surface_figures <rgb|panoptic|plots>`, after
`e158_surface`:

- `rgb`: clouds in the photographs' colours, full and filtered, against the true depth;
- `panoptic`: classes and instances of the truth, PanSt3R v2, lifted masks and ours;
- `plots`: Chamfer distance per val room before and after EB-ResDBA, mean label scores.

Rooms were fixed in E158i before its labels were seen: the presentation bedroom (dev),
and per val split the room of median Chamfer distance on LoopMap + EB, the lower of the
two middle ones. Every column is drawn alike: one square of 1.5 pixels per point, facing
points only, lit from the camera, the ceiling cut away.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from experiments.scripts import e152n_table1 as t1
from experiments.scripts import e158_surface as e
from experiments.scripts.e130a_label_errors import STUFF
from experiments.scripts.e152k_som import up_of
from experiments.scripts.e152o_far_points import far
from src.analysis.render import Camera, intrinsics, look_at, splat
from src.evaluation.labeled import align_output, grid_normals, ground_truth_cloud
from src.panoptic_surface import Settings, panoptic_surface, pinholes
from src.refinement.cameras import lift
from src.segmentation.base import NO_INSTANCE, Segmentation

FIGURES = Path("experiments/figures")
WIDTH, LEFT, GAP, LINE = 7.0, 0.22, 0.04, 0.165  # in: page, row names, gaps, a line
SIZE, OVER = (200, 286), 3  # a panel's pixels, and samples per pixel side
DPI = 2000 / WIDTH
INK, SOFT, RULE = "#191919", "#555555", "#dddddd"
RAW, NEW = "#8a8a8a", "#257de0"
QUIET = {"floor": (0.80, 0.66, 0.47), "wall": (0.62, 0.71, 0.80), "ceiling": (0.86, 0.83, 0.72)}  # fmt: skip
NOTHING = 0.80  # gray of a point without a label
CUT = 0.82  # share of the height that is drawn
ROOMS = {  # scene: split, title, and the cutout's view, offset (m) and field of view
    "ai_006_007_cam_00": ("dev", "Hypersim dev, bedroom ai_006_007 (presentation room)", 18, (0.3, -0.1, 0.0), 60.0),
    "7831862f02": ("val", "ScanNet++ val, median room 7831862f02", 4, (0.3, -0.1, 0.0), 60.0),
    "ai_031_004_cam_00": ("val", "Hypersim val, median room ai_031_004", 17, (0.4, -0.1, 0.0), 50.0),
}  # fmt: skip
BARS = {  # label row: name and colour
    e.PANST3R: ("PanSt3R v2", "#f2a600"),
    f"{e.LIFTED}, LoopMap": ("lifted masks, LoopMap", RAW),
    f"{e.OURS}, Déjà View": ("ours, Déjà View", NEW),
    f"{e.OURS}, LoopMap": ("ours, LoopMap", "#00b894"),
}
mpl.rcParams |= {
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
}  # fmt: skip


@dataclass(frozen=True)
class Cloud:
    """Points of the pixels `keep`, in metres in the true frame."""

    points: np.ndarray  # (N, 3)
    normals: np.ndarray  # (N, 3), towards the pixel's camera
    radii: np.ndarray  # (N,)
    keep: np.ndarray  # (V, H, W) bool


@dataclass(frozen=True)
class Room:
    """What every column of a scene shares."""

    ctx: dict
    up: np.ndarray
    cut: float  # height above which nothing is drawn
    cameras: dict[str, Camera]


@dataclass
class Block:
    """One room of a figure: a title, rows of panels, numbers under each column."""

    title: str
    images: list[list[np.ndarray]] = field(default_factory=list)
    sides: list[str] = field(default_factory=list)
    feet: list[str] = field(default_factory=list)


# --- clouds ---------------------------------------------------------------------------


def room_of(
    scene: str, split: str, view: int, aside: tuple[float, float, float], fov: float
) -> Room:
    """The truth, a camera over the whole room and one between the input cameras."""
    ctx = e.context(scene, split)
    views, points = ctx["views"], true_points(ctx)[ctx["valid"]]
    up = up_of(views.cam_to_world)
    height = points @ up
    low, high = np.percentile(height, (1, 99.5))
    flat = points - height[:, None] * up
    centre = (np.percentile(flat, 3, 0) + np.percentile(flat, 97, 0)) / 2 + low * up
    span = np.percentile(np.linalg.norm(flat - centre + low * up, axis=1), 97)
    ahead = views.cam_to_world[:, :3, 2].astype(np.float64).mean(0)
    ahead -= (ahead @ up) * up
    ahead /= np.linalg.norm(ahead)
    tilt, cut = np.radians(48), low + CUT * (high - low)
    eye = centre + 2.6 * span * (np.sin(tilt) * up - np.cos(tilt) * ahead)
    whole = look_at(eye, centre + 0.25 * (cut - low) * up, up)
    near = np.linalg.inv(views.cam_to_world[view].astype(np.float64))[:3]
    near[:, 3] -= np.array(aside)
    size = (OVER * SIZE[0], OVER * SIZE[1])
    return Room(ctx, up, cut, {
        "whole room": Camera(whole, intrinsics(size[1], size[0], 40.0), size),
        "cutout": Camera(near, intrinsics(size[1], size[0], fov), size),
    })  # fmt: skip


def true_points(ctx: dict) -> np.ndarray:
    """The true depth as points (V, H, W, 3), nan where it has a hole."""
    cloud = truth_cloud(ctx)
    full = np.full((*cloud.pixels.shape, 3), np.nan)
    full[cloud.pixels] = cloud.points
    return full


def truth_cloud(ctx: dict) -> object:
    """The evaluator's cloud of the true depth."""
    gt, views = ctx["gt"], ctx["views"]
    return ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )


def cloud_of(
    room: Room, points: np.ndarray, eyes: np.ndarray, normals: np.ndarray | None = None
) -> Cloud:
    """Points (V, H, W, 3) and camera centres moved onto the truth by one Sim(3)."""
    _, scale, align = align_output(truth_cloud(room.ctx), points)
    move, shift = align[:3, :3].T, align[:3, 3]
    points, eyes = points @ move + shift, eyes @ move + shift
    normals = grid_normals(points) if normals is None else normals @ move / scale
    ray = points - eyes[:, None, None]
    normals = normals * -np.sign((normals * ray).sum(-1, keepdims=True))
    keep = np.isfinite(normals).all(-1) & np.isfinite(points).all(-1)
    focal = float(room.ctx["views"].intrinsics[0, 0, 0])
    radii = 0.75 * np.linalg.norm(ray, axis=-1) / focal
    return Cloud(points[keep], normals[keep], radii[keep], keep)


def panst3r_cloud(scene: str, room: Room) -> Cloud:
    """PanSt3R v2's points without the few that lead the alignment astray."""
    with np.load(e.panst3r_path(scene)) as f:
        points, poses = f["points"].astype(np.float64), f["cam_to_world"]
    points[far(points, room.ctx["valid"])] = np.nan
    return cloud_of(room, points, poses[:, :3, 3].astype(np.float64))


def part_of(cloud: Cloud, keep: np.ndarray) -> Cloud:
    """The points of a cloud whose pixels are in keep (V, H, W)."""
    stay = keep[cloud.keep]
    parts = (x[stay] for x in (cloud.points, cloud.normals, cloud.radii))
    return Cloud(*parts, cloud.keep & keep)


def raw_cloud(scene: str, room: Room, split: str, arm: str) -> Cloud:
    """An arm's full cloud."""
    depth, rig = pinholes(e.geometry_of(scene, split, arm))
    return cloud_of(room, lift(depth, rig).numpy(), rig.rotation_centre()[1].numpy())


def ours(scene: str, room: Room, arm: str) -> tuple[Cloud, Cloud, Segmentation]:
    """Our full cloud, the filtered one, and the labels of both."""
    linked = Segmentation.load(e.linked_path(scene, arm))
    linked.classes = room.ctx["data"].names(linked.classes)
    geometry = e.geometry_of(scene, ROOMS[scene][0], arm)
    images = room.ctx["views"].images
    got = panoptic_surface(
        images, geometry, linked, Settings.load(), filter_visible=True
    )
    eyes = pinholes(geometry)[1].rotation_centre()[1].numpy()
    clean = cloud_of(room, got.points, eyes, got.normals)
    full = raw_cloud(scene, room, ROOMS[scene][0], arm)
    return full, part_of(clean, got.keep), got.segmentation


def draw(
    cloud: Cloud, colour: np.ndarray, room: Room, camera: Camera, dark: float
) -> np.ndarray:
    """An image of a cloud with a colour per pixel (V, H, W, 3) of the input views.

    dark: the light on a colour seen edge-on; 1 draws photographs as they are.
    """
    eye = -camera.world_to_cam[:, :3].T @ camera.world_to_cam[:, 3]
    ray = cloud.points - eye
    lit = -(cloud.normals * ray).sum(1) / np.linalg.norm(ray, axis=1)
    show = (lit > 0) & (cloud.points @ room.up < room.cut)
    shade = colour[cloud.keep][show] * (dark + (1 - dark) * lit[show, None])
    image = splat(
        *(torch.from_numpy(x) for x in (cloud.points[show], shade, cloud.radii[show])),
        camera,
    )
    return image.reshape(SIZE[0], OVER, SIZE[1], OVER, 3).mean((1, 3)).clip(0, 1)


# --- colours of labels ----------------------------------------------------------------


def class_colours(names: list[str]) -> dict[str, np.ndarray]:
    """One colour per class: quiet ones for floor and walls, spread hues for things."""
    things = [n for n in names if n not in QUIET]
    hues = {
        n: hsv_to_rgb((0.618 * i % 1, (0.8, 0.5)[i // 9 % 2], (0.9, 0.65)[i // 5 % 2]))
        for i, n in enumerate(things)
    }
    return {n: np.array(QUIET[n]) if n in QUIET else hues[n] for n in names}


def instance_colours(
    seg: Segmentation, ctx: dict, names: dict[int, str]
) -> dict[int, np.ndarray]:
    """The colour of the true instance that each thing overlaps best, pale if none."""
    mine, true = (x.instance_ids[ctx["valid"]] for x in (seg, ctx["gt"]))
    out = {}
    for i, name in names.items():
        if name in STUFF:
            out[i] = np.array(QUIET[name])
            continue
        own = mine == i
        ids, shared = np.unique(true[own], return_counts=True)
        iou = [
            n / (own.sum() + (true == t).sum() - n) if t != NO_INSTANCE else 0.0
            for t, n in zip(ids, shared, strict=True)
        ]
        best = int(np.argmax(iou)) if iou else 0
        matched = bool(iou) and iou[best] > 0.1
        rng = np.random.default_rng(1000 + int(ids[best]) if matched else i)
        out[i] = hsv_to_rgb((rng.random(), *((0.8, 0.9) if matched else (0.25, 0.85))))
    return out


def painted(ids: np.ndarray, colours: dict[int, np.ndarray]) -> np.ndarray:
    """A colour per pixel, gray where it has none."""
    table = np.full((max([*colours, 0]) + 2, 3), NOTHING)
    for i, colour in colours.items():
        table[i] = colour
    return table[np.where(np.isin(ids, list(colours)), ids, -1)]


# --- pages ----------------------------------------------------------------------------


def save(page: plt.Figure, name: str) -> None:
    """Write a page as WebP."""
    page.canvas.draw()
    path = FIGURES / name
    image = Image.fromarray(np.asarray(page.canvas.buffer_rgba())[..., :3])
    image.save(path, quality=88, method=6)
    plt.close(page)
    print(path, image.size, f"{path.stat().st_size / 1e6:.2f} MB")


def plate(
    blocks: list[Block], heads: list[str], name: str,
    legend: dict[str, np.ndarray] | None = None,
) -> None:  # fmt: skip
    """Blocks of panels under two-line heads, then a legend."""
    cols, per = len(heads), 5
    wide = (WIDTH - LEFT - 0.02 - GAP * (cols - 1)) / cols
    high = wide * SIZE[0] / SIZE[1]
    keys = -(-len(legend or {}) // per)
    tall = 2 * LINE + 0.1 + keys * LINE + sum(
        3 * LINE + 0.15 + len(b.images) * (high + GAP) for b in blocks
    )  # fmt: skip
    page = plt.figure(figsize=(WIDTH, tall), dpi=DPI)

    def write(x: float, y: float, text: str, **kw: object) -> None:
        for i, line in enumerate(text.split("\n")):
            at = (y - 0.12 - i * LINE) / tall
            page.text(x / WIDTH, at, line, va="baseline", **kw)

    centre = [LEFT + col * (wide + GAP) + wide / 2 for col in range(cols)]
    y = tall - 0.02
    for x, head in zip(centre, heads, strict=True):
        write(x, y, head, ha="center")
    y -= 2 * LINE + 0.06
    for block in blocks:
        write(LEFT, y, block.title, ha="left", weight="bold")
        y -= LINE + 0.05
        for row, side in zip(block.images, block.sides, strict=True):
            for x, image in zip(centre, row, strict=True):
                box = (
                    (x - wide / 2) / WIDTH,
                    (y - high) / tall,
                    wide / WIDTH,
                    high / tall,
                )
                ax = page.add_axes(box)
                ax.imshow(image, interpolation="lanczos")
                ax.set(xticks=[], yticks=[])
                plt.setp(ax.spines.values(), color=RULE, linewidth=0.6)
            page.text(0.09 / WIDTH, (y - high / 2) / tall, side,
                      rotation=90, ha="center", va="center")  # fmt: skip
            y -= high + GAP
        for x, text in zip(centre, block.feet, strict=True):
            write(x, y, text, ha="center")
        y -= 2 * LINE + 0.1
    for i, (label, colour) in enumerate((legend or {}).items()):
        x, at = LEFT + (i % per) * (WIDTH - LEFT) / per, y - (i // per) * LINE
        page.add_artist(Rectangle(
            (x / WIDTH, (at - 0.13) / tall), 0.13 / WIDTH, 0.11 / tall,
            color=colour, transform=page.transFigure,
        ))  # fmt: skip
        write(x + 0.18, at, label, ha="left")
    save(page, name)


def rgb() -> None:
    """Four clouds and the truth in the photographs' colours."""
    heads = ["Déjà View\nfull cloud", "PanSt3R v2\nfar points cut", "LoopMap + EB\nfull cloud",
             "LoopMap + EB\nfiltered", "true depth\ndrawn alike"]  # fmt: skip
    blocks = []
    for scene, (split, title, *cutout) in ROOMS.items():
        room = room_of(scene, split, *cutout)
        ctx, photo = room.ctx, room.ctx["views"].images / 255
        full, clean, _ = ours(scene, room, "LoopMap + EB")
        eyes = ctx["views"].cam_to_world[:, :3, 3].astype(np.float64)
        clouds = [
            raw_cloud(scene, room, split, "Déjà View"),
            panst3r_cloud(scene, room) if e.panst3r_path(scene).is_file() else None,
            full, clean, cloud_of(room, true_points(ctx), eyes),
        ]  # fmt: skip
        block = Block(title)
        for side, camera in room.cameras.items():
            blank = np.ones((*SIZE, 3))
            block.images.append([
                blank if x is None else draw(x, photo, room, camera, 1.0) for x in clouds
            ])  # fmt: skip
            block.sides.append(side)
        for row in (f"{e.OURS}, Déjà View", e.TRIMMED, f"{e.OURS}, LoopMap + EB", f"{e.FILTERED}, LoopMap + EB"):  # fmt: skip
            if not e.path_of(row, scene).is_file():
                block.feet.append(f"not run on {split}")
                continue
            x = {k: float(q[0]) for k, q in e.read(row, [scene]).items()}
            block.feet.append(f"{x['chamfer']:.2f} cm   {x['f2']:.1f} %\n"
                              f"{x['normal']:.1f}°   {x['flying']:.1f} %")  # fmt: skip
        block.feet.append("Chamfer, F@2cm\nnormals, flying")
        blocks.append(block)
    plate(blocks, heads, "e158i_val_rgb_teaser.webp")


def panoptic() -> None:
    """Classes, instances and a cutout of the two val rooms on Déjà View + EB."""
    arm, found, blocks = "Déjà View + EB", {}, []
    heads = ["ground truth", "PanSt3R v2\nfar points cut", "lifted masks\n(E152n)",
             "ours\nfull cloud", "ours\nfiltered"]  # fmt: skip
    share: dict[str, float] = {}
    for scene in list(ROOMS)[1:]:
        split, _, *cutout = ROOMS[scene]
        room = room_of(scene, split, *cutout)
        ctx, data = room.ctx, room.ctx["data"]
        full, clean, seg = ours(scene, room, arm)
        eyes = ctx["views"].cam_to_world[:, :3, 3].astype(np.float64)
        linked = Segmentation.load(e.linked_path(scene, arm))
        geometry = e.geometry_of(scene, split, arm)
        columns = [
            (cloud_of(room, true_points(ctx), eyes),
             Segmentation(ctx["gt"].instance_ids, dict(ctx["gt"].classes))),
            (panst3r_cloud(scene, room), Segmentation.load(e.panst3r_path(scene))),
            (full, e.absorbed(linked, geometry, ctx["valid"])),
            (full, seg), (clean, seg),
        ]  # fmt: skip
        named = [
            {i: n for i, n in data.names(s.classes).items() if n in data.evaluated}
            for _, s in columns
        ]
        for (_, s), names in zip(columns, named, strict=True):
            for i, n in names.items():
                part = float((s.instance_ids == i)[ctx["valid"]].mean())
                share[n] = share.get(n, 0.0) + part / len(columns) / 2
        found[scene] = (room, columns, named)
    order = sorted(share, key=lambda n: (-share[n], n))
    colour = class_colours(order)
    for scene, (room, columns, named) in found.items():
        block = Block(ROOMS[scene][1])
        whole, near = room.cameras.values()
        for side, camera, by_class in (
            ("classes", whole, True), ("instances", whole, False), ("cutout", near, False),
        ):  # fmt: skip
            row = []
            for (cloud, s), names in zip(columns, named, strict=True):
                table = (
                    {i: colour[n] for i, n in names.items()} if by_class
                    else instance_colours(s, room.ctx, names)
                )  # fmt: skip
                paint = painted(s.instance_ids, table)
                row.append(draw(cloud, paint, room, camera, 0.45))
            block.images.append(row)
            block.sides.append(side)
        block.feet = ["mIoU, PQ things\nCA-PQ, floor right"]
        for key in (
            e.PANST3R,
            *(f"{k}, {arm}" for k in (e.LIFTED, e.OURS, e.FILTERED)),
        ):
            x = {k: float(q[0]) for k, q in e.read(key, [scene]).items()}
            block.feet.append(f"{x['miou']:.3f}   {x['pq_th']:.3f}\n"
                              f"{x['pq_agnostic']:.3f}   {100 * x['floor right']:.1f} %")  # fmt: skip
        blocks.append(block)
    legend = {n: colour[n] for n in order if share[n] > 0.008}
    plate(blocks, heads, "e158i_val_panoptic_teaser.webp", legend)


def dumbbells(ax: plt.Axes, root: str) -> None:
    """Chamfer distance per val room, raw to refined, hardest raw room on top."""
    y = 0.0
    for data, title in (("scannetpp", "ScanNet++ val, 20 rooms"), ("hypersim", "Hypersim val, 11")):  # fmt: skip
        scenes = t1.scenes_of(t1.dataset(data), "val")
        raw, new = (
            e.read(f"{e.OURS}, {root}{x}", scenes)["chamfer"] for x in ("", " + EB")
        )
        order, at = np.argsort(raw), y + 1.25 * np.arange(len(scenes))
        ax.hlines(at, raw[order], new[order], color=NEW, linewidth=1.4, alpha=0.45)
        ax.scatter(raw[order], at, s=26, zorder=3, linewidth=1.1, facecolor="white", edgecolor=RAW)  # fmt: skip
        ax.scatter(new[order], at, s=24, zorder=3, linewidth=0.5, facecolor=NEW, edgecolor="white")  # fmt: skip
        if root == "Déjà View":
            ax.text(-0.04, at.mean(), title, rotation=90, ha="right", va="center",
                    transform=ax.get_yaxis_transform())  # fmt: skip
        y = at[-1] + 3.2
    ax.set(xscale="log", xlim=(0.45, 34), ylim=(-1.2, y - 2), yticks=[])
    ax.set_title(root, fontsize=10)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("Chamfer (cm, log)")
    ax.grid(axis="x", color=RULE, linewidth=0.6)


def bars(ax: plt.Axes, data: str, title: str) -> None:
    """Four rows on four scores, each bar with its number."""
    keys = {"miou": "mIoU", "pq_th": "PQ things", "pq_agnostic": "CA-PQ", "floor right": "floor right"}  # fmt: skip
    scenes = t1.scenes_of(t1.dataset(data), "val")
    for i, (row, (_, colour)) in enumerate(BARS.items()):
        got = e.read(row, scenes)
        for j, k in enumerate(keys):
            x, mean = j + 0.215 * (i - 1.5), float(np.nanmean(got[k]))
            ax.bar(x, mean, 0.19, color=colour)
            ax.text(x, mean + 0.02, f"{mean:.2f}".lstrip("0"),
                    rotation=90, ha="center", va="bottom")  # fmt: skip
    ax.set(ylim=(0, 1.2), yticks=[], xticks=range(len(keys)))
    ax.set_title(title, fontsize=10)
    ax.set_xticklabels(list(keys.values()), color=INK)
    ax.tick_params(length=0)


def plots() -> None:
    """Geometry per room on the left, mean label scores on the right."""
    page = plt.figure(figsize=(WIDTH, 5.0), dpi=DPI)
    left = [page.add_axes([x, 0.2, 0.205, 0.735]) for x in (0.045, 0.265)]
    right = [page.add_axes([0.505, y, 0.49, 0.3]) for y in (0.635, 0.2)]
    for ax, root in zip(left, ("Déjà View", "LoopMap"), strict=True):
        dumbbells(ax, root)
    bars(right[0], "scannetpp", "ScanNet++ val (PanSt3R v2's training domain)")
    bars(right[1], "hypersim", "Hypersim val (outside it)")
    for ax in (*left, *right):
        ax.set_axisbelow(True)
        plt.setp(ax.spines.values(), color=RULE)
        ax.spines[["top", "right"]].set_visible(False)
    dots = [
        Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=face,
               markeredgecolor=edge, label=name)
        for name, face, edge in (("raw", "white", RAW), ("EB-ResDBA", NEW, NEW))
    ]  # fmt: skip
    page.legend(handles=dots, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=2,
                frameon=False, handletextpad=0.1, columnspacing=1.0)  # fmt: skip
    boxes = [Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in BARS.values()]
    page.legend(handles=boxes, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=2,
                frameon=False, handlelength=0.9, columnspacing=1.0)  # fmt: skip
    save(page, "e158i_val_summary_plots.webp")


if __name__ == "__main__":
    {"rgb": rgb, "panoptic": panoptic, "plots": plots}[sys.argv[1]]()
