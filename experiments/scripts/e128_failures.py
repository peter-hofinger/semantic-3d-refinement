"""E128y: LoopMap looks through glass and rebuilds reflections, on one slide.

In three `val` rooms LoopMap's points on one flat surface land meters behind it. `solve`
aligns its cloud to the truth by one Sim(3) fitted without that surface, so that the
failure does not shift the rest of the room, and collects the points that belong to the
surface but lie more than 25 cm behind its plane n x = o. It then asks what they are: the
real room behind the pane, or the room's mirror image x - 2 (n x - o) n? Both are rendered
into the view shown, and LoopMap's depth is compared with theirs pixel by pixel. The
mirror's plane is also tried 12.5 cm in front of the labeled wall, where the image fits best.
`draw` writes the figure: photo and floor plan of each room, and all 53 rooms.

`uv run python -m experiments.scripts.e128_failures solve|draw`
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from scipy import ndimage

mpl.use("Agg")
from matplotlib import pyplot as plt

RUNS = Path("runs/e128")
DATA = RUNS / "failures.npz"
OUT = Path("experiments/figures/e128_loopmap_failures")
BEHIND, FLAT, FLOOR = 0.25, 0.02, 0.15  # m
MIN_PIXELS, NEARER = 500, 0.125  # m
PAGE = (10.0, 5.625)  # in, 16:9
CELL, FEWEST = 0.02, 4  # m, and the points that a cell of the plan needs
BLUE, ORANGE, GRAY, INK = "#0065BD", "#E37222", "#8C8C8C", "#1A1A1A"
SPLITS = {"dev": 3, "train": 12, "val": 11, "fresh": 27}
mpl.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


@dataclass(frozen=True)
class Room:
    """A room, the view shown, and the surface that LoopMap does not see."""

    scene: str
    view: int
    instance: int
    normal: tuple[float, float, float]  # towards the cameras
    offset: float  # m
    cut: float  # m, the floor plan shows what lies below
    window: tuple[float, float, float]  # m: plan's center, lower and upper end
    label: str


ROOMS = (
    Room(
        "ai_004_004",
        18,
        38,
        (-0.0449, 0.999, 0.0),
        4.1469,
        2.0,
        (-0.35, -5.3, 5.6),
        "Glass door",
    ),
    Room(
        "ai_004_010",
        4,
        -1,
        (1.0, 0.0, 0.0),
        -1.0983,
        2.6,
        (0.15, -7.2, 7.2),
        "Glass wall",
    ),
    Room(
        "ai_005_005",
        13,
        -1,
        (1.0, 0.0, 0.0),
        -2.5917,
        2.1,
        (0.0, -6.0, 7.4),
        "Glossy wall",
    ),
)


def solve() -> None:
    """Align LoopMap's cloud of every room, test what lies behind the surface, store it."""
    from experiments.scripts.e128_common import (  # noqa: PLC0415 - needs the GPU
        STEM,
        Geometry,
        GroundTruth,
        Views,
        folders,
        rig_of,
    )
    from src.evaluation.labeled import ground_truth_cloud, umeyama  # noqa: PLC0415
    from src.refinement.cameras import Cameras, lift  # noqa: PLC0415

    kept = {}
    for room in ROOMS:
        folder = next(f for f in folders("val") if f.name.startswith(room.scene))
        views = Views.load(folder / f"{STEM}.npz")
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        cloud = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        true = np.full((*cloud.pixels.shape, 3), np.nan)
        true[cloud.pixels] = cloud.points
        normal = np.array(room.normal) / np.linalg.norm(room.normal)
        surface = np.abs(true @ normal - room.offset) < FLAT
        surface &= gt.instance_ids == room.instance
        depth, rig = rig_of(Geometry.load(folder / f"loopmap768_{STEM}.npz"))
        cameras = Cameras(rig.k.float(), rig.world_to_cam.float())
        points = lift(depth.float(), cameras).double().cpu().numpy()
        rest = cloud.pixels & ~surface
        scale, rotation, shift = umeyama(points[rest], true[rest])
        points = scale * points @ rotation.T + shift
        behind = surface & (points @ normal < room.offset - BEHIND)
        off = np.linalg.norm(points - true, axis=-1)
        deep = room.offset - points[behind] @ normal
        print(
            f"{room.scene}: {behind.sum() / surface.sum():.0%} of the surface's pixels lie "
            f"behind it, by {np.median(deep):.2f} m; the rest of the room is "
            f"{100 * np.median(off[rest]):.1f} cm off (medians)"
        )
        pose = views.cam_to_world[room.view].astype(np.float64)
        k = views.intrinsics[room.view].astype(np.float64)
        k[:2, 2] -= 0.5
        z = ((points[room.view] - pose[:3, 3]) @ pose[:3, :3])[..., 2]
        z = np.where(behind[room.view], z, np.nan)
        compare(z, true[rest], room, pose, k)
        low = points[..., 2] < room.cut
        low &= points[..., 2] > FLOOR
        edge = true[surface]
        kept |= {
            f"{room.scene}|image": views.images[room.view],
            f"{room.scene}|surface": surface[room.view],
            f"{room.scene}|behind": behind[room.view],
            f"{room.scene}|plan": plan(points[rest & low], normal, room.offset),
            f"{room.scene}|phantom": plan(points[behind], normal, room.offset),
            f"{room.scene}|pane": plan(edge, normal, room.offset)[:, 0],
            f"{room.scene}|camera": plan(pose[:3, 3], normal, room.offset),
            f"{room.scene}|look": plan(pose[:3, 2], normal, 0.0),
        }
    np.savez_compressed(DATA, **kept)


def plan(points: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Floor-plan coordinates (..., 2): along the surface, and depth behind it."""
    along = np.cross(normal, [0.0, 0.0, 1.0])
    along /= np.linalg.norm(along)
    out = np.stack((-points @ along, offset - points @ normal), -1)
    return out.astype(np.float32)


def compare(
    found: np.ndarray, room: np.ndarray, at: Room, pose: np.ndarray, k: np.ndarray
) -> None:
    """Print LoopMap's depth at the failing pixels (H, W), and that of both rooms there."""
    normal = np.array(at.normal) / np.linalg.norm(at.normal)
    behind = ~np.isnan(found)
    print(f"  view {at.view}: LoopMap {np.median(found[behind]):.2f} m")
    for name, nearer in (("real", None), ("mirrored", 0.0), ("mirrored", NEARER)):
        cloud = room[room @ normal < at.offset - BEHIND]
        if nearer is not None:
            offset = at.offset + nearer
            cloud = room[room @ normal > at.offset + FLAT]
            cloud = cloud - 2 * (cloud @ normal - offset)[:, None] * normal
        seen = rendered(cloud, pose, k, found.shape)
        both = behind & np.isfinite(seen)
        if both.sum() < MIN_PIXELS:
            print(f"  {name} room: not seen behind the surface")
            continue
        gap = np.abs(seen - found)[both]
        print(
            f"  {name} room, plane {nearer or 0:.3f} m nearer: {np.median(seen[both]):.2f} m, "
            f"LoopMap {100 * np.median(gap):.1f} cm from it, {both.sum() / behind.sum():.0%} of pixels"
        )


def rendered(
    cloud: np.ndarray, pose: np.ndarray, k: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    """Nearest z-depth of a cloud in a view, infinite where no point falls."""
    seen = (cloud - pose[:3, 3]) @ pose[:3, :3]
    seen = seen[seen[:, 2] > FLAT]
    u, v = np.rint((seen @ k.T)[:, :2] / seen[:, 2:]).astype(int).T
    inside = (u >= 0) & (u < size[1]) & (v >= 0) & (v < size[0])
    depth = np.full(size, np.inf)
    np.minimum.at(depth, (v[inside], u[inside]), seen[inside, 2])
    return depth


def errors() -> dict[str, tuple[float, float]]:
    """Chamfer distance (cm) of Deja View and LoopMap, unrefined, in every room."""
    out = {}
    for split, count in SPLITS.items():
        paths = sorted((RUNS / "upgrade" / split).glob("*.json"))
        assert len(paths) == count, (split, len(paths))
        for path in paths:
            raw = json.loads(path.read_text())["raw"]
            out[path.stem[:10]] = (raw["dejaview_k16"]["cm"], raw["loopmap768"]["cm"])
    return out


def number(axis: plt.Axes, place: tuple[float, float], text: str, coords: str) -> None:
    """Write a room's number on an orange disc."""
    axis.annotate(
        text, place, xycoords=coords, ha="center", va="center", color="white",
        fontsize=11, fontweight="bold", zorder=9,
        bbox={"boxstyle": "circle,pad=0.28", "fc": ORANGE, "ec": "white", "lw": 1},
    )  # fmt: skip


def photo(
    axis: plt.Axes, image: np.ndarray, surface: np.ndarray, behind: np.ndarray
) -> None:
    """Show a photo with the surface outlined and the pixels placed behind it tinted."""
    tint = 255 * np.array(mpl.colors.to_rgb(ORANGE))
    shown = np.where(behind[..., None], 0.45 * image + 0.55 * tint, image)
    axis.imshow(shown.astype(np.uint8), interpolation="lanczos")
    whole = np.pad(surface, 12, mode="edge")
    whole = ndimage.binary_closing(whole, iterations=9)
    whole = ndimage.binary_opening(whole, iterations=5)[12:-12, 12:-12]
    axis.contour(whole.astype(float), [0.5], colors=[BLUE], linewidths=1.8)
    axis.axis("off")


def cells(axis: plt.Axes, points: np.ndarray, color: str, fewest: int) -> None:
    """Fill the cells of the plan that hold at least `fewest` points."""
    u, v = (np.arange(*ends, CELL) for ends in (axis.get_xlim(), axis.get_ylim()))
    count = np.histogram2d(points[:, 1], points[:, 0], (v, u))[0]
    rgba = np.zeros((*count.shape, 4))
    rgba[..., :3] = mpl.colors.to_rgb(color)
    rgba[..., 3] = np.where(count >= fewest, np.clip(0.45 + 0.1 * count, 0, 1), 0)
    axis.imshow(rgba, origin="lower", extent=(u[0], u[-1], v[0], v[-1]))


def floor(
    axis: plt.Axes, data: dict[str, np.ndarray], room: Room, shape: float
) -> None:
    """Draw the plan from above, width over height `shape`, the camera looking up."""
    u, low, high = room.window
    half = shape * (high - low) / 2
    limits = {"xlim": (u - half, u + half), "ylim": (low, high)}
    axis.set(**limits)
    cells(axis, data["plan"], GRAY, FEWEST)
    cells(axis, data["phantom"], ORANGE, FEWEST // 2)
    axis.plot(
        np.percentile(data["pane"], (0.2, 99.8)), (0, 0), color=BLUE, lw=4,
        solid_capstyle="butt",
    )  # fmt: skip
    eye, look = data["camera"], data["look"] / np.linalg.norm(data["look"])
    across = np.array([look[1], -look[0]])
    corners = [eye + 0.17 * half * (look + t * across) for t in (-0.6, 0.6)]
    axis.fill(*np.stack([eye, *corners]).T, fc="white", ec=INK, lw=1.5, zorder=8)
    start = u + 0.8 * half - 2
    axis.plot((start, start + 2), (low, low), color=INK, lw=2.2, clip_on=False)
    axis.annotate(
        "2 m", (start + 1, low), (0, 4), textcoords="offset points", ha="center",
        fontsize=10,
    )  # fmt: skip
    axis.set(**limits)
    axis.axis("off")


def overview(axis: plt.Axes) -> None:
    """Draw LoopMap's against Deja View's error in all 53 rooms."""
    table = errors()
    ends = (0.5, 130)
    axis.fill_between(ends, ends, ends[0], color="#F1F1F1", lw=0)
    axis.plot(ends, ends, color=GRAY, lw=1)
    shown = [r.scene for r in ROOMS]
    rest = np.array([e for s, e in table.items() if s not in shown])
    axis.scatter(*rest.T, s=24, c=GRAY, ec="white", lw=0.5, zorder=3)
    offsets = ((1.35, 2.0), (0.5, 1.5), (1, 2.2))
    for k, (scene, away) in enumerate(zip(shown, offsets, strict=True)):
        x, y = table[scene]
        axis.plot((x, x * away[0]), (y, y * away[1]), color=ORANGE, lw=1.2, zorder=4)
        axis.scatter(x, y, s=32, c=ORANGE, ec="white", lw=0.5, zorder=5)
        number(axis, (x * away[0], y * away[1]), str(k + 1), "data")
    axis.set(xscale="log", yscale="log", xlim=ends, ylim=ends, aspect="equal")
    ticks = (1, 10, 100)
    axis.set_xticks(ticks, ticks)
    axis.set_yticks(ticks, ticks)
    axis.minorticks_off()
    axis.tick_params(length=0, labelsize=10)
    axis.spines[:].set_visible(False)
    axis.set_xlabel("Déjà View error (cm)", labelpad=2)
    axis.set_ylabel("LoopMap error (cm)", labelpad=0)


def draw() -> None:
    """Write the figure as 480 DPI PNG and as PDF."""
    stored = np.load(DATA)
    figure = plt.figure(figsize=PAGE)

    def axes(x: float, y: float, w: float, h: float) -> plt.Axes:
        """Axes placed in inches from the page's lower left corner."""
        return figure.add_axes((x / PAGE[0], y / PAGE[1], w / PAGE[0], h / PAGE[1]))

    wide, low, tall = 2.2, 0.2, 3.2
    for k, room in enumerate(ROOMS):
        data = {n.split("|")[1]: stored[n] for n in stored.files if room.scene in n}
        left = 0.2 + 2.4 * k
        axis = axes(left, 3.55, wide, 0.75 * wide)
        photo(axis, data["image"], data["surface"], data["behind"])
        number(axis, (0.1, 0.87), str(k + 1), "axes fraction")
        axis.set_title(room.label, fontsize=14, fontweight="bold", pad=5)
        floor(axes(left, low, wide, tall), data, room, wide / tall)
    overview(axes(7.95, 0.8, 1.88, 1.88))
    key = axes(7.4, 3.55, 2.5, 0.75 * wide)
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.axis("off")
    rows = (
        (BLUE, "Glass, glossy wall"),
        (ORANGE, "LoopMap behind it"),
        (GRAY, "LoopMap elsewhere"),
    )
    for k, (color, text) in enumerate(rows):
        y, thick = 0.78 - 0.28 * k, 4 if k == 0 else 9
        key.plot((0.06, 0.17), (y, y), color=color, lw=thick, solid_capstyle="butt")
        key.text(0.23, y, text, va="center", fontsize=12)
    for kind in ("png", "pdf"):
        figure.savefig(OUT.with_suffix(f".{kind}"), dpi=480, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    {"solve": solve, "draw": draw}[sys.argv[1]]()
