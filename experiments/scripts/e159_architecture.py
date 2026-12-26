"""The architecture of surface panoptics v0.2 as a figure, with every picture computed.

`solve` runs the shipped pipeline once on 40 views of the living room `ai_010_007` (dev,
the room of ResDBA's figure, `e128_architecture`) and keeps what its stages return: SAM
3's masks, the view graph, the class with most votes (none on a tie with *nothing*), the
labels on knots, the pixels solved again, the candidates before the joins and the final
labels. 40 views, because up to 21 every pair of views is compared and the graph says
nothing. `render` draws the clouds. `draw` lays the page out at its printed size, 7.0
in, in the look of ResDBA's figure; words are 8 pt or larger. Gray is *no label*.

`HF_HUB_OFFLINE=1 uv run python -m experiments.scripts.e159_architecture <command>`

The PDF's pictures are JPEG, written by Ghostscript, as those of the SVG are by Pillow.
"""

import base64
import io
import re
import subprocess
import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from experiments.scripts.e128_architecture import (
    ACCENT,
    BLUE,
    GRAY,
    GREEN,
    INK,
    PLAIN,
    RAIL,
    painted,
)

RUNS = Path("runs/e159_arch")
STAGES, CLOUDS = RUNS / "stages.npz", RUNS / "clouds.npz"
VIEWS = Path("runs/e128/views/ai_010_007_40.npz")
OUT = Path("experiments/figures/surface_panoptics_v02_arch")
WIDTH, HEIGHT = 7.0, 2.95  # in, as printed over two columns
TOP = 2.74  # in, the heads' baseline
SMALL, BOLD, HEAD = 8.0, 8.4, 9.4  # pt
LINE = 0.7  # pt
SHARP = 300  # dpi of the pictures in the vector files
INPUTS = (1, 12, 16, 33)
SEEN = 1  # the view whose depth and masks are shown
LINKED, TIED = (1, 16), 4  # the views whose masks are linked, the objects shown
HEALED = 15, slice(150, 292), slice(140, 330)  # the stairs behind the sofa, no mask
JOINED = 31, slice(228, 340), slice(182, 332)  # a table found as two objects
EYE = {"view": 1, "back": 0.2, "up": 0.24, "down": 0.16, "fov": 56.0}
PEACH = ("#FCEBDD", "#E0A578")
STUFF = ("floor", "wall", "ceiling")
CLASSES = {
    "floor": "#D9BE94", "wall": "#B4C6DA", "ceiling": "#E9E2CF", "sofa": "#E07A5F",
    "pillow": "#F2B843", "table": "#3FA796", "picture": "#5B7FCB",
    "window": "#8CCBE8", "curtain": "#9C78C2",
}  # fmt: skip
OBJECTS = (
    "#E4572E", "#2E86DE", "#17A589", "#8E44AD", "#F1A208", "#D6336C", "#5DADE2",
    "#7CB518", "#3D5A98", "#B5651D", "#F26CA7", "#6C5CE7", "#F7D038", "#00A8A8",
)  # fmt: skip
NOTHING = "#D7D7D7"


# --- what the pipeline does -----------------------------------------------------------


def recorded(module: object, name: str, calls: list) -> Callable:
    """Make module.name keep what it returns in `calls`, and return the original."""
    old = getattr(module, name)

    def wrapped(*args: Any, **more: Any) -> Any:  # noqa: ANN401 - whatever `old` takes
        calls.append(old(*args, **more))
        return calls[-1]

    setattr(module, name, wrapped)
    return old


def solve() -> None:
    """Run the pipeline of `src.panoptic_surface` and store its stages."""
    import torch  # noqa: PLC0415 - `draw` needs no GPU code

    from src.backbone.dejaview import DejaViewBackbone  # noqa: PLC0415
    from src.loaders import Views  # noqa: PLC0415
    from src.panoptic_surface import Settings, panoptic_surface  # noqa: PLC0415
    from src.segmentation import associate, surface_labels  # noqa: PLC0415
    from src.segmentation.linked import sam3_segmenter  # noqa: PLC0415

    views = Views.load(VIEWS)
    geometry = DejaViewBackbone(decode_views=8).predict(views)
    torch.cuda.empty_cache()
    segmenter = sam3_segmenter([Path("configs/prompts/nyu40.txt")])
    masks = segmenter.per_view.segment(views)
    del segmenter.per_view._model  # noqa: SLF001 - its memory is needed below
    torch.cuda.empty_cache()
    graphs, knots, costs, labels, opened = [], [], [], [], []
    recorded(associate, "covisible_graph", graphs)
    linked = segmenter.associator.associate(masks, geometry)
    for name, calls in (
        ("knots_of", knots),
        ("data_term", costs),
        ("decide", labels),
        ("touching", opened),
    ):
        recorded(surface_labels, name, calls)
    out = panoptic_surface(
        views.images, geometry, linked, Settings.load(), filter_visible=True
    )
    names, shape = sorted(set(linked.classes.values())), geometry.depth.shape
    of = knots[0].of
    low, votes = costs[0].min(1)
    votes[low >= 0] = len(names)
    raw, on_knots, before, band = (
        x[of].reshape(shape).cpu().numpy() for x in (votes, *labels[0], opened[0])
    )
    final = out.segmentation
    print(
        f"{len(knots[0].pixels)} knots of {of.numel()} pixels, {band.mean():.1%} solved"
        f" again; {graphs[0].sum() // 2} pairs of views; labelled: masks"
        f" {(linked.instance_ids >= 0).mean():.1%}, final"
        f" {(final.instance_ids >= 0).mean():.1%}; the filter keeps {out.keep.mean():.1%}"
    )
    classes = np.full(len(names) + len(linked.classes) + 1, len(names))
    for i, name in final.classes.items():
        classes[i] = names.index(name)
    found, group = (
        np.full(max(seg.classes) + 2, len(names)) for seg in (masks, linked)
    )
    for table, seg in ((found, masks), (group, linked)):
        for i, name in seg.classes.items():
            table[i] = names.index(name) if name in names else len(names)
    np.savez(
        STAGES,
        images=views.images, depth=geometry.depth, pose=geometry.cam_to_world,
        focal=geometry.intrinsics[:, 0, 0], points=out.points, normals=out.normals,
        keep=out.keep, graph=graphs[0].numpy(), names=names,
        mask_class=found[masks.instance_ids], linked=linked.instance_ids, linked_class=group[linked.instance_ids],
        vote_class=raw, knot_class=on_knots, knot_object=before, band=band,
        final_class=classes[final.instance_ids],
        final_object=np.maximum(final.instance_ids - len(names), -1),
    )  # fmt: skip


# --- pictures -------------------------------------------------------------------------


def rgb(colour: str) -> np.ndarray:
    """Read #rrggbb as three uint8."""
    return np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], np.uint8)


def class_colours(names: np.ndarray) -> np.ndarray:
    """Return a table (C + 1, 3) of the classes' colours, *nothing* last."""
    return np.stack([rgb(CLASSES.get(str(n), NOTHING)) for n in (*names, "")])


def object_picture(
    stages: dict, objects: np.ndarray, at: int | tuple | slice = slice(None)
) -> np.ndarray:
    """Colour objects by their candidate's number, floor and walls by their class."""
    kinds = class_colours(stages["names"])[stages["final_class"][at]]
    alive = np.unique(stages["final_object"])
    alive = [i for i in alive if i >= 0]
    others = [i for i in np.unique(stages["knot_object"]) if i >= 0 and i not in alive]
    table = np.tile(rgb(NOTHING), (max(*alive, *others) + 1, 1))
    for k, i in enumerate((*alive, *others)):
        table[i] = rgb(OBJECTS[k % len(OBJECTS)])
    own = objects[at]
    return np.where(own[..., None] >= 0, table[own], kinds)


def render() -> None:
    """Draw the full cloud by class and by object, and the filtered one as seen."""
    import torch  # noqa: PLC0415 - as in `solve`

    from src.analysis import render as r  # noqa: PLC0415

    r.MAX_RADIUS = 5
    with np.load(STAGES) as stored:
        stages = {name: stored[name] for name in stored.files if name != "linked"}
    pose, reach = stages["pose"].astype(np.float64), np.median(stages["depth"])
    up = -pose[:, :3, 1].mean(0)
    ahead, eye = pose[EYE["view"], :3, 2], pose[EYE["view"], :3, 3]
    back = eye - EYE["back"] * reach * ahead + EYE["up"] * reach * up
    aim = eye + reach * ahead - EYE["down"] * reach * up
    size = (1200, 1800)
    camera = r.Camera(
        r.look_at(back, aim, up), r.intrinsics(size[1], size[0], EYE["fov"]), size
    )
    points, normals = (
        torch.from_numpy(stages[k]).reshape(-1, 3).float()
        for k in ("points", "normals")
    )
    radii = 0.55 * stages["depth"] / stages["focal"][:, None, None]
    radii = torch.from_numpy(radii).flatten().float()
    ray = points - torch.from_numpy(back).float()
    lit = -(normals * ray).sum(1) / ray.norm(dim=1)
    keep = torch.from_numpy(stages["keep"]).flatten()
    out = {}
    for name, colour, shown, dark in (
        ("classes", class_colours(stages["names"])[stages["final_class"]], lit > 0, 0.72),
        ("objects", object_picture(stages, stages["final_object"]), lit > 0, 0.72),
        ("filtered", stages["images"], (lit > 0) & keep, 1.0),
    ):  # fmt: skip
        paint = torch.from_numpy(colour).reshape(-1, 3)[shown] / 255
        paint = paint * (dark + (1 - dark) * lit[shown, None])
        image = r.splat(points[shown], paint, radii[shown], camera)
        image = image.reshape(size[0] // 2, 2, size[1] // 2, 2, 3).mean((1, 3))
        out[name] = (255 * image.clip(0, 1)).round().astype(np.uint8)
    np.savez_compressed(CLOUDS, **out)


# --- the page -------------------------------------------------------------------------


class Canvas:
    """A page in printed inches, with the few shapes of ResDBA's figure."""

    def __init__(self) -> None:
        """Open an empty page."""
        self.figure = plt.figure(figsize=(WIDTH, HEIGHT))
        self.axis = self.figure.add_axes((0, 0, 1, 1))
        self.axis.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
        self.axis.axis("off")

    def box(
        self, x: float, y: float, w: float, h: float, colors: tuple[str, str],
        *, dashed: bool = False, z: float = 2, lw: float = LINE,
    ) -> None:  # fmt: skip
        """Draw a rounded box centered at (x, y)."""
        self.axis.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h, fc=colors[0], ec=colors[1], lw=lw,
                ls=(0, (3.5, 2)) if dashed else "-", zorder=z,
                boxstyle="round,pad=0,rounding_size=0.04",
            )
        )  # fmt: skip

    def text(
        self, x: float, y: float, text: str, size: float = SMALL, **style: object
    ) -> None:
        """Write centered text."""
        style = {
            "ha": "center",
            "va": "center",
            "zorder": 8,
            "linespacing": 1.0,
        } | style
        self.axis.text(x, y, text, fontsize=size, **style)

    def picture(
        self, image: np.ndarray, x: float, y: float, w: float, h: float,
        edge: str = "none", *, blocky: bool = False,
    ) -> None:  # fmt: skip
        """Fill a rounded frame of w by h, centered at (x, y), cropping what is over."""
        high, wide = image.shape[:2]
        if wide / high > w / h:
            cut = round((wide - high * w / h) / 2)
            image = image[:, cut : wide - cut]
        else:
            cut = round((high - wide * h / w) / 2)
            image = image[cut : high - cut]
        size = round(w * SHARP), round(h * SHARP)
        way = Image.Resampling.NEAREST if blocky else Image.Resampling.LANCZOS
        image = np.asarray(Image.fromarray(image).resize(size, way))
        ends = (x - w / 2, x + w / 2, y - h / 2, y + h / 2)
        shown = self.axis.imshow(image, extent=ends, zorder=4, interpolation="none")
        frame = FancyBboxPatch(
            (ends[0], ends[2]), w, h, fc="none", ec=edge, lw=0.6, zorder=5,
            boxstyle="round,pad=0,rounding_size=0.034",
        )  # fmt: skip
        self.axis.add_patch(frame)
        shown.set_clip_path(frame)

    def arrow(self, *points: tuple[float, float], dashed: bool = False) -> None:
        """Draw a polyline through the points that ends in an arrowhead."""
        tip, back = np.array(points[-1]), np.array(points[-2])
        base = tip - 0.05 * (tip - back) / np.linalg.norm(tip - back)
        self.axis.plot(
            *np.array([*points[:-1], base]).T, color=RAIL, lw=LINE, zorder=3,
            ls=(0, (3, 1.8)) if dashed else "-", solid_capstyle="butt",
        )  # fmt: skip
        self.axis.add_patch(
            FancyArrowPatch(
                base, tip, arrowstyle="-|>,head_length=2.6,head_width=1.3", lw=0.5,
                shrinkA=0, shrinkB=0, mutation_scale=1.5, fc=RAIL, ec=RAIL, zorder=3,
            )
        )  # fmt: skip

    def camera(self, x: float, y: float, size: float, turn: float) -> None:
        """Draw a small camera frustum seen at an angle, looking along `turn` (rad)."""
        base = np.array([[0.75, 0.45], [1.0, 0.1], [0.95, -0.5], [0.7, -0.15]])
        way = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        eye, face = np.array([x, y]), size * base @ way.T + (x, y)
        style = {"color": ACCENT, "lw": 0.6, "zorder": 7, "solid_joinstyle": "round"}
        self.axis.fill(*face.T, fc="#C9DBF5", zorder=6)
        self.axis.plot(*np.vstack([face, face[:1]]).T, **style)
        for corner in face:
            self.axis.plot(*np.stack([eye, corner]).T, **style)

    def frozen(self, x: float, y: float) -> None:
        """Mark a card whose upper right corner is (x, y) as a frozen network."""
        self.text(
            x - 0.065, y - 0.07, "\N{SNOWFLAKE}", 6.6, color=GRAY, family="DejaVu Sans"
        )

    def group(self, x0: float, x1: float, title: str) -> None:
        """Draw a dashed frame over the full height with its title above."""
        middle, colors = (x0 + x1) / 2, ("none", PLAIN[1])
        self.box(middle, 1.365, x1 - x0, 2.55, colors, dashed=True, z=1, lw=0.6)
        self.head(middle, title)

    def head(self, x: float, title: str) -> None:
        """Write a column's title."""
        self.text(x, TOP, title, HEAD, weight="bold", va="baseline")

    def option(self, x: float, y: float, w: float, text: str) -> None:
        """Draw the dashed tag of a step that is off by default."""
        lines = text.count("\n") + 1
        self.box(
            x,
            y,
            w,
            0.05 + 0.115 * lines,
            ("#FFFFFF", PLAIN[1]),
            dashed=True,
            z=6,
            lw=0.6,
        )
        self.text(x, y - 0.004, text, color=GRAY)


def draw_graph(
    page: Canvas, stages: dict, x: float, y: float, size: tuple[float, float]
) -> None:
    """Draw the cameras from above and the pairs of views that are compared."""
    center = stages["pose"][:, :3, 3][:, [0, 2]]
    center = (center - center.min(0)) / np.ptp(center, 0)
    place = (center - 0.5) * size + (x, y)
    pairs = place[np.argwhere(np.triu(stages["graph"]))]
    broken = np.pad(pairs, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan)
    page.axis.plot(*broken.reshape(-1, 2).T, color="#9DB7DE", lw=0.12, zorder=4)
    page.axis.scatter(*place.T, s=4.2, c=ACCENT, ec="white", lw=0.25, zorder=5)


def draw_votes(page: Canvas, x: float, y: float) -> None:
    """Draw three views voting on a point: two show a mask there, one does not."""
    t = np.linspace(-0.36, 0.36, 60)
    page.axis.plot(x + t, y + 0.27 - 0.45 * t**2, color=GREEN[1], lw=1.6, zorder=4)
    point = np.array([x, y + 0.27])
    for dx, turn, hit in ((-0.27, 1.0, True), (0.0, 1.57, True), (0.27, 2.14, False)):
        eye = np.array([x + dx, y - 0.2])
        page.axis.plot(
            *np.stack([eye, point]).T, color=ACCENT if hit else GRAY, lw=0.7,
            ls="-" if hit else (0, (2, 1.5)), zorder=5,
        )  # fmt: skip
        page.camera(*eye, 0.13, turn)
    page.axis.scatter(*point, s=13, c=CLASSES["sofa"], ec="white", lw=0.5, zorder=7)
    page.text(x - 0.28, y + 0.09, "$+$", 9, color=ACCENT)
    page.text(x + 0.29, y + 0.09, "$-a$", 9, color=GRAY)


def draw_links(
    page: Canvas, stages: dict, x: float, y: float, w: float, h: float
) -> None:
    """Draw the largest objects that two views share, tied between the views."""
    apart, (height, width) = w / 2 + 0.03, stages["linked"].shape[1:]
    masks = [stages["linked"][v] for v in LINKED]
    size = [np.bincount(m[m >= 0], minlength=stages["linked"].max() + 1) for m in masks]
    shared = np.minimum(*size).argsort(kind="stable")[::-1]
    names = {i: stages["names"][stages["linked_class"][LINKED[0]][masks[0] == i][0]]
             for i in shared if min(s[i] for s in size) > 0}  # fmt: skip
    things = [i for i, name in names.items() if name not in STUFF][:TIED]
    scale = max(w / width, h / height)
    ends = np.zeros((TIED, 2, 2))
    for s, (view, mask) in enumerate(zip(LINKED, masks, strict=True)):
        image, middle = (
            0.5 * stages["images"][view] + 0.5 * 255,
            x + (2 * s - 1) * apart,
        )
        for k, i in enumerate(things):
            image[mask == i] = rgb(OBJECTS[k])
            v, u = (np.median(a) for a in np.nonzero(mask == i))
            ends[k, s] = middle + scale * (u - width / 2), y - scale * (v - height / 2)
        page.picture(image.astype(np.uint8), middle, y, w, h, GREEN[1])
    for line in ends:
        page.axis.plot(*line.T, color=INK, lw=0.6, marker="o", ms=1.5, zorder=6)


def draw_potts(page: Canvas, stages: dict, x: float) -> None:
    """Draw the energy and what its two stages do to a gap in the votes."""
    page.text(x, 2.38, "Two-Stage\nConvex Potts", HEAD, weight="bold")
    page.text(x, 2.175, "Chambolle\N{EN DASH}Pock", color=GRAY)
    page.text(
        x, 1.99, r"$\min_{u \in \Delta}\ \sum_p\,\langle \psi_p, u_p\rangle$", 8.6
    )
    page.text(x, 1.785, r"$+\ \lambda \sum_{pq}\, g_{pq}\,\Vert u_p - u_q\Vert_1$", 8.6)
    table = class_colours(stages["names"])
    votes, knots, pixels = (
        table[stages[k][HEALED]] for k in ("vote_class", "knot_class", "final_class")
    )
    faded = (0.35 * knots + 0.65 * 255).astype(np.uint8)
    band = np.where(stages["band"][HEALED][..., None], rgb(ACCENT), faded)
    wide, high, aside = 0.46, 0.35, 0.285
    for y, *row in (
        (1.44, (votes, "raw votes"), (knots, "knots $1.5h$")),
        (0.7, (band, "border band"), (pixels, "per pixel")),
    ):
        for side, (image, caption) in zip((-aside, aside), row, strict=True):
            page.picture(image, x + side, y, wide, high, BLUE[1], blocky=True)
            page.text(x + side, y - high / 2 - 0.11, caption, va="baseline")
        page.arrow((x - aside + wide / 2, y), (x + aside - wide / 2, y))
    page.arrow(
        (x + aside - wide / 2, 1.33), (x, 1.33), (x, 1.02), (x - aside, 1.02),
        (x - aside, 0.7 + high / 2),
    )  # fmt: skip


def draw_joins(page: Canvas, stages: dict, x: float) -> None:
    """Draw two candidates of one table, the rule that joins them, and the result."""
    page.text(x, 2.38, "Object\nConsolidation", BOLD, weight="bold")
    for y, objects in ((1.95, "knot_object"), (1.36, "final_object")):
        image = object_picture(stages, stages[objects], JOINED)
        page.picture(image, x, y, 0.64, 0.44, PEACH[1], blocky=True)
    page.arrow((x, 1.73), (x, 1.58))
    page.text(x, 0.89, "join if\n$0.3\\,\\Delta$votes\n< border + $F$")
    page.text(x, 0.5, "keep \N{GREATER-THAN OR EQUAL TO} 500 px", color=GRAY)


def draw() -> None:
    """Lay the figure out and write PDF, SVG, WebP and the preview."""
    with np.load(STAGES) as stored:
        stages = {name: stored[name] for name in stored.files if name != "points"}
    with np.load(CLOUDS) as stored:
        clouds = {name: stored[name] for name in stored.files}
    page = Canvas()
    # Inputs
    page.head(0.35, "Input Views")
    for y, view in zip((2.32, 1.83, 1.34, 0.85), INPUTS, strict=True):
        page.picture(stages["images"][view], 0.35, y, 0.6, 0.45)
    page.text(0.35, 0.5, "$V$ views")
    page.text(0.35, 0.37, "(10\N{EN DASH}100)", color=GRAY)
    # Predictors
    page.group(0.79, 2.5, "Frozen Predictors")
    first, second, half = 1.26, 2.12, 0.42
    page.axis.plot((0.67, 0.72), (1.585, 1.585), color=RAIL, lw=LINE, zorder=3)
    for y in (2.28, 0.74):
        page.arrow((0.72, 1.585), (0.72, y), (first - half, y))
    page.box(first, 2.08, 2 * half, 0.94, PLAIN)
    page.frozen(first + half, 2.55)
    page.text(first, 2.33, "Feed-forward\nBackbone", BOLD, weight="bold")
    page.text(first, 2.065, "e.g. Déjà View,\nLoopMap", color=GRAY)
    page.option(first, 1.79, 0.74, "opt. --refine:\nEB-ResDBA")
    depth = stages["depth"][SEEN]
    ends = np.percentile(depth, (1, 99))
    page.picture(painted(depth, "viridis_r", *ends), second, 2.28, 0.62, 0.465)
    page.arrow((first + half, 2.28), (second - 0.31, 2.28))
    page.text(second, 1.97, r"Depth $D \to P$")
    page.arrow((first, 1.61), (first, 1.47))
    for x, turn in ((first - 0.13, 1.25), (first + 0.13, 1.7)):
        page.camera(x, 1.28, 0.17, turn)
    page.text(first, 1.18, "Cameras $K, T$")
    page.box(second, 1.36, 0.68, 0.66, PLAIN)
    page.text(second, 1.6, "View graph", BOLD, weight="bold")
    draw_graph(page, stages, second, 1.38, (0.54, 0.24))
    page.text(second, 1.13, "top-20 views", color=GRAY)
    page.arrow((second, 1.9), (second, 1.69), dashed=True)
    page.arrow((first + 0.31, 1.36), (second - 0.34, 1.36), dashed=True)
    page.box(first, 0.69, 2 * half, 0.72, PLAIN)
    page.frozen(first + half, 1.05)
    page.text(first, 0.94, "SAM 3", BOLD, weight="bold")
    page.text(first, 0.735, "cached text,\ngated decoder", color=GRAY)
    page.option(first, 0.45, 0.79, "opt. --keyframes")
    kinds = class_colours(stages["names"])[stages["mask_class"][SEEN]]
    masks = (0.35 * stages["images"][SEEN] + 0.65 * kinds).astype(np.uint8)
    page.picture(masks, second, 0.74, 0.62, 0.465)
    page.arrow((first + half, 0.74), (second - 0.31, 0.74))
    page.text(second, 0.43, r"Masks $\mathcal{M}_v$")
    # Surface panoptics
    page.group(2.58, 5.8, "Surface Panoptics v0.2")
    one, two, three = 3.095, 4.26, 5.36
    for x, w, colors in ((one, 0.95, GREEN), (two, 1.18, BLUE), (three, 0.8, PEACH)):
        page.box(x, 1.44, w, 2.22, colors)
    page.text(one, 2.38, "Linking &\nMulti-View Voting", SMALL, weight="bold")
    draw_votes(page, one, 1.85)
    page.text(one, 1.51, "votes on points $P$")
    page.arrow((one, 1.16), (one, 1.42))
    draw_links(page, stages, one, 0.965, 0.39, 0.34)
    page.text(one, 0.6, "greedy linking\nof masks")
    draw_potts(page, stages, two)
    draw_joins(page, stages, three)
    page.text(4.19, 0.205, "training-free  \N{MIDDLE DOT}  deterministic  \N{MIDDLE DOT}  every pixel kept", color=GRAY, style="italic")  # fmt: skip
    page.arrow((second + 0.31, 2.28), (one - 0.475, 2.28))
    page.arrow((second + 0.34, 1.36), (2.53, 1.36), (2.53, 1.06), (one - 0.475, 1.06))
    page.arrow((second + 0.31, 0.74), (one - 0.475, 0.74))
    for (a, u), (b, w) in pairwise(((one, 0.475), (two, 0.59), (three, 0.4))):
        page.arrow((a + u, 1.44), (b - w, 1.44))
    # Output
    last, wide, tall = 6.42, 0.98, 0.6
    page.head(last, "Panoptic 3D Output")
    for y, name, caption in (
        (2.25, "classes", "Semantic cloud"),
        (1.445, "objects", "Panoptic instances"),
        (0.64, "filtered", "opt. --filter-visible\n(clean cloud)"),
    ):
        optional = name == "filtered"
        page.picture(clouds[name], last, y, wide, tall)
        page.text(
            last,
            y - tall / 2 - 0.035,
            caption,
            va="top",
            color=GRAY if optional else INK,
        )
        page.arrow((three + 0.4, y), (last - wide / 2, y), dashed=optional)
    write(page)


def write(page: Canvas) -> None:
    """Write the page as PDF and SVG with JPEG pictures, WebP, and a PNG to look at."""
    mpl.rcParams["svg.hashsalt"] = OUT.name
    raw, fixed = RUNS / "raw.pdf", {"CreationDate": None}
    jpeg = (
        "<< /ColorImageDict << /QFactor 0.6 /HSamples [1 1 1 1] /VSamples [1 1 1 1]"
        " >> >> setdistillerparams"
    )
    page.figure.savefig(raw, metadata=fixed)
    subprocess.run(  # noqa: S603 - fixed arguments
        ["/usr/bin/gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
         "-dCompatibilityLevel=1.7", "-dOmitInfoDate=true", "-dOmitID=true",
         "-dOmitXMP=true", "-dAutoFilterColorImages=false",
         "-dColorImageFilter=/DCTEncode", "-dDownsampleColorImages=false",
         f"-sOutputFile={OUT.with_suffix('.pdf')}", "-c",
         jpeg, "-f", str(raw)],
        check=True,
    )  # fmt: skip
    text = io.StringIO()
    page.figure.savefig(text, format="svg", metadata={"Date": None})
    svg = re.sub(r"data:image/png;base64,([^\"]+)", smaller, text.getvalue())
    svg = re.sub(r' d="[^"]+"', shorter, svg)
    OUT.with_suffix(".svg").write_text(svg)
    preview = RUNS / f"{OUT.name}_preview.png"
    for picture in page.axis.images:
        picture.set_interpolation("lanczos")
    page.figure.savefig(preview, dpi=600, facecolor="white")
    with Image.open(preview) as image:
        small = image.convert("RGB").resize((2100, 885), Image.Resampling.LANCZOS)
    small.save(OUT.with_suffix(".webp"), quality=75, method=6)
    for kind in ("pdf", "svg", "webp"):
        path = OUT.with_suffix(f".{kind}")
        print(path, f"{path.stat().st_size / 1e3:.0f} KB")


def shorter(match: re.Match) -> str:
    """Round a path's coordinates to a hundredth of a point."""
    return re.sub(r"-?\d+\.\d+", lambda n: f"{float(n[0]):.2f}", match[0])


def smaller(match: re.Match) -> str:
    """Write an embedded PNG as JPEG of 200 dpi, or as a palette if its colours are few."""
    image = Image.open(io.BytesIO(base64.b64decode(match[1]))).convert("RGB")
    kind, more = "jpeg", {"quality": 70, "optimize": True}
    if image.getcolors(256):
        image, kind, more = image.quantize(256), "png", {"optimize": True}
    else:
        image = image.resize(
            [2 * side // 3 for side in image.size], Image.Resampling.LANCZOS
        )
    out = io.BytesIO()
    image.save(out, kind.upper(), **more)
    data = base64.b64encode(out.getvalue()).decode()
    return f"data:image/{kind};base64,{data}"


if __name__ == "__main__":
    {"solve": solve, "render": render, "draw": draw}[sys.argv[1]]()
