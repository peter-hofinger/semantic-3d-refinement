"""E128v2: the two slides, from the stored scores, timings and one refined scene.

`solve` refines `ai_005_005` with the frozen method from both backbones and stores view
13's points in that view's true camera, after the Sim(3) onto the truth. It also stores the
room's mirror image: the true points reflected across the back wall's plane and rendered
into the view. A mirror shows matches that image, at the same parallax as a real room
behind the wall. `draw` writes both slides as PNG and PDF.

`uv run python -m experiments.scripts.e128_slides solve|draw`
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RUNS = Path("runs/e128")
OUT = Path("experiments/figures")
EDGE = RUNS / "slide_edge_case.npz"
FIRST_REAL = RUNS / "e131a_val.json"  # E131a's scores of the first version
SCENE, VIEW, ROW = "ai_005_005", 13, 191  # the row halfway up the wall
WALL_END = 330  # px, right end of the wall's left part
WALL_X, WALL = -2.592, 0.02  # m: the back wall in world x, and its tolerance
BLUE, ORANGE, GRAY = "#0065BD", "#E37222", "#8C8C8C"
INK, LIGHT = "#1A1A1A", "#E3E3E3"
BACKBONES = {"dejaview_k16": "Déjà View", "loopmap768": "LoopMap"}
ERROR_MAP = LinearSegmentedColormap.from_list("error", [BLUE, "#FFFFFF", ORANGE])
LIMIT, JUMP = 2.0, 0.25  # m
EDGE_TITLE = "ResDBA moves LoopMap's misplaced wall back by 4.6 m"
EDGE_NOTE = (
    "Hypersim val scene ai_005_005, view 13 of 20. Chamfer distance over the scene: "
    "LoopMap 28.91 → 7.45 cm, Déjà View 4.44 → 3.99 cm. Distances are medians along the dashed row.\n"
    "The matches do not follow the reflection: on this wall they triangulate at 5.5 m, its mirror "
    "image lies at 7.3 m (medians). They are 23 cm off here, but 1.6 cm elsewhere in the room."
)
RESULT_TITLE = (
    "ResDBA now refines 20 views in 8.5 s instead of 58 s, and 100 views fit in memory"
)
RESULT_NOTE = (
    "Time: living room ai_010_007 on an RTX 3080 (10 GB), without Déjà View, nothing cached. "
    "Hypersim: 20 views; on the fresh scenes those whose unrefined error exceeds 50 cm are left out.\n"
    "Settings come from 20 other scenes. Digits after the split: number of scenes. Earlier ResDBA: 58 s variant on "
    "Hypersim; on ScanNet++ the midterm version (128 s) with Déjà View's intrinsics fixed."
)
FAILED_CM = 50.0  # fixed before the fresh scenes were read
COUNTS = (10, 20, 40, 60, 80, 100)
mpl.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 13,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


def solve() -> None:
    """Store view 13 of the scene before and after refinement, and its mirror image."""
    import torch  # noqa: PLC0415 - `draw` needs no GPU code

    from experiments.scripts import e128_upgrade as run  # noqa: PLC0415

    folder = next(f for f in run.scene_folders("val") if f.name.startswith(SCENE))
    scene = run.load(folder)
    truth = run.GroundTruth.load(folder / f"gt_{run.STEM}.npz")
    depth = truth.depth[VIEW].astype(np.float64)
    k = scene.true_k[VIEW].cpu().numpy()
    pose = scene.world[VIEW].astype(np.float64)
    arm = run.arms(run.CONFIG, ["v2"])["v2"]
    kept = {"image": (255 * scene.images[VIEW].cpu().numpy()).astype(np.uint8)}
    for name, (start, rig) in scene.starts.items():
        with torch.no_grad():
            refined = run.solved(scene, name, arm, true_k=False)
        for label, (cameras, d) in {"raw": (rig, start), "new": refined}.items():
            world = np.full((*scene.pixels.shape, 3), np.nan)
            world[scene.pixels] = run.aligned(scene, cameras, d)
            kept[f"{name}|{label}"] = (world[VIEW] - pose[:3, 3]) @ pose[:3, :3]
    v, u = np.indices(depth.shape)
    rays = np.stack((u, v, np.ones_like(u)), -1) @ np.linalg.inv(k).T
    kept["truth"] = np.where(depth[..., None] > 0, rays * depth[..., None], np.nan)
    wall, kept["mirrored"] = mirrored(folder, kept["truth"], pose, k)
    kept["wall"] = wall
    np.savez_compressed(EDGE, **kept)


def mirrored(
    folder: Path, truth: np.ndarray, pose: np.ndarray, k: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels of the back wall `x = WALL_X`, and the view of the room reflected in it."""
    from experiments.scripts.e128_upgrade import STEM, GroundTruth, Views  # noqa: PLC0415
    from src.evaluation.labeled import ground_truth_cloud  # noqa: PLC0415

    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    room = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    ).points
    world = truth @ pose[:3, :3].T + pose[:3, 3]
    wall = np.abs(world[..., 0] - WALL_X) < WALL
    room = room[np.abs(room[:, 0] - WALL_X) > WALL] * [-1, 1, 1] + [2 * WALL_X, 0, 0]
    seen = (room - pose[:3, 3]) @ pose[:3, :3]
    seen = seen[seen[:, 2] > 0]
    height, width = wall.shape
    u, v = np.rint((seen @ k.T)[:, :2] / seen[:, 2:]).astype(int).T
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    depth = np.full(wall.shape, np.inf)
    np.minimum.at(depth, (v[inside], u[inside]), seen[inside, 2])
    depth[~wall | np.isinf(depth)] = np.nan
    rows, cols = np.indices(depth.shape)
    rays = np.stack((cols, rows, np.ones_like(rows)), -1) @ np.linalg.inv(k).T
    return wall, rays * depth[..., None]


def bare(axis: plt.Axes, *, grid: str | None = None) -> None:
    """White axes with a baseline only."""
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRAY)
    axis.tick_params(length=0)
    axis.set_axisbelow(True)
    if grid:
        axis.grid(axis=grid, color=LIGHT, linewidth=0.8)


def save(figure: plt.Figure, name: str) -> None:
    """Write a slide as 300 DPI PNG and as PDF."""
    for kind in ("png", "pdf"):
        figure.savefig(OUT / f"{name}.{kind}", dpi=300, facecolor="white")
    plt.close(figure)


def scores(split: str, arm: str, name: str, metric: str) -> list[float]:
    """One metric of every scene of a split."""
    rows = [
        json.loads(p.read_text())
        for p in sorted((RUNS / "upgrade" / split).glob("*.json"))
    ]
    assert len(rows) == {"val": 11, "fresh": 27, "real-val": 20}[split]
    return [r[arm][name][metric] for r in rows]


def earlier(split: str, name: str) -> list[float]:
    """The 60 s method's Chamfer distances."""
    names = {p.stem for p in (RUNS / "upgrade" / split).glob("*.json")}
    rows = [json.loads(p.read_text()) for p in (RUNS / "chamfer").glob("*.json")]
    return [r[f"{name}|base"] for r in sorted(rows, key=scene) if scene(r) in names]


def scene(row: dict) -> str:
    """Name of the scene a stored row belongs to."""
    return row["scene"]


def draw_edge_case() -> None:
    """Slide 1: one view's depth errors, and the room from above along one image row."""
    data = np.load(EDGE)
    true = data["truth"][..., 2]
    figure = plt.figure(figsize=(16, 9))
    grid = figure.add_gridspec(
        1, 6, wspace=0.05, left=0.03, right=0.985, top=0.87, bottom=0.62
    )
    panels = [("Input", data["image"]), ("True depth", true)]
    for name, label in BACKBONES.items():
        for state, text in (("raw", "before"), ("new", "after")):
            panels.append((f"{label}, {text}", data[f"{name}|{state}"][..., 2] - true))
    for at, (title, shown) in enumerate(panels):
        axis = figure.add_subplot(grid[0, at])
        axis.set(xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
        style = {"cmap": ERROR_MAP, "vmin": -LIMIT, "vmax": LIMIT}
        if at == 1:
            style = {"cmap": "Greys", "vmin": 0, "vmax": 8}
        picture = axis.imshow(shown, **({} if at == 0 else style))
        axis.axhline(ROW, color="white" if at == 0 else INK, linestyle="--", lw=1.4)
        axis.set_title(title, fontsize=16)
        if at > 1:
            off = 100 * np.nanmedian(np.abs(shown[data["wall"]]))
            axis.set_xlabel(f"back wall {off:.0f} cm off", fontsize=15)
        if at in {1, 5}:
            place = (0.2, 0.6, 0.09, 0.012) if at == 1 else (0.56, 0.575, 0.2, 0.012)
            color_bar(figure, picture, place, "Depth (m)" if at == 1 else "Error (m)")
    draw_slice(figure.add_axes((0.06, 0.12, 0.925, 0.36)), data)
    figure.text(0.03, 0.935, EDGE_TITLE, fontsize=25, fontweight="bold", color=BLUE)
    figure.text(0.03, 0.02, EDGE_NOTE, fontsize=12, color=GRAY)
    save(figure, "e128_slide1_edge_cases")


def color_bar(
    figure: plt.Figure,
    picture: mpl.image.AxesImage,
    place: tuple[float, float, float, float],
    text: str,
) -> None:
    """Draw a thin horizontal scale with its unit beside it."""
    bar = figure.colorbar(picture, cax=figure.add_axes(place), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks(np.linspace(picture.norm.vmin, picture.norm.vmax, 5))
    bar.ax.tick_params(length=0, labelsize=12)
    left, low, width, height = place
    figure.text(left + width + 0.012, low + height / 2, text, va="center", fontsize=13)


def draw_slice(axis: plt.Axes, data: np.lib.npyio.NpzFile) -> None:
    """Show the dashed row from above: truth, mirror image, and both backbones."""

    def line(key: str, **style: object) -> None:
        x, _, z = broken(data[key][ROW]).T
        axis.plot(z, -x, **style)

    line("mirrored", color=GRAY, lw=3.5, label="Mirror image of the room")
    line("truth", color=INK, lw=4.5, label="Truth")
    for (name, label), color in zip(BACKBONES.items(), (BLUE, ORANGE), strict=True):
        line(
            f"{name}|raw", color=color, lw=2, ls=(0, (3, 1.5)), label=f"{label}, before"
        )
        line(f"{name}|new", color=color, lw=2.6, label=f"{label}, after")
    axis.set_aspect("equal")
    axis.set(xlim=(1, 13), ylim=(-1.55, 1.05), yticks=(-1, 0, 1), xticks=range(1, 14))
    axis.set_xlabel("Distance from the camera (m)")
    axis.set_ylabel("Sideways (m)")
    axis.legend(
        frameon=False, ncols=6, loc="lower left", bbox_to_anchor=(0, 1), fontsize=14,
        borderaxespad=0.2, columnspacing=1.6, handlelength=1.8,
    )  # fmt: skip
    strip = data["wall"][ROW] & (np.arange(data["wall"].shape[1]) < WALL_END)
    for key, text, side, color in (
        ("loopmap768|raw", "LoopMap before", -0.2, ORANGE),
        ("loopmap768|new", "LoopMap after", 0.9, ORANGE),
        ("mirrored", "Mirror image", -0.15, GRAY),
    ):
        z = data[key][ROW][strip, 2]
        z = float(np.nanmax(z) if key == "mirrored" else np.nanmedian(z))
        axis.text(
            z + side, -0.25, f"{text}\n{z:.1f} m", color=color, fontsize=16,
            fontweight="bold", ha="left" if side > 0 else "right", va="center",
        )  # fmt: skip
    z = float(np.nanmedian(data["truth"][ROW][strip, 2]))
    axis.text(
        z - 0.15,
        0.1,
        f"True wall\n{z:.1f} m",
        fontsize=16,
        fontweight="bold",
        ha="right",
        va="center",
    )
    bare(axis, grid="x")


def broken(points: np.ndarray) -> np.ndarray:
    """Interrupt the `(N, 3)` row at depth jumps, which no surface connects."""
    points = points.copy()
    jump = np.abs(np.diff(points[:, 2])) > JUMP
    points[1:][jump] = np.nan
    return points


def panel_scaling(axis: plt.Axes) -> None:
    """Time of both methods over the number of views."""
    new, old, start = (
        json.loads((RUNS / "bench" / f"{arm}.json").read_text())
        for arm in ("release_774fa91", "base_ai_010_007", "v2_ai_010_007")
    )
    for runs, counts, color in ((old, (10, 20), BLUE), (new, COUNTS, ORANGE)):
        time = [runs[str(n)]["ResDBA s"] for n in counts]
        axis.plot(counts, time, "o-", color=color, lw=2.6, ms=7)
    for runs, n, place in (
        (old, 20, (24, 63)),
        (new, 20, (33, 12)),
        (new, 100, (60, 24)),
    ):
        row = runs[str(n)]
        before = start[str(n)]["chamfer cm"]["backbone"]  # with one shared camera
        after = row["chamfer cm"]["refined"]
        text = (
            f"{n} views: {row['ResDBA s']:.1f} s, {max(row['peak GB'].values()):.1f} GB\n"
            f"{before:.2f} → {after:.2f} cm, AUC@3° {row['pose AUC@3']['refined']:.2f}"
        )
        if runs is old:
            text += "\nout of memory from 30 views"
        axis.text(*place, text, fontsize=11, va="top", linespacing=1.25)
    axis.set(xlim=(0, 118), ylim=(0, 66), xticks=COUNTS, yticks=(0, 20, 40, 60))
    axis.set_xlabel("Input views")
    axis.set_title("ResDBA time (s)", loc="left", fontsize=14)
    bare(axis, grid="y")


def bars(
    axis: plt.Axes,
    groups: list[tuple[str, list[float]]],
    marks: list | None = None,
    digits: int = 2,
) -> None:
    """Grouped bars in the fixed order of the three states, each with its value."""
    for g, (_, values) in enumerate(groups):
        for s, (value, color) in enumerate(
            zip(values, (GRAY, BLUE, ORANGE), strict=True)
        ):
            x = 3.7 * g + s
            axis.bar(x, value, 0.94, color=color)
            axis.annotate(
                f"{value:.{digits}f}",
                (x, value),
                (0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=11,
            )
            if marks:
                axis.plot((x - 0.47, x + 0.47), [marks[g][s]] * 2, color="white", lw=2)
                axis.annotate(
                    f"{marks[g][s]:.2f}",
                    (x, marks[g][s]),
                    (0, -4),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=10,
                    color="white",
                )
    axis.set_xticks([3.7 * g + 1 for g in range(len(groups))], [g[0] for g in groups])
    axis.set_yticks([])
    axis.margins(y=0.09)
    bare(axis)


def draw_results() -> None:
    """Slide 2: time over views, Hypersim and ScanNet++ against both baselines."""
    figure = plt.figure(figsize=(14, 5))
    grid = figure.add_gridspec(
        1,
        4,
        width_ratios=(1.25, 1.6, 0.45, 0.45),
        wspace=0.14,
        left=0.035,
        right=0.99,
        top=0.73,
        bottom=0.2,
    )
    panel_scaling(figure.add_subplot(grid[0]))
    axis = figure.add_subplot(grid[1])
    groups, marks = [], []
    for split in ("val", "fresh"):
        for name, label in BACKBONES.items():
            rows = [
                scores(split, "raw", name, "cm"),
                earlier(split, name),
                scores(split, "v2", name, "cm"),
            ]
            assert len({len(r) for r in rows}) == 1
            if split == "fresh":
                kept = [k for k, raw in enumerate(rows[0]) if raw < FAILED_CM]
                rows = [[r[k] for k in kept] for r in rows]
            count = f"{split}, {len(rows[0])}"
            groups.append((f"{label}\n{count}", [statistics.mean(r) for r in rows]))
            marks.append([statistics.median(r) for r in rows])
    bars(axis, groups, marks)
    axis.set_title(
        "Hypersim: Chamfer (cm), mean; white line: median",
        loc="left",
        fontsize=14,
    )
    first = json.loads(FIRST_REAL.read_text())["scenes"].values()
    for at, (metric, ours, title, digits) in enumerate(
        (
            ("chamfer_cm", "cm", "", 2),
            ("pose_auc_3", "pose_auc_3", "pose AUC@3°", 2),
        )
    ):
        axis = figure.add_subplot(grid[2 + at])
        values = [
            statistics.mean(r[k][metric] for r in first)
            for k in ("Deja View", "ResDBA")
        ]
        bars(
            axis,
            [
                (
                    "Déjà View\nval, 20",
                    [
                        *values,
                        statistics.mean(scores("real-val", "v2", "dejaview_k16", ours)),
                    ],
                )
            ],
            digits=digits,
        )
        axis.set_title("ScanNet++ (cm)" if at == 0 else title, loc="left", fontsize=14)
    for x, (label, color) in zip(
        (0.4, 0.55, 0.68),
        (("No refinement", GRAY), ("Earlier ResDBA", BLUE), ("New ResDBA", ORANGE)),
        strict=True,
    ):
        figure.text(x, 0.855, "■", color=color, fontsize=15)
        figure.text(x + 0.016, 0.858, label, fontsize=13)
    figure.text(0.035, 0.93, RESULT_TITLE, fontsize=20, fontweight="bold", color=BLUE)
    figure.text(0.035, 0.025, RESULT_NOTE, fontsize=9.5, color=GRAY)
    save(figure, "e128_slide2_linear_resdba")


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        solve()
    elif sys.argv[1] == "edge":
        draw_edge_case()
    else:
        draw_results()
