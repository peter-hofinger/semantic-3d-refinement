"""E128: the figures of the report, from the stored scores and timings.

`solve` refines the bedroom (Deja View) with both methods and stores every pixel's distance
to the ground truth; `draw` writes `experiments/figures/e128_{errors,tradeoff}.png`.

`uv run python -m experiments.scripts.e128_figures solve|draw`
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

from experiments.scripts.e128_common import folders

RUNS = Path("runs/e128")
OUT = Path("experiments/figures")
ERRORS = RUNS / "bedroom_errors.npz"
SCENE, NAME = "ai_006_007_cam_00", "dejaview_k16"
VIEWS = (18, 0, 12, 6)
LABELS = {
    "backbone": "No refinement",
    "base": "60 s method",
    "fine_32": "New method",
}
COLORS = {"backbone": "#c2c2c2", "base": "#257de0", "fine_32": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
LIMIT_CM = 5.0
FAILED_CM = 50.0  # fixed before the fresh scenes were read
TIMES = {"base": "base", "fine_32": "fine_32_ai_010_007"}  # files of e128_bench
COUNTS = (10, 20, 30, 40, 60, 80, 100)


def solve() -> None:
    """Refine the bedroom with both methods and store the errors, (V, H, W) in cm."""
    import torch  # noqa: PLC0415 - `draw` needs no GPU code

    from experiments.scripts import e128_accuracy as run  # noqa: PLC0415
    from experiments.scripts import e128_common as common  # noqa: PLC0415
    from src.evaluation.labeled import (  # noqa: PLC0415
        align_output,
        ground_truth_cloud,
        nearest_distances,
    )
    from src.refinement.cameras import Cameras, lift  # noqa: PLC0415

    folder = next(f for f in common.folders("dev") if f.name == SCENE)
    case = common.load_case(folder)
    views = common.Views.load(folder / f"{common.STEM}.npz")
    truth = common.GroundTruth.load(folder / f"gt_{common.STEM}.npz")
    cloud = ground_truth_cloud(
        truth.depth,
        truth.instance_ids,
        truth.classes,
        views.intrinsics,
        views.cam_to_world,
    )
    errors = {"images": views.images}

    def keep(name: str, cameras: common.Cameras, depth: torch.Tensor) -> None:
        backbone, label = name.split("|")
        if backbone != NAME:
            return
        rig = Cameras(cameras.k.float(), cameras.world_to_cam.float())
        points = lift(depth.float(), rig).double().cpu().numpy()
        found = nearest_distances(cloud.points, align_output(cloud, points)[0])
        errors[label] = np.full(cloud.pixels.shape, np.nan, np.float32)
        errors[label][cloud.pixels] = 100 * found

    keep(f"{NAME}|backbone", case.raw[NAME], case.geometry[NAME][0])
    run.score(case, run.arms(run.CONFIG, ["base", "fine_32"]), keep)
    np.savez_compressed(ERRORS, **errors)


def draw_errors() -> None:
    """Bedroom: the images above each method's distance to the ground truth."""
    data = np.load(ERRORS)
    rows = ["images", *LABELS]
    figure, axes = plt.subplots(
        len(rows), len(VIEWS), figsize=(12, 8.2), layout="constrained"
    )
    for row, key in zip(axes, rows, strict=True):
        for axis, view in zip(row, VIEWS, strict=True):
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set_visible(False)
            if key == "images":
                axis.imshow(data[key][view])
                axis.set_title(f"View {view}", color=INK, fontsize=12)
            else:
                shown = axis.imshow(data[key][view], cmap=BLUES, vmin=0, vmax=LIMIT_CM)
        text = "Input"
        if key != "images":
            text = f"{LABELS[key]}\nmean {np.nanmean(data[key]):.2f} cm"
        row[0].set_ylabel(text, color=INK, fontsize=12)
    bar = figure.colorbar(shown, ax=axes[1:], shrink=0.6, extend="max")
    bar.set_label("Distance to the ground truth (cm)", color=INK, fontsize=12)
    bar.outline.set_visible(False)
    figure.savefig(OUT / "e128_errors.png", dpi=110)


def plain(axis: plt.Axes, title: str) -> None:
    """Recessive axes with a title on the left."""
    axis.set_title(title, loc="left", color=INK, fontsize=12)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#c2c2c2")
    axis.tick_params(colors=MUTED, length=0)
    axis.set_axisbelow(True)


def draw_bars(axis: plt.Axes, split: str) -> None:
    """Mean Chamfer distance of a split, without the scenes where the backbone fails."""
    names = {f.name for f in folders(split)}
    every = [
        json.loads(p.read_text()) for p in sorted((RUNS / "chamfer").glob("*.json"))
    ]
    every = [r for r in every if r["scene"] in names]
    assert len(every) == len(names), len(every)
    for group, backbone in enumerate((NAME, "loopmap768")):
        rows = [r for r in every if r[f"{backbone}|backbone"] < FAILED_CM]
        for at, arm in enumerate(LABELS):
            value = statistics.mean(r[f"{backbone}|{arm}"] for r in rows)
            y = 3.6 * group + at
            axis.barh(y, value, 0.92, color=COLORS[arm])
            axis.annotate(
                f"{value:.2f}",
                (value, y),
                (5, 0),
                textcoords="offset points",
                va="center",
            )
            axis.annotate(
                LABELS[arm], (0, y), (-8, 0), textcoords="offset points", va="center",
                ha="right", color=MUTED,
            )  # fmt: skip
        title = f"{('Déjà View', 'LoopMap')[group]}, {len(rows)} scenes"
        axis.annotate(title, (0, 3.6 * group - 0.72), color=INK, va="center")
    plain(axis, f"Mean Chamfer distance, {split} (cm)")
    axis.set(ylim=(6.3, -1.1), yticks=[], xlim=(0, 7), xticks=[])


def draw_tradeoff() -> None:
    """Cold seconds against the number of views, and the error on unseen scenes."""
    figure, (time, val, fresh) = plt.subplots(
        1, 3, figsize=(15, 4.4), layout="constrained", width_ratios=(1.5, 1, 1)
    )
    for arm, name in TIMES.items():
        log = json.loads((RUNS / f"bench/{name}.json").read_text())
        done = [n for n in log if n.isdigit() and "ResDBA s" in log[n]]
        x = [int(n) for n in done]
        seconds = [log[n]["ResDBA s"] for n in done]
        time.plot(x, seconds, color=COLORS[arm], lw=2, marker="o", ms=8)
        for n, s in zip(x, seconds, strict=True):
            time.annotate(
                f"{s:.1f}",
                (n, s),
                (-4, 8),
                textcoords="offset points",
                ha="right",
            )
        full = x[-1] == max(COUNTS)
        time.annotate(
            LABELS[arm] + ("" if full else ", out of memory\nfrom 30 views"),
            (x[-1], seconds[-1]),
            (0, -60) if full else (12, -4),
            textcoords="offset points",
            ha="right" if full else "left",
            color=INK,
        )
    plain(time, "Refinement time, living room (s)")
    time.grid(axis="y", color=GRID, lw=0.8)
    time.set(xlim=(-2, 106), ylim=(0, 68), xticks=COUNTS)
    time.set_xlabel("Views", color=MUTED)

    draw_bars(val, "val")
    draw_bars(fresh, "fresh")
    figure.savefig(OUT / "e128_tradeoff.png", dpi=130)


def main() -> None:
    """Run one step."""
    plt.rcParams.update({"font.size": 11})
    if sys.argv[1] == "solve":
        solve()
    else:
        draw_errors()
        draw_tradeoff()


if __name__ == "__main__":
    main()
