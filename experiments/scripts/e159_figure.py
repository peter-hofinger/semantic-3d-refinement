"""E159's figure: what surface labels v0.2 cost from 10 to 100 views, and per quality.

`uv run python -m experiments.scripts.e159_figure` draws
`experiments/figures/e159_v02_scaling_pareto.webp` from what `e159_bench` and
`e159_scores` stored. Left: seconds and peak memory against views (median of the runs,
living room ai_010_007, Hypersim dev). Right: scores against seconds on ScanNet++ dev
(5 rooms, Déjà View), the only dev split PanSt3R v2 was run on.
"""

import json
from pathlib import Path
from statistics import mean, median

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.scripts import e152n_table1 as t1

OUT = Path("runs/e159")
FIGURE = Path("experiments/figures/e159_v02_scaling_pareto.webp")
COUNTS = 10, 20, 40, 60, 80, 100
BUDGETS = 6, 8, 10, 14
STAGES = "backbone", "sam3", "link", "label"
CARD = 10.35  # GB, what the RTX 3080 can give one process
OLD, NEW, OTHER = "#8a8a8a", "#257de0", "#f2a600"
INK, SOFT, RULE = "#191919", "#555555", "#dddddd"
mpl.rcParams |= {
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": RULE,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": RULE,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.titleweight": "bold",
}  # fmt: skip


def scaling(tag: str) -> dict[int, tuple[float, float, float]]:
    """Per view count: all seconds, those of linking and labels, and peak GB."""
    out = {}
    for count in COUNTS:
        runs = json.loads((OUT / tag / "scale" / f"{count}.json").read_text())["runs"]
        if any("out of memory" in run for run in runs):
            break
        rows = [
            (
                sum(run["seconds"][s] for s in STAGES),
                run["seconds"]["link"] + run["seconds"]["label"],
                max(run["peak GB"].values()),
            )
            for run in runs
        ]
        out[count] = tuple(median(x) for x in zip(*rows, strict=True))
    return out


def dev_scores(folder: str) -> tuple[float, float]:
    """PQ things and class-agnostic PQ, means over the ScanNet++ dev rooms."""
    scenes = t1.scenes_of(t1.dataset("scannetpp"), "dev")
    rooms = []
    for scene in scenes:
        paths = (OUT / folder / "labels").glob(f"{scene}__Déjà View__*.json")
        runs = [json.loads(p.read_text()) for p in paths]
        rooms.append([mean(r[k] for r in runs) for k in ("pq_th", "pq_agnostic")])
    return tuple(np.mean(rooms, 0))


def panst3r() -> tuple[float, tuple[float, float]]:
    """PanSt3R v2's median seconds and its two scores on the same rooms."""
    data = t1.dataset("scannetpp")
    cache, scenes = data.panst3r["5 panst3r"][0], t1.scenes_of(data, "dev")
    seconds = [
        json.loads(str(np.load(cache / f"{s}.npz")["meta"]))["seconds"] for s in scenes
    ]
    stored = Path("runs/e158/scores/PanSt3R v2")
    rows = [json.loads((stored / f"{s}.json").read_text()) for s in scenes]
    means = (mean(r[k] for r in rows) for k in ("pq_th", "pq_agnostic"))
    return median(seconds), tuple(means)


def name(
    ax: plt.Axes, text: str, at: tuple[float, float], shift: tuple[float, float],
    side: str = "center", *, quiet: bool = False,
) -> None:  # fmt: skip
    """Write a label beside a mark, `shift` in points."""
    style = {"color": SOFT} if quiet else {"color": INK, "weight": "bold"}
    ax.annotate(text, at, shift, textcoords="offset points", ha=side, **style)


def draw_scaling(time: plt.Axes, memory: plt.Axes) -> None:
    """Seconds and gigabytes against views, v0.1 until it runs out of memory."""
    old, new = scaling("v01"), scaling("v02")
    last = max(old)
    stop = COUNTS[COUNTS.index(last) + 1]
    for rows, color in ((old, OLD), (new, NEW)):
        whole, part, peak = zip(*rows.values(), strict=True)
        time.plot(list(rows), whole, "o-", color=color, ms=5)
        time.plot(list(rows), part, "o", ls=(0, (3, 1.5)), color=color, ms=3.5, lw=1.3)
        memory.plot(list(rows), peak, "o-", color=color, ms=5)
    name(time, "v0.1", (last, old[last][0]), (0, 8))
    name(time, "v0.2", (80, new[80][0]), (-6, 6), "right")
    name(
        time,
        "linking and labels alone",
        (100, new[100][1]),
        (0, 7),
        "right",
        quiet=True,
    )
    memory.plot([last, stop], [old[last][2], CARD], color=OLD, ls=(0, (1, 1.5)), lw=1.3)
    memory.axhline(CARD, color=SOFT, lw=1)
    memory.plot(stop, CARD, "X", ms=9, color=OLD)
    name(memory, "v0.1: out of memory", (stop, CARD), (8, -12), "left")
    name(memory, "what the card has", (104, CARD), (0, 4), "right", quiet=True)
    name(memory, "v0.2", (80, new[80][2]), (0, -15))
    time.set(title="Seconds, images to labels", ylim=(0, 88))
    memory.set(title="Peak GPU memory (GB)", xlabel="views", ylim=(0, 12))
    for ax in (time, memory):
        ax.set(xticks=COUNTS, xlim=(5, 104))


def draw_quality(things: plt.Axes, objects: plt.Axes) -> None:
    """Scores against seconds of one 20-view room."""
    old, new = (
        json.loads((OUT / tag / "sam3" / "scannetpp.json").read_text())
        for tag in ("v01", "v02")
    )
    keys = [f"k{b}" for b in BUDGETS]
    spent = [
        sum(new[k]["seconds"].get(s, 0) for s in (*STAGES, "keyframes"))
        for k in (*keys, "warm")
    ]
    scores = [dev_scores(f"v02{k}") for k in keys] + [dev_scores("v02")]
    before = sum(old["warm"]["seconds"][s] for s in STAGES), dev_scores("v01")
    rival = panst3r()
    for k, ax in enumerate((things, objects)):
        y = [s[k] for s in scores]
        ax.plot(spent, y, color=NEW, lw=1.3)
        ax.plot(spent[:-1], y[:-1], "o", color=NEW, mfc="white", ms=6, mew=1.6)
        ax.plot(spent[-1], y[-1], "o", color=NEW, ms=9)
        ax.plot(before[0], before[1][k], "o", color=OLD, ms=9)
        ax.plot(rival[0], rival[1][k], "D", color=OTHER, ms=8)
        for count, x, value in zip(BUDGETS, spent, y, strict=False):
            side = ("right", -7) if count == BUDGETS[0] else ("left", 7)
            text = f"SAM 3 on {count} views" if count == BUDGETS[-1] else str(count)
            name(ax, text, (x, value), (side[1], -4), side[0], quiet=True)
        name(ax, "v0.2", (spent[-1], y[-1]), (0, 9))
        name(ax, "v0.1", (before[0], before[1][k]), (0, 9))
        name(ax, "PanSt3R v2", (rival[0], rival[1][k]), (0, 9 if k == 0 else -17))
        ax.set(xlim=(4, 48), xticks=(10, 20, 30, 40))
        ax.margins(y=0.2)
    things.set(title="PQ of things")
    objects.set(title="Class-agnostic PQ", xlabel="seconds, 20 photos to labels")


def main() -> None:
    """Draw and save."""
    page, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), dpi=280)
    draw_scaling(axes[0, 0], axes[1, 0])
    draw_quality(axes[0, 1], axes[1, 1])
    page.tight_layout(h_pad=1.4, w_pad=2.4, rect=(0, 0, 1, 0.955))
    for ax, text in (
        (axes[0, 0], "One living room, 10 to 100 photos"),
        (axes[0, 1], "ScanNet++ dev, mean of 5 rooms"),
    ):
        page.text(ax.get_position().x0, 0.965, text, color=SOFT)
    page.canvas.draw()
    image = Image.fromarray(np.asarray(page.canvas.buffer_rgba())[..., :3])
    image.save(FIGURE, quality=90, method=6)
    print(FIGURE, image.size, f"{FIGURE.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
