"""E102af: plot time and memory against the number of views.

`uv run python -m experiments.scripts.e102af_complexity_figure`
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("runs/e102af_complexity")
SERIES = {
    "matching": ("RoMa v2, one pass", "#2a78d6"),
    "stage 1": ("ResDBA Stage 1", "#eb6834"),
    "stage 2": ("ResDBA Stage 2", "#1baf7a"),
    "joint": ("joint solve", "#eda100"),
    "Déjà View": ("Déjà View", "#e87ba4"),
}


def main() -> None:
    """Draw both panels on log axes."""
    log = json.loads((OUT / "complexity.json").read_text())
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for key, (label, colour) in SERIES.items():
        rows = [
            (int(v), r[key]) for v, r in log.items() if r.get(key, {}).get("seconds")
        ]
        x = np.array([v for v, _ in rows], dtype=float)
        seconds = np.array([r["seconds"] for _, r in rows])
        gb = np.array([r["gb"] for _, r in rows])
        power = np.polyfit(np.log(x[x >= 10]), np.log(seconds[x >= 10]), 1)[0]
        left.plot(
            x,
            seconds,
            "o-",
            lw=2,
            ms=7,
            color=colour,
            label=f"{label}, views$^{{{power:.1f}}}$",
        )
        right.plot(x, gb, "o-", lw=2, ms=7, color=colour)
        lost = [
            int(v) for v, r in log.items() if key in r and r[key]["seconds"] is None
        ]
        if lost:
            right.plot(lost[0], 10.3, "x", ms=9, mew=2.5, color=colour, clip_on=False)
    left.set(
        xscale="log",
        yscale="log",
        ylim=(0.15, 700),
        ylabel="seconds, RTX 3080",
        title="Time",
    )
    left.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    right.axhline(10.3, color="#8a8880", lw=1, ls="--")
    right.set(
        ylabel="peak GPU memory, GB",
        title="Memory (x: out of memory; at 40 views all three solvers)",
        ylim=(0, 11),
    )
    for axis in (left, right):
        axis.set_xlabel("input views, living room")
        axis.set_xticks([5, 10, 20, 30, 40, 60, 80], [5, 10, 20, 30, 40, 60, 80])
        axis.minorticks_off()
        axis.grid(axis="y", color="#e8e6e1", lw=0.8)
        axis.title.set(ha="left", position=(0, 1))
    figure.savefig(OUT / "complexity.png", dpi=150)


if __name__ == "__main__":
    main()
