"""E102af: the report's charts, drawn from the runs' JSON files.

`uv run python -m experiments.scripts.e102af_figures`
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS, OUT = Path("runs"), Path("runs/e102af_report")
BLUE, ORANGE, GREEN, YELLOW, PINK = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
)
INK, MUTED, GRID = "#1f1f1d", "#75736c", "#e8e6df"


def read(path: str) -> dict:
    """One run's JSON."""
    return json.loads((RUNS / path).read_text())


def saved(figure: plt.Figure, name: str) -> None:
    """Write a figure and close it."""
    figure.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(figure)


def latency() -> None:
    """Stacked seconds of ResDBA and its fast variants on the living room."""
    old, new = read("e102ad_end_to_end_timing/timing.json"), read("e102af_timing.json")
    s, t = old["seconds"], new["seconds"]
    row = next(
        r
        for r in read("e102af_final/dev3.json")["dejaview_k16"]
        if r["scene"].startswith("ai_010_007")
    )
    start = t["Déjà View"] + t["pinhole cameras"] + t["covisible pairs"]
    prior = t["DepthPro"] + t["DepthPro snap"]
    steps = (
        "Déjà View and cameras",
        "RoMa v2 matching",
        "solve",
        "DepthPro and edge snap",
        "own edge snap",
    )
    rows = {
        "ResDBA": (
            s["Déjà View: second forward"] + s["pinhole fit"] + s["covisible pairs"],
            s["RoMa v2: matching"],
            s["Stage 1: sparse BA"] + s["Stage 2: dense residual"],
            s["DepthPro: prior"] + s["Stage 3: edge snap"],
            0.0,
            old["chamfer_cm"]["resdba"],
        )
    }
    for size in (800, 512):
        shared = (start, row[f"{size}: matching, s"], row[f"{size}: solve, s"])
        rows[f"rethought, {size} px, DepthPro"] = (
            *shared,
            prior,
            0.0,
            row[f"{size}: + DepthPro snap"],
        )
        rows[f"rethought, {size} px, own snap"] = (
            *shared,
            0.0,
            row[f"{size}: own snap, s"],
            row[f"{size}: + own snap"],
        )
    figure, axis = plt.subplots(figsize=(9.5, 4), layout="constrained")
    at, left = range(len(rows)), np.zeros(len(rows))
    table = np.array(list(rows.values()))
    for x, label, colour in zip(
        table.T, steps, (PINK, BLUE, ORANGE, GREEN, YELLOW), strict=False
    ):
        axis.barh(
            at,
            x,
            left=left,
            color=colour,
            height=0.55,
            label=label,
            edgecolor="white",
            lw=1.5,
        )
        left += x
    for y, (total, cm) in enumerate(zip(left, table[:, 5], strict=True)):
        axis.text(total + 3, y, f"{total:.0f} s, {cm:.2f} cm", va="center", color=INK)
    axis.set_yticks(at, list(rows))
    axis.invert_yaxis()
    axis.set(
        xlim=(0, 235),
        xlabel="seconds, 20 views of the living room, RTX 3080, weights loaded, sum of timed stages",
    )
    axis.set_title(
        f"End-to-end time and Chamfer distance (Déjà View alone: 1.7 s, {row['backbone']:.2f} cm)",
        loc="left",
        fontsize=11,
    )
    axis.legend(frameon=False, fontsize=9, loc="lower right")
    saved(figure, "latency")


def orders() -> None:
    """Dev Chamfer of every stage order, sorted by the mean of the backbones."""
    log = read("e102ae_rethink/order.json")
    names = {k.removeprefix("order "): k for k in log}
    mean = {
        n: [np.mean([r[1] for r in log[k] if r[0] == b]) for b in ("DV", "LM")]
        for n, k in names.items()
    }
    listed = sorted(mean, key=lambda n: float(np.sum(mean[n])))
    figure, axis = plt.subplots(figsize=(8, 5.2), layout="constrained")
    for which, (label, colour) in enumerate(
        (("Déjà View", BLUE), ("LoopMap, 504 px", ORANGE))
    ):
        x = [mean[n][which] for n in listed]
        axis.plot(x, range(len(listed)), "o", ms=8, color=colour, label=label)
    axis.set_yticks(range(len(listed)), [" → ".join(n) for n in listed])
    axis.invert_yaxis()
    axis.set(xlabel="Chamfer distance, cm, mean of 3 dev scenes")
    axis.set_title(
        "Stage orders: 1 cameras, 2 depth, 3 edge snap, J cameras and depth together",
        loc="left",
        fontsize=11,
    )
    axis.grid(axis="both", color=GRID)
    axis.legend(frameon=False, loc="center right")
    saved(figure, "orders")


def oracles() -> None:
    """What perfect parts would buy on the calibration scenes."""
    figure, axes = plt.subplots(
        1, 2, figsize=(12.5, 3.4), layout="constrained", sharex=True
    )
    where, exact, focal = (
        read("e102af_where.json"),
        read("e102af_oracle.json"),
        read("e102af_selfcal.json"),
    )
    for axis, (key, title) in zip(
        axes,
        (("dejaview_k16", "Déjà View"), ("loopmap768", "LoopMap, 768 px")),
        strict=True,
    ):
        median = lambda rows, k: float(np.median([r[k] for r in rows]))  # noqa: E731 - used here only
        right = [k for k in exact[key][0] if "exact" in k or "true targets" in k]
        bars = {
            "backbone": median(where[key], "backbone"),
            "joint solve": median(where[key], "solved"),
            "… with shared focal length": median(focal[key], "shared"),
            "… with true cameras": median(where[key], "solved depth, true cameras"),
            "… with exact matches": median(exact[key], right[0]),
            "… with true depth": median(where[key], "true depth, solved cameras"),
        }
        colours = [MUTED, BLUE, BLUE, YELLOW, YELLOW, YELLOW]
        axis.barh(range(len(bars)), list(bars.values()), color=colours, height=0.6)
        for row, x in enumerate(bars.values()):
            axis.text(x + 0.04, row, f"{x:.2f}", va="center", color=INK)
        axis.set_yticks(range(len(bars)), list(bars))
        axis.invert_yaxis()
        axis.set(xlabel="Chamfer distance, cm, median of 12 scenes")
        axis.set_title(f"{title} (yellow: needs ground truth)", loc="left", fontsize=11)
    saved(figure, "oracles")


def photometric() -> None:
    """Photometric cost at the truth and at the photometric solution."""
    log = {
        k: v
        for k, v in read("e102ae_rethink/photo_where.json").items()
        if k.startswith("standard")
    }
    names = ("living room", "bedroom", "lobby")
    figure, axis = plt.subplots(figsize=(7, 3.2), layout="constrained")
    at = np.arange(len(log))
    for shift, (key, colour, label) in enumerate(
        (
            ("photometric", ORANGE, "where photometric BA ends"),
            ("truth", MUTED, "at the ground truth"),
        )
    ):
        x = [v[key][0] for v in log.values()]
        axis.bar(at + 0.36 * shift, x, 0.33, color=colour, label=label)
        for a, y in zip(at, x, strict=True):
            axis.text(a + 0.36 * shift, y + 0.01, f"{y:.2f}", ha="center", fontsize=9)
    axis.set_xticks(at + 0.18, names)
    axis.set(ylabel="photometric cost per pixel pair")
    axis.set_title(
        "Photometric cost, Déjà View, 3 dev scenes",
        loc="left",
        fontsize=11,
    )
    axis.legend(frameon=False, fontsize=9)
    saved(figure, "photometric")


def validation() -> None:
    """Val Chamfer per scene, backbone against ResDBA and the rethought method."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    old, new = read("e102af_final/val2.json"), read("e102af_final/val3.json")
    before = read("e102af_final/val.json")
    for axis, key, title in zip(
        axes, new, ("Déjà View", "LoopMap, 768 px"), strict=True
    ):
        rows = new[key]
        best = "precise, own: ResDBA 1+2+3"
        series = {"backbone": ([r["backbone"] for r in rows], MUTED)}
        if best in old[key][0]:
            series["ResDBA"] = ([r[best] for r in old[key]], BLUE)
        else:
            series["ResDBA, 512 px matches"] = (
                [r["ResDBA 1+2+3"][0] for r in before[key]],
                BLUE,
            )
        series["rethought, 800 px, DepthPro"] = (
            [r["800: + DepthPro snap"] for r in rows],
            ORANGE,
        )
        series["rethought, 800 px, own snap"] = (
            [r["800: + own snap"] for r in rows],
            GREEN,
        )
        order = np.argsort(series["backbone"][0])
        at = np.arange(len(order))
        for (label, (x, colour)), shift in zip(
            series.items(), (-0.18, -0.06, 0.06, 0.18), strict=True
        ):
            axis.plot(
                np.array(x)[order],
                at + shift,
                "o",
                ms=7,
                color=colour,
                label=f"{label}, mean {np.mean(x):.2f}, median {np.median(x):.2f}",
            )
        axis.set_yticks(at, [rows[i]["scene"].split("_cam_")[0] for i in order])
        axis.set(xlabel="Chamfer distance, cm, one val scene per row", xlim=(0, None))
        axis.set_title(f"{title}, 11 validation scenes", loc="left", fontsize=11)
        axis.grid(color=GRID)
        axis.legend(frameon=False, loc="lower right", fontsize=9)
    saved(figure, "validation")


def ablation() -> None:
    """Change of the val Chamfer when one part of the final method is left out."""
    log = read("e102af_final/val4.json")
    parts = [
        k
        for k in log["dejaview_k16"][0]
        if k
        not in (
            "scene",
            "backbone",
            "final",
            "no camera prior, flat smoothness, no precision",
        )
    ]
    names = {
        "own snap": "own snap in place of DepthPro's",
        "cameras fixed": "backbone's cameras kept",
        "ResDBA's two stages": "two stages in place of the joint loop",
        "no shared focal length": "one focal length per view",
    }
    gap = {
        b: {p: np.array([r[p] - r["final"] for r in rows]) for p in parts}
        for b, rows in log.items()
    }
    parts.sort(key=lambda p: -gap["dejaview_k16"][p].mean())
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 4.6), layout="constrained", sharey=True
    )
    for axis, b, title in zip(axes, log, ("Déjà View", "LoopMap, 768 px"), strict=True):
        for y, p in enumerate(parts):
            x = gap[b][p]
            spread = x.std(ddof=1) / len(x) ** 0.5
            axis.plot(
                x,
                np.full(len(x), y),
                "o",
                ms=4,
                color=MUTED,
                alpha=0.45,
                mew=0,
                label="one scene" if y == 0 else None,
            )
            axis.errorbar(
                x.mean(),
                y,
                xerr=spread,
                fmt="o",
                ms=8,
                color=BLUE if b == "dejaview_k16" else ORANGE,
                lw=2,
                label="mean and standard error" if y == 0 else None,
            )
        axis.axvline(0, color=INK, lw=1)
        axis.set_yticks(range(len(parts)), [names.get(p, p) for p in parts])
        axis.set_ylim(len(parts) - 0.5, -0.5)
        outside = sum(int((np.abs(gap[b][p]) > 2).sum()) for p in parts)
        axis.set(
            xlim=(-2, 2),
            xlabel=f"change of Chamfer, cm (right is worse); {outside} scenes off scale",
        )
        axis.set_title(
            f"{title}: one part changed, 11 val scenes", loc="left", fontsize=11
        )
        axis.grid(axis="x", color=GRID)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    saved(figure, "ablation")


def fresh() -> None:
    """Chamfer relative to the backbone on the scenes no setting was chosen on."""
    log = read("e102af_fresh.json")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    names = {
        "ResDBA": BLUE,
        "rethought, DepthPro": ORANGE,
        "rethought, own snap": GREEN,
    }
    for axis, rows, title in zip(
        axes, log.values(), ("Déjà View", "LoopMap, 768 px"), strict=True
    ):
        raw = np.array([r["backbone"] for r in rows])
        order = np.argsort(raw)
        shown = {n: c for n, c in names.items() if n in rows[0]}
        for shift, (name, colour) in enumerate(shown.items()):
            x = 100 * (np.array([r[name] for r in rows]) / raw - 1)
            axis.plot(
                x[order],
                np.arange(len(rows)) + 0.2 * (shift - 1),
                "o",
                ms=5.5,
                color=colour,
                label=f"{name}, median {np.median(x):+.0f} %",
            )
        axis.axvline(0, color=INK, lw=1)
        axis.set_yticks(
            range(len(rows)),
            [f"{rows[i]['scene']}, {raw[i]:.1f} cm" for i in order],
            fontsize=8,
        )
        axis.set(
            xlabel="change of Chamfer against the backbone, %, left is better",
            xlim=(-70, 45),
        )
        axis.set_title(f"{title}, {len(rows)} fresh scenes", loc="left", fontsize=11)
        axis.grid(color=GRID)
        axis.legend(frameon=False, loc="lower right", fontsize=8, handletextpad=0.1)
    saved(figure, "fresh")


def combinations() -> None:
    """Typical change against the backbone for every prior, smoothing and snap."""
    log = read("e102ah_combinations.json")
    rows = [r for backbone in log.values() for r in backbone]
    score = {
        n: 100 * np.expm1(np.mean([np.log(r[n][0] / r["backbone"][0]) for r in rows]))
        for n in rows[0]
        if n != "scene"
    }
    figure, axis = plt.subplots(figsize=(10, 4.6), layout="constrained")
    groups = [
        (p, s)
        for p in ("measured", "strong", "weak")
        for s in ("no smoothing", "smooth")
    ]
    words = {
        "measured": "tight prior (1 %, as measured)",
        "strong": "today's prior (4 %)",
        "weak": "loose prior (100 %, about DMap's)",
    }
    marks = (
        ("", MUTED, "no snap"),
        (", snap first", BLUE, "snap, then refine"),
        (", snap last", ORANGE, "refine, then snap"),
    )
    for y, (prior, smooth) in enumerate(groups):
        for shift, (order, colour, label) in enumerate(marks):
            name = f"{prior} prior, {smooth}{order}"
            if name in score:
                axis.plot(
                    score[name],
                    y + 0.18 * (shift - 1),
                    "o",
                    ms=8,
                    color=colour,
                    label=label if y == 2 else None,
                )
                if order == ", snap last":
                    axis.text(
                        score[name] + 0.5,
                        y + 0.2,
                        f"{score[name]:+.1f} %",
                        va="center",
                        fontsize=8,
                        color=INK,
                    )
    axis.axvline(0, color=INK, lw=1)
    axis.axvline(score["backbone, snap"], color=MUTED, lw=1, ls=":")
    axis.text(
        score["backbone, snap"] - 0.2,
        -0.55,
        "snap alone",
        ha="right",
        fontsize=8,
        color=MUTED,
    )
    axis.set_yticks(
        range(len(groups)),
        [
            f"{words[p]}, {'smoothing' if s == 'smooth' else 'no smoothing'}"
            for p, s in groups
        ],
    )
    axis.set_ylim(len(groups) - 0.5, -0.75)
    axis.set(
        xlabel="typical change of Chamfer distance against the backbone, %, left is better"
    )
    axis.set_title(
        "12 training scenes, Déjà View and LoopMap together", loc="left", fontsize=11
    )
    axis.grid(color=GRID)
    axis.legend(frameon=False, loc="lower right", fontsize=9)
    saved(figure, "combinations")


def matching() -> None:
    """RoMa's seconds per pair against the train Chamfer distance it leads to."""
    runs = read("e102af_resolution.json"), read("e102af_refiners.json")
    shown = {
        "512, stride 4 only": (1, "512 px, coarsest refiner only"),
        "512, no stride 1": (1, "512 px, no stride-1 refiner"),
        "512": (1, "512 px"),
        "800, no stride 1": (1, "800 px, no stride-1 refiner"),
        "512 > 1024": (0, "512 then 1024 px"),
        "800 > 1280": (0, "800 then 1280 px (ResDBA)"),
    }
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for axis, name, title in zip(
        axes,
        ("dejaview_k16", "loopmap768"),
        ("Déjà View", "LoopMap, 768 px"),
        strict=True,
    ):
        for key, (which, label) in shown.items():
            x, y = (
                np.mean([r[key][k] for r in runs[which]])
                for k in ("seconds per pair", name)
            )
            axis.plot(x, y, "o", ms=8, color=ORANGE if "ResDBA" in label else BLUE)
            right = key.startswith("800 >")
            axis.annotate(
                label,
                (x, y),
                (-7 if right else 7, 4),
                textcoords="offset points",
                ha="right" if right else "left",
                fontsize=8,
                color=INK,
            )
        axis.set(xlabel="seconds per image pair, RTX 3080", xlim=(0.03, 0.78))
        axis.grid(color=GRID)
        axis.margins(y=0.15)
        axis.set_title(
            f"{title}: Chamfer distance, cm, mean of 12 train scenes",
            loc="left",
            fontsize=10,
        )
    saved(figure, "matching")


def main() -> None:
    """Draw every chart."""
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams |= {
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c9c7c0", "xtick.color": MUTED, "axes.axisbelow": True,
    }  # fmt: skip
    for draw in (
        latency,
        orders,
        oracles,
        photometric,
        validation,
        ablation,
        fresh,
        combinations,
        matching,
    ):
        draw()


if __name__ == "__main__":
    main()
