"""E69e's figures: rung 1's data check and loss curves (`experiments/figures/e69e_*`).

`data <cfg>`            bedroom slices of inputs and targets, statistics' ranges
`curves <cfg> <rung>...` train (and val) terms per rung and the output Chamfer
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.refinement.voxel_children import (
    SIDE,
    ChildScene,
    load_scene,
    oracle_points,
    unflat,
)

FIG = Path("experiments/figures")
BEDROOM = "ai_006_007_cam_00"
STAT_NAMES = [
    "log(1+n)", "empty", "mean dx", "mean dy", "mean dz", "cov xx", "cov yy", "cov zz",
    "cov xy", "cov xz", "cov yz", "r", "g", "b", "conf mean", "conf std",
    "ray x", "ray y", "ray z", "views/20",
]  # fmt: skip


def input_points(scene: ChildScene) -> np.ndarray:
    """Deja View points (P, 3) of the windows, back in Deja View's frame."""
    wdims = tuple(d // SIDE for d in scene.dims)
    count = scene.pt_cu.diff().numpy()
    origin = np.repeat(unflat(scene.windows.numpy(), wdims) * SIDE, count, 0)
    g = (scene.points[:, :3].numpy() + 0.5) * SIDE + origin
    return scene.lo.numpy() + scene.cell * g


def data(cfg: dict) -> None:
    """Two slabs of the bedroom (inputs vs targets), a zoom, and the inputs' ranges."""
    scene = load_scene(Path(cfg["root"]) / BEDROOM / f"{cfg['cache']}.npz")
    pts, tgt = input_points(scene), oracle_points(scene).numpy()
    g_in, g_tg = (
        (pts - scene.lo.numpy()) / scene.cell,
        (tgt - scene.lo.numpy()) / scene.cell,
    )
    fig = plt.figure(figsize=(24, 15), constrained_layout=True)
    sub = fig.subfigures(2, 1, height_ratios=[1.2, 1])
    top = sub[0].subplots(1, 3)
    for ax, (axis, a, b) in zip(top[:2], [(0, 2, 1), (2, 0, 1)], strict=True):
        mid = scene.dims[axis] // 2
        sel_in = np.abs(g_in[:, axis] - mid - 0.5) < 0.5
        sel_tg = np.abs(g_tg[:, axis] - mid - 0.5) < 0.5
        ax.scatter(
            g_in[sel_in, a],
            g_in[sel_in, b],
            s=0.3,
            c="tab:blue",
            label="Déjà View points",
        )
        ax.scatter(
            g_tg[sel_tg, a],
            g_tg[sel_tg, b],
            s=0.3,
            c="tab:red",
            label="targets (GT nearest each child centre)",
        )
        ax.set_aspect("equal")
        ax.set_title(
            f"slab {mid} along axis {axis}, one voxel thick (axes in voxels of {100 * scene.cell * float(torch.linalg.det(scene.align[:3, :3]) ** (1 / 3)):.2f} cm)"
        )
        ax.set_xlabel(f"axis {a}")
        ax.set_ylabel(f"axis {b}")
        ax.legend(markerscale=20, loc="upper right")
    ax = top[2]
    axis, a, b = 0, 2, 1
    mid = scene.dims[axis] // 2
    centre = np.median(g_tg[np.abs(g_tg[:, axis] - mid - 0.5) < 0.5][:, [a, b]], 0)

    def box(g: np.ndarray) -> np.ndarray:
        """Points of the slab within 4 voxels of the zoom's centre."""
        return (
            (np.abs(g[:, axis] - mid - 0.5) < 0.5)
            & (np.abs(g[:, a] - centre[0]) < 4)
            & (np.abs(g[:, b] - centre[1]) < 4)
        )

    for k in range(-4, 5):
        ax.axvline(np.floor(centre[0]) + k, c="0.6", lw=0.8)
        ax.axhline(np.floor(centre[1]) + k, c="0.6", lw=0.8)
        for q in (0.25, 0.5, 0.75):
            ax.axvline(np.floor(centre[0]) + k + q, c="0.9", lw=0.5)
            ax.axhline(np.floor(centre[1]) + k + q, c="0.9", lw=0.5)
    s_in, s_tg = box(g_in), box(g_tg)
    ax.scatter(
        g_in[s_in, a], g_in[s_in, b], s=6, c="tab:blue", label="Déjà View points"
    )
    ax.scatter(
        g_tg[s_tg, a], g_tg[s_tg, b], s=10, c="tab:red", marker="x", label="targets"
    )
    ax.set_xlim(centre[0] - 4, centre[0] + 4)
    ax.set_ylim(centre[1] - 4, centre[1] + 4)
    ax.set_aspect("equal")
    ax.set_title("zoom of the left slab: voxels (grey) and children (light grey)")
    ax.legend(loc="upper right")
    low = sub[1].subplots(5, 5)
    stats = scene.stats.numpy()
    for i, axh in enumerate(low.flat[:20]):
        axh.hist(stats[:, i], bins=60, color="tab:green")
        axh.set_yscale("log")
        axh.set_title(f"parent stat: {STAT_NAMES[i]}", fontsize=9)
    feats = scene.points.numpy()
    names = [
        "pos x",
        "pos y",
        "pos z",
        "r",
        "g",
        "b",
        "conf",
        "ray x",
        "ray y",
        "ray z",
    ]
    for j, axh in enumerate(low.flat[20:24]):
        cols = {0: [0, 1, 2], 1: [3, 4, 5], 2: [6], 3: [7, 8, 9]}[j]
        for c in cols:
            axh.hist(feats[::50, c], bins=60, histtype="step", label=names[c])
        axh.set_title("point features (every 50th)", fontsize=9)
        axh.legend(fontsize=7)
    d = np.linalg.norm(scene.targets.numpy() - 0.5, axis=1)
    low.flat[24].hist(d, bins=60, color="tab:red")
    low.flat[24].set_title("target dist to child centre", fontsize=9)
    sub[1].suptitle(
        f"inputs and targets of the bedroom: {len(scene.parents)} parents, {len(scene.keys)} occupied children "
        f"({len(scene.keys) / (64 * len(scene.parents)):.1%}), {len(scene.points)} Déjà View points in windows"
    )
    fig.savefig(FIG / "e69e_data.jpg", dpi=70)


def scalars(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every scalar series (steps, values) of a run's TensorBoard events."""
    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    return {
        t: (
            np.array([e.step for e in ea.Scalars(t)]),
            np.array([e.value for e in ea.Scalars(t)]),
        )
        for t in ea.Tags()["scalars"]
    }


def curves(cfg: dict, rungs: list[str]) -> None:
    """Train (and val) terms of each rung, log scale, and the output Chamfer."""
    fig, axes = plt.subplots(
        len(rungs),
        4,
        figsize=(22, 4.6 * len(rungs)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, rung in zip(axes, rungs, strict=True):
        s = scalars(Path(cfg["output_dir"]) / rung)
        for ax, term in zip(row[:3], ("total", "child", "dist"), strict=True):
            for split, colour in (("train", "tab:blue"), ("val", "tab:red")):
                if f"{split}/{term}" not in s:
                    continue
                x, y = s[f"{split}/{term}"]
                ax.plot(x, y, c=colour, alpha=0.25, lw=0.5)
                k = max(1, len(y) // 100)
                ax.plot(
                    x[k - 1 :],
                    np.convolve(y, np.ones(k) / k, "valid"),
                    c=colour,
                    label=f"{split} (mean of {k})",
                )
            if f"val_full/{term}" in s:
                x, y = s[f"val_full/{term}"]
                ax.plot(x, y, c="darkred", marker="o", ms=3, lw=1.5, label="val full")
            if term == "total":
                ax.axhline(0.01, c="k", ls="--", lw=1, label="rung-3 bar 0.01")
            ax.set_yscale("log")
            ax.set_title(
                f"{rung}: {term}"
                + {"child": " BCE (nats)", "dist": " (child units)", "total": ""}[term]
            )
            ax.set_xlabel("step")
            ax.legend(fontsize=8)
        for tag, (x, y) in s.items():
            if tag.startswith("chamfer_cm/"):
                row[3].plot(x, y, marker=".", label=tag.split("/")[1])
        if "val_full/chamfer_cm_mean" in s:
            x, y = s["val_full/chamfer_cm_mean"]
            row[3].plot(
                x, y, c="darkred", marker="o", ms=4, lw=2, label="val mean (11 scenes)"
            )
        row[3].axhline(0.1, c="k", ls="--", lw=1, label="rung-3 bar 0.1 cm")
        row[3].set_yscale("log")
        row[3].set_title(f"{rung}: output Chamfer vs oracle (cm)")
        row[3].set_xlabel("step")
        row[3].legend(fontsize=8)
    fig.savefig(FIG / f"e69e_curves_{'_'.join(rungs)}.jpg", dpi=75)


def main() -> None:
    """Dispatch a command; see the module docstring."""
    command, cfg_path, *rest = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if command == "data":
        data(cfg)
    elif command == "curves":
        curves(cfg, rest)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
