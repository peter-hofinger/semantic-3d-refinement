"""E69f's figures: rung 1's data check and loss curves (`experiments/figures/e69f_*`).

`data <cfg>`             bedroom slices of inputs and targets, statistics' ranges
`curves <cfg> <rung>...` train BCE and full-grid scores per rung
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from experiments.scripts.e69e_figures import STAT_NAMES, scalars
from src.refinement.voxel_parents import dense_inputs, dense_target, load_parents

FIG = Path("experiments/figures")
BEDROOM = "ai_006_007_cam_00"
CPU = torch.device("cpu")


def data(cfg: dict) -> None:
    """Three bedroom slices (inputs vs targets) and the inputs' ranges."""
    s = load_parents(Path(cfg["root"]) / BEDROOM / f"{cfg['cache']}.npz")
    x = dense_inputs(s, CPU)[0].numpy()
    y = dense_target(s, CPU)[0, 0].numpy() > 0
    dv = x[1] == 0
    fig = plt.figure(figsize=(24, 15), constrained_layout=True)
    sub = fig.subfigures(2, 1, height_ratios=[1.1, 1])
    top = sub[0].subplots(1, 3)
    colours = np.array([[1, 1, 1], [0.2, 0.4, 1], [1, 0.2, 0.2], [0.5, 0, 0.5]])
    for ax, axis in zip(top, (0, 1, 2), strict=True):
        mid = s.dims[axis] // 2
        a, b = np.take(dv, mid, axis), np.take(y, mid, axis)
        ax.imshow(colours[a + 2 * b].transpose(1, 0, 2), origin="lower")
        ax.set_title(
            f"slice {mid} along axis {axis}: Déjà View only (blue), GT only (red), both "
            f"(purple); {100 * s.cell * float(torch.linalg.det(s.align[:3, :3]) ** (1 / 3)):.2f} cm voxels"
        )
    low = sub[1].subplots(3, 7)
    stats = s.stats.numpy()
    for i, ax in enumerate(low.flat[:20]):
        ax.hist(stats[:, i], bins=60, color="tab:green")
        ax.set_yscale("log")
        ax.set_title(f"stat of Déjà View voxels: {STAT_NAMES[i]}", fontsize=9)
    rates = [dv.mean(), y.mean(), (dv & y).sum() / y.sum(), (dv & y).sum() / dv.sum()]
    low.flat[20].bar(["DV rate", "GT rate", "recall", "precision"], rates)
    low.flat[20].set_title("Déjà View's voxels as the prediction", fontsize=9)
    sub[1].suptitle(
        f"bedroom {s.dims}: {len(s.voxels)} Déjà View voxels, {len(s.parents)} GT voxels"
    )
    fig.savefig(FIG / "e69f_data.jpg", dpi=70)


def curves(cfg: dict, rungs: list[str]) -> None:
    """Train BCE (log scale) and each scored scene's BCE and F1 per rung."""
    fig, axes = plt.subplots(
        len(rungs), 3, figsize=(18, 4.6 * len(rungs)), squeeze=False
    )
    for row, rung in zip(axes, rungs, strict=True):
        s = scalars(Path(cfg["output_dir"]) / rung)
        x, y = s["train/bce"]
        k = max(1, len(y) // 100)
        row[0].plot(x, y, c="tab:blue", alpha=0.25, lw=0.5)
        row[0].plot(x[k - 1 :], np.convolve(y, np.ones(k) / k, "valid"), c="tab:blue")
        if "val/bce" in s:
            x, y = s["val/bce"]
            k = max(1, len(y) // 100)
            row[0].plot(x, y, c="tab:red", alpha=0.25, lw=0.5)
            v = np.convolve(y, np.ones(k) / k, "valid")
            row[0].plot(
                x[k - 1 :], v, c="tab:red", label=f"val, a random scene (mean of {k})"
            )
        for col, key, base in ((1, "bce", "const_bce"), (2, "f1", "deja_view_f1")):
            if f"val_full/{key}" in s:
                row[col].plot(
                    *s[f"val_full/{key}"], c="k", marker="o", label="val mean"
                )
                row[col].axhline(
                    s[f"val_full/{base}"][1][0],
                    c="tab:purple",
                    ls=":",
                    label=f"val {base}",
                )
        for tag, (x, y) in s.items():
            if tag.startswith("bce/"):
                row[1].plot(x, y, marker=".", label=tag.split("/")[1])
            if tag.startswith("f1/"):
                row[2].plot(x, y, marker=".", label=tag.split("/")[1])
        for ax in row[:2]:
            ax.axhline(0.01, c="k", ls="--", lw=1, label="rung 3-4 bar 0.01")
            ax.set_yscale("log")
        row[2].axhline(0.99, c="k", ls="--", lw=1, label="rung 3-4 bar 0.99")
        titles = ("train BCE (nats)", "full-grid BCE", "full-grid F1 at logit 0")
        for ax, t in zip(row, titles, strict=True):
            ax.set_title(f"{rung}: {t}")
            ax.set_xlabel("step")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"e69f_curves_{'_'.join(rungs)}.jpg", dpi=75)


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
