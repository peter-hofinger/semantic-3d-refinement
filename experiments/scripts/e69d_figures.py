"""E69d figures: rung 1 (inputs and targets), loss curves of a rung, bedroom clouds.

`data <cfg>`                 experiments/figures/e69d_data.jpg and the numbers it rests on
`curves <cfg> <rung>...`     experiments/figures/e69d_curves_<rungs>.jpg from TensorBoard
`clouds <cfg> <rung>`        experiments/figures/e69d_<rung>_bedroom.jpg: GT, Deja View, model, oracle
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.refinement.coarse_fine import (
    chamfer_cm,
    load_scene,
    oracle_points,
    unflat,
)

BEDROOM = "ai_006_007_cam_00"
FIG = Path("experiments/figures")


def input_points(scene) -> np.ndarray:  # noqa: ANN001 - a GridScene
    """World positions (P, 3) of the input points, rebuilt from voxel and offset."""
    count = (scene.cu[1:] - scene.cu[:-1]).long()
    voxel = torch.repeat_interleave(scene.voxels, count)
    ijk = unflat(voxel, scene.dims).float()
    return (scene.lo + scene.cell * (ijk + scene.feats[:, :3].float() + 0.5)).numpy()


def data(cfg: dict) -> None:
    """Rung 1: a slab of the bedroom's inputs and targets, and the counts behind it."""
    scene = load_scene(Path(cfg["root"]) / BEDROOM / f"{cfg['cache']}.npz")
    dv = input_points(scene)
    gt = scene.gt.numpy()
    oracle = oracle_points(scene).numpy()
    cell = scene.cell
    lo = scene.lo.numpy()
    nx, ny, nz = scene.dims
    count = np.zeros(scene.dims)
    ijk = unflat(scene.voxels, scene.dims).numpy()
    count[tuple(ijk.T)] = (scene.cu[1:] - scene.cu[:-1]).numpy()
    occ = np.zeros(scene.dims, dtype=bool)
    occ[tuple(unflat(scene.gt_voxels, scene.dims).numpy().T)] = True
    y0 = ny // 2
    both = (count[:, y0] > 0) & occ[:, y0]
    rgb = np.ones((*both.shape, 3))
    rgb[(count[:, y0] > 0) & ~occ[:, y0]] = (0.85, 0.35, 0.1)  # input only
    rgb[~(count[:, y0] > 0) & occ[:, y0]] = (0.1, 0.45, 0.85)  # GT only
    rgb[both] = (0.2, 0.2, 0.2)
    lengths = (scene.cu[1:] - scene.cu[:-1]).numpy()
    stats = {
        "dims": scene.dims,
        "cell_cm": 100 * cell,
        "input_points": len(dv),
        "input_voxels": len(scene.voxels),
        "gt_points_in_grid": len(gt),
        "gt_voxels": len(scene.gt_voxels),
        "input_voxels_with_gt": float(np.isin(scene.voxels, scene.gt_voxels).mean()),
        "gt_voxels_with_input": float(np.isin(scene.gt_voxels, scene.voxels).mean()),
        "gt_children": len(scene.gt_children),
        "children_per_gt_voxel": len(scene.gt_children) / len(scene.gt_voxels),
        "gt_points_per_child": len(gt) / len(scene.gt_children),
        "points_per_voxel_median": float(np.median(lengths)),
        "points_per_voxel_max": int(lengths.max()),
        "feature_min": scene.feats.float().min(0).values.tolist(),
        "feature_max": scene.feats.float().max(0).values.tolist(),
        "offset_range": [float(scene.gt_offsets.min()), float(scene.gt_offsets.max())],
        "dv_vs_allview_gt": chamfer_cm(dv[::4], gt),
        "oracle_vs_allview_gt": chamfer_cm(oracle, gt),
    }
    print(json.dumps(stats, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4), constrained_layout=True)
    ext = (lo[0], lo[0] + nx * cell, lo[2], lo[2] + nz * cell)
    axes[0].imshow(rgb.transpose(1, 0, 2), origin="lower", extent=ext)
    axes[0].set_title(
        f"voxel slab y = {y0} ({100 * cell:.1f} cm): input and GT (dark), input only "
        "(orange), GT only (blue)"
    )
    # zoom: a 6 x 6 voxel window of the slab, children and points in metres
    x_c, z_c = np.argwhere(both)[len(np.argwhere(both)) // 2]
    win = (
        lo[0] + (x_c - 3) * cell,
        lo[0] + (x_c + 3) * cell,
        lo[2] + (z_c - 3) * cell,
        lo[2] + (z_c + 3) * cell,
    )
    ymin, ymax = lo[1] + y0 * cell, lo[1] + (y0 + 1) * cell
    lo_win = np.array([win[0], ymin, win[2]])
    hi_win = np.array([win[1], ymax, win[3]])

    def sel(p: np.ndarray) -> np.ndarray:
        return ((p >= lo_win) & (p < hi_win)).all(1)

    ax = axes[1]
    for k in range(-3, 4):
        ax.axvline(lo[0] + (x_c + k) * cell, c="0.6", lw=1)
        ax.axhline(lo[2] + (z_c + k) * cell, c="0.6", lw=1)
    for k in range(-12, 13):
        ax.axvline(lo[0] + x_c * cell + k * cell / 4, c="0.9", lw=0.5, zorder=0)
        ax.axhline(lo[2] + z_c * cell + k * cell / 4, c="0.9", lw=0.5, zorder=0)
    ax.scatter(*dv[sel(dv)][:, [0, 2]].T, s=2, c="tab:orange", label="Déjà View points")
    ax.scatter(
        *gt[sel(gt)][:, [0, 2]].T,
        s=60,
        facecolors="none",
        edgecolors="tab:blue",
        label="all-view GT (1 cm means)",
    )
    ax.scatter(
        *oracle[sel(oracle)][:, [0, 2]].T,
        s=20,
        marker="x",
        c="k",
        label="target point of each occupied child",
    )
    ax.set_xlim(win[0], win[1])
    ax.set_ylim(win[2], win[3])
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("zoom, 6 x 6 voxels of the slab; thin lines: the 4 x 4 children")
    axes[2].hist(
        lengths,
        bins=np.logspace(0, np.log10(lengths.max() + 1), 40),
        color="tab:orange",
    )
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("input points in a voxel (one varlen sequence)")
    axes[2].set_ylabel("voxels")
    axes[2].set_title(
        f"sequence lengths: median {np.median(lengths):.0f}, max {lengths.max()}"
    )
    for a in axes[:2]:
        a.set_xlabel("x (m)")
        a.set_ylabel("z (m)")
    fig.suptitle(
        "E69d rung 1, bedroom ai_006_007: inputs (Déjà View, 20 views, aligned to the world) against the all-view targets",
        fontsize=13,
    )
    fig.savefig(FIG / "e69d_data.jpg", dpi=90)


def scalars(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every scalar series of a TensorBoard run: tag -> (steps, values)."""
    acc = EventAccumulator(str(path), size_guidance={"scalars": 0})
    acc.Reload()
    return {
        t: (
            np.array([e.step for e in acc.Scalars(t)]),
            np.array([e.value for e in acc.Scalars(t)]),
        )
        for t in acc.Tags()["scalars"]
    }


def curves(cfg: dict, rungs: list[str]) -> None:
    """Train (and val) loss terms and the output Chamfer of each rung, log scale."""
    fig, axes = plt.subplots(
        len(rungs),
        5,
        figsize=(26, 4.6 * len(rungs)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, rung in zip(axes, rungs, strict=True):
        s = scalars(Path(cfg["output_dir"]) / rung)
        for ax, term in zip(row[:4], ("total", "coarse", "child", "l1"), strict=True):
            for split, colour in (("train", "tab:blue"), ("val", "tab:red")):
                if f"{split}/{term}" in s:
                    x, y = s[f"{split}/{term}"]
                    ax.plot(x, y, c=colour, alpha=0.25, lw=0.5)
                    k = max(1, len(y) // 100)
                    ax.plot(
                        x[k - 1 :],
                        np.convolve(y, np.ones(k) / k, "valid"),
                        c=colour,
                        label=f"{split} (mean of {k})",
                    )
            ax.set_yscale("log")
            ax.set_title(
                f"{rung}: {term}"
                + (
                    " (child units)"
                    if term == "l1"
                    else " (nats)"
                    if term != "total"
                    else ""
                )
            )
            ax.set_xlabel("step")
            ax.legend(fontsize=8)
        for tag, (x, y) in s.items():
            if tag.startswith("chamfer_cm/"):
                row[4].plot(x, y, marker=".", label=tag.split("/")[1])
        row[4].set_yscale("log")
        row[4].set_title(f"{rung}: output Chamfer vs all-view GT (cm)")
        row[4].set_xlabel("step")
        row[4].legend(fontsize=8)
    fig.savefig(FIG / f"e69d_curves_{'_'.join(rungs)}.jpg", dpi=80)


def main() -> None:
    """Dispatch; see the module docstring."""
    command, cfg_path, *args = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if command == "data":
        data(cfg)
    elif command == "curves":
        curves(cfg, args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
