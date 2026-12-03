"""E69d figures: rung 1 (inputs and targets), loss curves of a rung, bedroom clouds.

`data <cfg>`                 experiments/figures/e69d_data.jpg and the numbers it rests on
`curves <cfg> <rung>...`     experiments/figures/e69d_curves_<rungs>.jpg from TensorBoard
`mismatch <cfg>`             experiments/figures/e69d_mismatch.jpg: the bedroom's all-view target
                             against the 20-view GT that `cloud_eval` scores with
`where <cfg> <rung>`         where a rung-3 model's loss sits: voxels with and without input points,
                             experiments/figures/e69d_where_<rung>.jpg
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
        "dv_vs_target_gt": chamfer_cm(dv[::4], gt),
        "oracle_vs_target_gt": chamfer_cm(oracle, gt),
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
        label="GT (1 cm means)",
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
        "E69d rung 1, bedroom ai_006_007, GT of the 20 input views: inputs (Déjà View, 20 views, aligned to the world) against the targets",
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


def curve_series(
    s: dict[str, tuple[np.ndarray, np.ndarray]], term: str, train: list[str] | int
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(label, colour, steps, values): train split per scene when a rung trains on a few named scenes."""
    out = []
    if f"train/{term}" in s:
        x, y = s[f"train/{term}"]
        if isinstance(train, list) and len(train) > 1:
            out += [
                (name, f"C{i}", x[i :: len(train)], y[i :: len(train)])
                for i, name in enumerate(train)
            ]
        else:
            out.append(("train", "tab:blue", x, y))
    if f"val/{term}" in s:
        out.append(("val", "tab:red", *s[f"val/{term}"]))
    return out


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
        train = cfg["rungs"][rung]["train"]
        for ax, term in zip(row[:4], ("total", "coarse", "child", "l1"), strict=True):
            for label, colour, x, y in curve_series(s, term, train):
                ax.plot(x, y, c=colour, alpha=0.25, lw=0.5)
                k = max(1, len(y) // 100)
                ax.plot(
                    x[k - 1 :],
                    np.convolve(y, np.ones(k) / k, "valid"),
                    c=colour,
                    label=f"{label} (mean of {k})",
                )
                floor = cfg.get("floors", {}).get(label, {}).get(term)
                if floor is not None:
                    ax.axhline(floor, c=colour, ls="--", lw=1)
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
                name = tag.split("/")[1]
                (line,) = row[4].plot(x, y, marker=".", label=name)
                oracle = cfg.get("floors", {}).get(name, {}).get("oracle_cm")
                if oracle is not None:
                    row[4].axhline(2 * oracle, c=line.get_color(), ls="--", lw=1)
        row[4].set_yscale("log")
        row[4].set_title(
            f"{rung}: output Chamfer vs the target GT (cm); dashed: 2x oracle"
        )
        row[4].set_xlabel("step")
        row[4].legend(fontsize=8)
    fig.savefig(FIG / f"e69d_curves_{'_'.join(rungs)}.jpg", dpi=80)


@torch.no_grad()
def where(cfg: dict, rung: str) -> None:
    """Split a trained bedroom model's loss by whether a voxel holds input points."""
    from experiments.scripts.e69d import DEVICE, base_rates, build_model  # noqa: PLC0415
    from src.refinement.coarse_fine import (  # noqa: PLC0415
        CHILDREN,
        member,
        to_device,
    )

    cfg = cfg | {k: v for k, v in cfg["rungs"][rung].items() if k in cfg}
    scene = to_device(
        load_scene(Path(cfg["root"]) / BEDROOM / f"{cfg['cache']}.npz"), DEVICE
    )
    model = build_model(cfg, base_rates([scene]))
    model.load_state_dict(torch.load(Path(cfg["output_dir"]) / rung / "model.pt"))
    model.eval()
    logit, feats = model(scene)
    n = len(logit)
    target = torch.zeros(n, device=DEVICE)
    target[scene.gt_voxels] = 1
    has_input = torch.zeros(n, dtype=torch.bool, device=DEVICE)
    has_input[scene.voxels] = True
    coarse = torch.nn.functional.binary_cross_entropy_with_logits(
        logit, target, reduction="none"
    )
    parents = scene.gt_voxels
    child_logit, pos = model.subdivide(feats, parents)
    keys = parents[:, None] * CHILDREN + torch.arange(CHILDREN, device=DEVICE)
    occ, at = member(keys.reshape(-1), scene.gt_children)
    child = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            child_logit.reshape(-1), occ.float(), reduction="none"
        )
        .view(-1, CHILDREN)
        .sum(1)
    )
    l1 = torch.zeros(len(parents) * CHILDREN, device=DEVICE)
    l1[occ] = (pos.reshape(-1, 3)[occ] - scene.gt_offsets[at[occ]]).abs().mean(1)
    l1 = l1.view(-1, CHILDREN).sum(1)
    seen = has_input[parents]
    rows = {}
    for name, mask in (
        ("GT voxels with input", seen),
        ("GT voxels without input", ~seen),
    ):
        rows[name] = {
            "voxels": int(mask.sum()),
            "share_of_coarse_loss": float(coarse[parents][mask].sum() / coarse.sum()),
            "share_of_child_loss": float(child[mask].sum() / child.sum()),
            "share_of_l1": float(l1[mask].sum() / l1.sum()),
            "coarse_recall": float((logit[parents][mask] > 0).float().mean()),
        }
    empty = target == 0
    rows["empty voxels"] = {
        "voxels": int(empty.sum()),
        "share_of_coarse_loss": float(coarse[empty].sum() / coarse.sum()),
        "with input, kept": float((logit[empty & has_input] > 0).float().mean()),
    }
    print(json.dumps(rows, indent=1))
    # map: the slab through the middle, coarse + child loss per voxel
    nx, ny, nz = scene.dims
    total = coarse.clone()
    total[parents] += child + l1
    vol = total.view(nx, ny, nz)[:, ny // 2].float().cpu().numpy()
    inp = has_input.view(nx, ny, nz)[:, ny // 2].cpu().numpy()
    gtv = target.view(nx, ny, nz)[:, ny // 2].cpu().numpy() > 0
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), constrained_layout=True)
    lo, cell = scene.lo.cpu().numpy(), scene.cell
    ext = (lo[0], lo[0] + nx * cell, lo[2], lo[2] + nz * cell)
    im = axes[0].imshow(
        np.log10(vol.T + 1e-4),
        origin="lower",
        extent=ext,
        cmap="magma",
        vmin=-4,
        vmax=1,
    )
    fig.colorbar(
        im,
        ax=axes[0],
        label="log10 loss of the voxel (coarse + its children, nats + child units)",
    )
    axes[0].set_title(f"{rung}: loss per voxel, slab y = {ny // 2}")
    rgb = np.ones((*gtv.shape, 3))
    rgb[gtv & inp] = (0.2, 0.2, 0.2)
    rgb[gtv & ~inp] = (0.1, 0.45, 0.85)
    rgb[~gtv & inp] = (0.85, 0.35, 0.1)
    axes[1].imshow(rgb.transpose(1, 0, 2), origin="lower", extent=ext)
    axes[1].set_title(
        "same slab: GT with input (dark), GT without input (blue), input without GT (orange)"
    )
    for a in axes:
        a.set_xlabel("x (m)")
        a.set_ylabel("z (m)")
    fig.savefig(FIG / f"e69d_where_{rung}.jpg", dpi=90)


def mismatch(cfg: dict) -> None:
    """Draw the bedroom's oracle points by distance to the 20-view GT, three views."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    from src.evaluation.labeled import ground_truth_cloud  # noqa: PLC0415
    from src.loaders.ground_truth import GroundTruth  # noqa: PLC0415
    from src.loaders.views import Views  # noqa: PLC0415

    folder = Path(cfg["root"]) / BEDROOM
    views = Views.load(folder / f"{cfg['views']}.npz")
    gt20 = GroundTruth.load(folder / f"gt_{cfg['views']}.npz")
    truth = ground_truth_cloud(
        gt20.depth,
        gt20.instance_ids,
        gt20.classes,
        views.intrinsics,
        views.cam_to_world,
    )
    oracle = oracle_points(load_scene(folder / f"{cfg['cache']}.npz")).numpy()
    d = cKDTree(truth.points).query(oracle, workers=-1)[0] * 100
    far = d > 5
    print(
        f"oracle points {len(oracle)}, mean distance to the 20-view GT {d.mean():.2f} cm, "
        f"{100 * far.mean():.1f} % beyond 5 cm, carrying {100 * d[far].sum() / d.sum():.0f} % of the accuracy sum"
    )
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), constrained_layout=True)
    order = np.argsort(d)
    for ax, (i, j), title in zip(
        axes,
        ((0, 1), (0, 2), (1, 2)),
        ("top (x, y)", "front (x, z)", "side (y, z)"),
        strict=True,
    ):
        sc = ax.scatter(
            oracle[order, i],
            oracle[order, j],
            c=np.minimum(d[order], 50),
            s=0.05,
            cmap="inferno_r",
            vmin=0,
            vmax=50,
            rasterized=True,
        )
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("m")
    fig.colorbar(
        sc,
        ax=axes,
        label="distance to the nearest 20-view GT point (cm, clipped at 50)",
        shrink=0.8,
    )
    fig.suptitle(
        "E69d, bedroom: the all-view training target (one point per occupied 1 cm child) coloured by its distance to the GT of the 20 input views. "
        f"Dark: surfaces the 20 views never saw; cloud_eval counts them as errors ({100 * far.mean():.0f} % of the points beyond 5 cm)",
        fontsize=11,
    )
    fig.savefig(FIG / "e69d_mismatch.jpg", dpi=80)


def main() -> None:
    """Dispatch; see the module docstring."""
    command, cfg_path, *args = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if command == "data":
        data(cfg)
    elif command == "mismatch":
        mismatch(cfg)
    elif command == "where":
        where(cfg, args[0])
    elif command == "curves":
        curves(cfg, args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
