"""E102n: tables and bedroom figures of one silhouette run.

  uv run python -m experiments.scripts.e102n_report --run runs/e102n-<time>

Prints the dev table and, per output that removes pixels, how it treats Deja View's
floaters (pixels more than `FLOATER` from the ground truth): the share of them removed
and the share of the removed pixels that are floaters. Writes into the run folder
`bed.jpg`, every cloud around the bed from shared cameras, in image colours and coloured
by distance to the ground truth, and `masks.jpg`, views 18, 0, 12, 6: SAM 3's ids, the
reconciled ids (black: no vote on this pixel), the rendered ids and the removed pixels.
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102k_report import BEDROOM, VIEWS, read
from experiments.scripts.e102m_report import cloud, table
from src.analysis.render import Camera, intrinsics, look_at, splat
from src.analysis.scene_eval import SceneInputs, load_inputs

FLOATER = 0.05  # m
SIZE = (480, 640)
BED_MARGIN = 0.6  # m around the bed's box
FAR = (0.1, 0.25)  # m, counted inside the box
ANGLES = {  # direction from the bed's centre to the eye, z up
    "from +x": (1.0, 0.15, 0.25),
    "from -y": (0.15, -1.0, 0.25),
    "from above": (0.05, -0.35, 1.0),
}


def floaters(runs: dict, scenes: list[str], device: torch.device) -> None:
    """Print per output the share of Deja View's floaters removed, and its precision."""
    shares = {label: [] for label in runs}
    for scene in scenes:
        run, name = runs["Déjà View"]
        inputs = load_inputs(run["run"]["config"], scene, device)
        tree = cKDTree(inputs.truth.points)
        points, _ = cloud(run, name, inputs, scene)
        pixels = inputs.truth.pixels
        far = tree.query(points[pixels], workers=-1)[0] > FLOATER
        for label, (other, variant) in runs.items():
            removed = ~cloud(other, variant, inputs, scene)[1][pixels]
            shares[label].append(
                (
                    far.mean(),
                    removed.mean(),
                    removed[far].mean(),
                    far[removed].mean() if removed.any() else np.nan,
                )
            )
    print("| output | floaters % | removed % | floaters removed % | precision % |")
    print("|---|---|---|---|---|")
    for label, values in shares.items():
        mean = np.mean(values, 0)
        if mean[1] > 0:
            print(f"| {label} | " + " | ".join(f"{100 * x:.1f}" for x in mean) + " |")


def bed_cameras(inputs: SceneInputs) -> tuple[dict[str, tuple], np.ndarray]:
    """Return shared cameras around the bed and its crop box (2, 3), from the GT."""
    ids = [i for i, c in inputs.gt.classes.items() if c == "bed"]
    assert ids, "the scene has no bed"
    points = inputs.truth.points[np.isin(inputs.truth.instance, ids)]
    low, high = np.percentile(points, [1, 99], axis=0)
    box = np.stack([low - BED_MARGIN, high + BED_MARGIN])
    box[0, 2] = np.percentile(inputs.truth.points[:, 2], 1) - 0.1
    centre = (low + high) / 2
    distance = 1.25 * np.linalg.norm(high - low)
    cameras = {}
    for label, direction in ANGLES.items():
        way = np.array(direction) / np.linalg.norm(direction)
        eye = centre + distance * way
        pose = look_at(eye, centre, np.array([0.0, 0.0, 1.0]))
        cameras[label] = (Camera(pose, intrinsics(SIZE[1], SIZE[0], 55.0), SIZE), eye)
    return cameras, box


def bed_figure(runs: dict, out: Path, device: torch.device) -> None:
    """Draw every cloud around the bed, in image colours and by distance to the GT."""
    run, _ = next(iter(runs.values()))
    inputs = load_inputs(run["run"]["config"], BEDROOM, device)
    tree = cKDTree(inputs.truth.points)
    cameras, box = bed_cameras(inputs)
    centres = inputs.views.cam_to_world[:, None, None, :3, 3]
    focal = inputs.views.intrinsics[:, None, None, 0, 0]
    colours = inputs.views.images / 255
    heat = mpl.colormaps["inferno"]
    fig, axes = plt.subplots(
        2 * len(cameras),
        len(runs),
        figsize=(4.2 * len(runs), 3.3 * 2 * len(cameras)),
        layout="constrained",
    )
    for column, (label, (other, variant)) in zip(axes.T, runs.items(), strict=True):
        points, kept = cloud(other, variant, inputs, BEDROOM)
        inside = kept & ((points >= box[0]) & (points <= box[1])).all(-1)
        xyz = torch.from_numpy(points[inside]).float().to(device)
        radii = 0.6 * np.linalg.norm(points - centres, axis=-1) / focal
        radii = torch.from_numpy(radii[inside]).float().to(device)
        error = tree.query(points[inside], workers=-1)[0]
        far = ", ".join(f"> {100 * t:.0f} cm {int((error > t).sum())}" for t in FAR)
        print(f"bed box | {label} | points {len(error)}, {far}")
        shades = (colours[inside], heat(np.clip(error / 0.1, 0, 1))[:, :3])
        for row, (view, (camera, _)) in enumerate(cameras.items()):
            for i, (mode, shade) in enumerate(
                zip(("image", "distance to GT, 0-10 cm"), shades, strict=True)
            ):
                ax = column[2 * row + i]
                c = torch.from_numpy(np.ascontiguousarray(shade)).float().to(device)
                ground = 1.0 if i == 0 else 0.55
                ax.imshow(splat(xyz, c, radii, camera, background=ground))
                ax.set_title(f"{label}: {view}, {mode}", fontsize=9)
                ax.set_axis_off()
    fig.suptitle(
        "Around the bed, shared cameras. Look for points floating off the bed frame "
        "and above the floor, and for holes in thin parts."
    )
    fig.savefig(out / "bed.jpg", dpi=90)
    plt.close(fig)


def palette(ids: np.ndarray) -> np.ndarray:
    """Return a colour per instance id, black for none."""
    rng = np.random.default_rng(0)
    table_ = rng.uniform(0.15, 1.0, (4096, 3))
    table_[-1] = 0
    return table_[np.where(ids < 0, -1, ids % 4095)]


def mask_figure(run: Path, kind: str, out: Path) -> None:
    """Draw the reconciliation and the rendered ids of the presentation views."""
    inputs = np.load(run / f"inputs_{kind}" / f"{BEDROOM}.npz")
    result = np.load(run / kind / f"{BEDROOM}.npz")
    titles = (
        "SAM 3 linked ids",
        "reconciled (black: none or no vote)",
        "rendered ids",
        "removed pixels (red)",
    )
    fig, axes = plt.subplots(
        len(VIEWS), 4, figsize=(17, 3.3 * len(VIEWS)), layout="constrained"
    )
    for row, v in zip(axes, VIEWS, strict=True):
        removed = ~result["keep"][v]
        shown = 0.6 * palette(inputs["masks"][v])
        shown[removed] = (1, 0, 0)
        images = (
            palette(inputs["masks"][v]),
            palette(np.where(result["valid"][v], result["reconciled"][v], -1)),
            palette(result["rendered"][v]),
            shown,
        )
        for ax, image, title in zip(row, images, titles, strict=True):
            ax.imshow(image)
            ax.set_title(f"view {v}: {title}", fontsize=10)
            ax.set_axis_off()
    fig.savefig(out / "masks.jpg", dpi=90)
    plt.close(fig)


def main() -> None:
    """Print the tables and draw the bedroom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--kind", default="sam3", help="whose masks to draw")
    parser.add_argument("--drawn", nargs="*", help="variants in the bed figure")
    args = parser.parse_args()
    (scored,) = sorted(args.run.glob("eval-*"))
    run = read(f"{scored}:Déjà View")[0]
    names = [v["name"] for v in run["run"]["config"]["variants"]]
    runs = {n: (run, n) for n in names}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table(runs)
    floaters(runs, sorted(run["run"]["splits"]["dev"]["scenes"]), device)
    bed_figure({n: runs[n] for n in args.drawn or names}, args.run, device)
    mask_figure(args.run, args.kind, args.run)


if __name__ == "__main__":
    main()
