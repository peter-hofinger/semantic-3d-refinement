"""E102m: DMap's bundle adjustment and fusion against our best, on dev.

Reads scored `scene_eval` runs and prints per output the dev mean accuracy,
completeness, Chamfer, the share of pixels kept and the per-scene Chamfer. With
`--figures <stem>` it draws the bedroom: `<stem>_error.jpg`, views 18, 0, 12, 6 with
each drawn output's distance to the GT surface (white: removed), and
`<stem>_render.png`, the same clouds from shared cameras fixed by the ground truth.
Every output is lifted through its own cameras (DMap's refined f, c and k1 included)
and its own Sim(3).

  uv run python -m experiments.scripts.e102m_report --outputs \
      "our best=runs/<run>:MAP BA" "DMap=runs/<run>:DMap fusion" --figures <stem>
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102k_report import BEDROOM, SCORES, VIEWS, read
from src.analysis.scene_eval import SceneInputs, load_inputs
from src.analysis.scene_figures import render_figure
from src.refinement.cameras import Cameras, lift
from src.refinement.dmap import Rig, world_points


def cloud(
    run: dict, name: str, inputs: SceneInputs, scene: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return a variant's aligned points (V, H, W, 3) and which pixels it keeps."""
    index = [v["name"] for v in run["run"]["config"]["variants"]].index(name)
    log = run["run"]["splits"]["dev"]["scenes"][scene]["variants"][name]["log"]
    base = inputs.scene
    depth = torch.from_numpy(run["arrays"][f"{scene}/{index}"]).to(base.depth)
    moved = "rotation" in log
    rotation = torch.tensor(log["rotation"]).to(base.depth) if moved else base.rotation
    centre = torch.tensor(log["center"]).to(base.depth) if moved else base.center
    cameras = Cameras.from_centres(base.k, rotation, centre)
    if "intr" in log:
        intr = torch.tensor(log["intr"]).to(base.depth)
        world = world_points(Rig(intr, cameras.world_to_cam), depth)
    else:
        world = lift(depth, cameras)
    align = run["arrays"][f"{scene}/{index}/align"]
    points = world.double().cpu().numpy() @ align[:3, :3].T + align[:3, 3]
    return points, run["arrays"][f"{scene}/{index}/kept"]


def table(runs: dict) -> None:
    """Print each output's dev means, kept share and per-scene Chamfer."""
    scenes = sorted(next(iter(runs.values()))[0]["run"]["splits"]["dev"]["scenes"])
    head = " | ".join(s[:10] for s in scenes)
    print(f"| output | acc | comp | Chamfer | kept % | {head} |")
    print("|---" * (5 + len(scenes)) + "|")
    for label, (run, name) in runs.items():
        records = run["run"]["splits"]["dev"]["scenes"]
        assert sorted(records) == scenes, f"{label}: other scenes"
        values = np.array(
            [
                [records[s]["variants"][name]["headline"][k] for k in SCORES]
                for s in scenes
            ]
        )
        index = [v["name"] for v in run["run"]["config"]["variants"]].index(name)
        kept = 100 * np.mean(
            [run["arrays"][f"{s}/{index}/kept"].mean() for s in scenes]
        )
        mean = " | ".join(f"{x:.2f}" for x in values.mean(0))
        each = " | ".join(f"{x:.2f}" for x in values[:, 2])
        print(f"| {label} | {mean} | {kept:.0f} | {each} |")


def figures(runs: dict, stem: Path) -> None:
    """Draw the bedroom's error maps and renderings of the given outputs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clouds, errors, medians = {}, {}, {}
    for label, (run, name) in runs.items():
        inputs = load_inputs(run["run"]["config"], BEDROOM, device)
        points, kept = cloud(run, name, inputs, BEDROOM)
        tree = cKDTree(inputs.truth.points)
        distance = tree.query(points[kept], workers=-1)[0]
        error = np.full(kept.shape, np.nan)
        error[kept] = 100 * distance
        clouds[label] = (points, kept)
        errors[label] = error
        medians[label] = float(np.median(error[kept & inputs.truth.pixels]))
    fig, axes = plt.subplots(
        len(VIEWS),
        1 + len(runs),
        figsize=(3.6 * (1 + len(runs)), 11),
        layout="constrained",
    )
    for row, v in zip(axes, VIEWS, strict=True):
        row[0].imshow(inputs.views.images[v])
        row[0].set_ylabel(f"view {v}")
        for ax, error in zip(row[1:], errors.values(), strict=True):
            drawn = ax.imshow(error[v], "inferno", vmin=0, vmax=10)
    titles = ["image"] + [f"{n}\nmedian {m:.2f} cm" for n, m in medians.items()]
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(
        drawn, ax=axes[:, 1:], location="bottom", shrink=0.5, label="distance to GT, cm"
    )
    fig.savefig(f"{stem}_error.jpg", dpi=90)
    plt.close(fig)
    render_figure(inputs, clouds, (12, 6), stem.name, stem.parent)


def main() -> None:
    """Print the dev table and, with `--figures`, draw the bedroom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", nargs="+", required=True, help="label=run:variant")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--drawn", nargs="*", help="labels in the figures")
    args = parser.parse_args()
    runs = {k: read(v) for k, v in (item.split("=", 1) for item in args.outputs)}
    table(runs)
    if args.figures:
        figures({k: runs[k] for k in args.drawn or runs}, args.figures)


if __name__ == "__main__":
    main()
