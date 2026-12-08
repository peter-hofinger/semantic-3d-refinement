"""E102l: outputs on LoopMap's geometry against Déjà View's, per scene and the bedroom.

Reads scored `scene_eval` runs, prints per output the split's mean accuracy, completeness
and Chamfer and on how many scenes its Chamfer is below the first output's. On dev,
`--figure` also draws the bedroom's views 18, 0, 12, 6: each unfiltered output's distance
to the GT surface, every output lifted through its own backbone's cameras. `--render`
draws the same outputs' clouds from shared cameras fixed by the ground truth, as
`scene_figures.render_figure`: from above and from behind views 12 and 6.

  uv run python -m experiments.scripts.e102l_report --split val --outputs \
      "Déjà View=runs/<run>:<variant>" "LoopMap=runs/<run>:<variant>"
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.scripts.e102k_report import BEDROOM, SCORES, VIEWS, output, read
from src.analysis.scene_eval import load_inputs
from src.analysis.scene_figures import render_figure
from src.refinement.cameras import Cameras, lift


def table(runs: dict, split: str) -> None:
    """Print each output's split mean and its scenes below the first output's."""
    scores = {}
    for label, (run, name) in runs.items():
        scenes = run["run"]["splits"][split]["scenes"]
        scores[label] = {
            s: [v["variants"][name]["headline"][k] for k in SCORES]
            for s, v in scenes.items()
        }
    first = scores[next(iter(scores))]
    print(
        "| output | acc | comp | Chamfer | scenes below the first |\n|---|---|---|---|---|"
    )
    for label, by_scene in scores.items():
        assert by_scene.keys() == first.keys(), f"{label}: other scenes"
        mean = np.mean(list(by_scene.values()), axis=0)
        below = sum(by_scene[s][2] < first[s][2] for s in first)
        cells = " | ".join(f"{x:.2f}" for x in mean)
        print(f"| {label} | {cells} | {below} of {len(first)} |")


def figure(runs: dict, split: str, out: Path) -> None:
    """Draw per view the image and each output's distance to the GT surface, cm."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for label, (run, name) in runs.items():
        inputs = load_inputs(run["run"]["config"], BEDROOM, device)
        results[label] = output(run, split, BEDROOM, name, inputs)
    fig, axes = plt.subplots(
        len(VIEWS),
        1 + len(results),
        figsize=(3.6 * (1 + len(results)), 11),
        layout="constrained",
    )
    for row, v in zip(axes, VIEWS, strict=True):
        row[0].imshow(inputs.views.images[v])
        row[0].set_ylabel(f"view {v}")
        for ax, result in zip(row[1:], results.values(), strict=True):
            drawn = ax.imshow(result["error"][v], "inferno", vmin=0, vmax=10)
    titles = ["image"] + [
        f"{n}\nmedian {r['measures'][3]:.2f} cm" for n, r in results.items()
    ]
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(
        drawn, ax=axes[:, 1:], location="bottom", shrink=0.5, label="distance to GT, cm"
    )
    fig.savefig(out, dpi=90)
    plt.close(fig)


def render(runs: dict, out: Path) -> None:
    """Render each output's bedroom cloud, aligned onto the GT, from shared cameras."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clouds = {}
    for label, (run, name) in runs.items():
        inputs = load_inputs(run["run"]["config"], BEDROOM, device)
        base = inputs.scene
        result = output(run, "dev", BEDROOM, name, inputs)
        log = run["run"]["splits"]["dev"]["scenes"][BEDROOM]["variants"][name]["log"]
        moved = "rotation" in log
        rotation = (
            torch.tensor(log["rotation"]).to(base.depth) if moved else base.rotation
        )
        centre = torch.tensor(log["center"]).to(base.depth) if moved else base.center
        cameras = Cameras.from_centres(base.k, rotation, centre)
        world = lift(result["depth"], cameras).double().cpu().numpy()
        index = [v["name"] for v in run["run"]["config"]["variants"]].index(name)
        align = run["arrays"][f"{BEDROOM}/{index}/align"]
        clouds[label] = world @ align[:3, :3].T + align[:3, 3]
    render_figure(
        inputs, clouds, (12, 6), out.name.removesuffix("_render.png"), out.parent
    )


def main() -> None:
    """Print the split's table and, with `--figure`, draw the bedroom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "val"), required=True)
    parser.add_argument("--outputs", nargs="+", required=True, help="label=run:variant")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--render", type=Path, help="<name>_render.png (dev)")
    parser.add_argument("--drawn", nargs="*", help="labels in the figure (unfiltered)")
    args = parser.parse_args()
    runs = {k: read(v) for k, v in (item.split("=", 1) for item in args.outputs)}
    table(runs, args.split)
    if args.figure:
        figure({k: runs[k] for k in args.drawn or runs}, args.split, args.figure)
    if args.render:
        render({k: runs[k] for k in args.drawn or runs}, args.render)


if __name__ == "__main__":
    main()
