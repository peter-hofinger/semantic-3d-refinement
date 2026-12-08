"""E102k: Déjà View against bundle-adjusted outputs, per scene and on the bedroom.

Reads scored runs of `scene_eval --dense-ba` and measures on their outputs (depths,
cameras, alignments) the eval's accuracy, completeness and Chamfer, the median distance
of the points to the GT surface and their share beyond 10 cm; the last output is
compared with the first one scene by scene. On dev it also draws the bedroom's views
18, 0, 12, 6: each output's error and the log-depth between the last and the first.

  uv run python -m experiments.scripts.e102k_report --split val --outputs \
      "E102i=runs/<run>:<variant>" "E102k=runs/<run>:<variant>"
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial import cKDTree

from src.analysis.scene_eval import SceneInputs, load_inputs
from src.analysis.scene_figures import DIVERGING
from src.refinement.cameras import Cameras, lift

DEJAVIEW = "Déjà View (all pixels)"
BEDROOM, VIEWS = "ai_006_007_cam_00", (18, 0, 12, 6)
SCORES = ("accuracy_cm", "completeness_cm", "chamfer_cm")
TIE_CM = 0.005  # Chamfer closer than this prints the same: a tie
FIGURE = Path("experiments/figures/e102k_bedroom_views.jpg")


def read(source: str) -> tuple[dict, str]:
    """Return the run (record and arrays) and variant of `folder:variant`."""
    folder, variant = source.split(":", 1)
    run = yaml.safe_load((Path(folder) / "run.yaml").read_text())
    arrays = np.load(Path(folder) / "results.npz")
    return {"run": run, "arrays": arrays}, variant


def output(run: dict, split: str, scene: str, name: str, inputs: SceneInputs) -> dict:
    """Return a variant's aligned points, depth and the five measures."""
    names = [v["name"] for v in run["run"]["config"]["variants"]]
    i = names.index(name)
    record = run["run"]["splits"][split]["scenes"][scene]["variants"][name]
    log, base = record["log"], inputs.scene
    depth = torch.from_numpy(run["arrays"][f"{scene}/{i}"]).to(base.depth)
    moved = "rotation" in log
    rotation = torch.tensor(log["rotation"]).to(base.depth) if moved else base.rotation
    centre = torch.tensor(log["center"]).to(base.depth) if moved else base.center
    world = lift(depth, Cameras.from_centres(base.k, rotation, centre))
    align = run["arrays"][f"{scene}/{i}/align"]
    points = world.double().cpu().numpy() @ align[:3, :3].T + align[:3, 3]
    distance = cKDTree(inputs.truth.points).query(points.reshape(-1, 3), workers=-1)[0]
    error = 100 * distance.reshape(points.shape[:3])
    valid = error[inputs.truth.pixels]
    measures = [record["headline"][k] for k in SCORES]
    measures += [float(np.median(valid)), 100 * float((valid > 10).mean())]
    return {"depth": depth, "error": error, "measures": measures}


def table(rows: dict, split: str) -> None:
    """Print one row per (output, scene) and the split's mean."""
    head = "acc | comp | Chamfer | median err | >10 cm %"
    print(f"\n| output | scene | {head} |\n|---|---|---|---|---|---|---|")
    for name, scenes in rows.items():
        for scene, values in [*scenes.items(), (f"{split} mean", None)]:
            numbers = values or np.mean(list(scenes.values()), axis=0)
            cells = " | ".join(f"{x:.2f}" for x in numbers)
            print(f"| {name} | {scene[:10]} | {cells} |")


def compare(rows: dict, new: str, base: str) -> None:
    """Print how many scenes `new` is lower or tied on, against `base`."""
    for at, what, tie in ((2, "Chamfer cm", TIE_CM), (4, ">10 cm %", TIE_CM)):
        d = np.array([rows[new][s][at] - rows[base][s][at] for s in rows[base]])
        print(
            f"{new} minus {base}, {what}: mean {d.mean():+.3f}, median "
            f"{np.median(d):+.3f}, std {d.std():.3f}, lower {(d <= -tie).sum()}, tied "
            f"{(np.abs(d) < tie).sum()}, higher {(d >= tie).sum()} of {len(d)}"
        )


def views_figure(results: dict, inputs: SceneInputs, out: Path) -> None:
    """Draw per view the image, each output's error and the last depth over the first."""
    names = list(results)
    first, last = names[1], names[-1]
    change = 100 * (results[last]["depth"].log() - results[first]["depth"].log())
    columns = [
        "image",
        *[f"error {n}, cm" for n in names],
        f"log-depth {last} - {first}, %\n(red: farther)",
    ]
    fig, axes = plt.subplots(
        len(VIEWS), len(columns), figsize=(3.6 * len(columns), 11), layout="constrained"
    )
    for row, v in zip(axes, VIEWS, strict=True):
        row[0].imshow(inputs.views.images[v])
        row[0].set_ylabel(f"view {v}")
        for ax, name in zip(row[1:-1], names, strict=True):
            error = ax.imshow(results[name]["error"][v], "inferno", vmin=0, vmax=10)
        moved = row[-1].imshow(
            change[v].cpu(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -5, 5)
        )
    for ax, title in zip(axes[0], columns, strict=True):
        ax.set_title(title, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(error, ax=axes[:, 1:-1], location="bottom", shrink=0.5)
    fig.colorbar(moved, ax=axes[:, -1], location="bottom")
    fig.savefig(out, dpi=90)
    plt.close(fig)
    for name in names:
        shares = [100 * (results[name]["error"][v] > 10).mean() for v in VIEWS]
        cells = ", ".join(
            f"view {v} {s:.2f}" for v, s in zip(VIEWS, shares, strict=True)
        )
        print(f"bedroom {name}, pixels beyond 10 cm, %: {cells}")


def main() -> None:
    """Print the split's table and comparison; on dev also draw the bedroom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "val"), required=True)
    parser.add_argument("--outputs", nargs="+", required=True, help="label=run:variant")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sources = dict(item.split("=", 1) for item in args.outputs)
    runs = {label: read(source) for label, source in sources.items()}
    first = next(
        run
        for run, _ in runs.values()
        if any(v["name"] == DEJAVIEW for v in run["run"]["config"]["variants"])
    )
    runs = {"Déjà View": (first, DEJAVIEW)} | runs
    rows = {label: {} for label in runs}
    for scene in first["run"]["splits"][args.split]["scenes"]:
        inputs = load_inputs(first["run"]["config"], scene, device)
        results = {
            label: output(run, args.split, scene, name, inputs)
            for label, (run, name) in runs.items()
        }
        for label, result in results.items():
            rows[label][scene] = result["measures"]
        if scene == BEDROOM:
            views_figure(results, inputs, FIGURE)
    table(rows, args.split)
    labels = list(sources)
    if len(labels) > 1:
        compare(rows, labels[-1], labels[0])


if __name__ == "__main__":
    main()
