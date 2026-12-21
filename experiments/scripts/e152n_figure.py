"""E152n's Table 1 figure from runs/e152n: raw backbone, PanSt3R v2 and ours, and the truth.

Rows: the backbone of our best refined arm raw (the same frozen labels on its points),
PanSt3R v2, ours (that backbone + ResDBA v2), the ground truth. "Best" is the refined
arm with the lower dev Chamfer in `table1_dev.json`, fixed before the figure is drawn.
Columns: image colour, class and instance colours of the room, and a close-up of the
monitors in class colours (E152m's close camera), where naming shows. Every cloud is the
exported `.ply` (after the protocol's Sim(3) onto the truth), so the figure shows what
was scored. Debug figure on the dev office 7b6477cb95: the presentation bedroom is
Hypersim, which is not in this table.

`uv run python -m experiments.scripts.e152n_figure`
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e152k_som import up_of
from experiments.scripts.e152m_figures import (
    CUT,
    cameras,
    named_colours,
    palette,
    read_ply,
    render,
)
from experiments.scripts.e152n_table1 import OUT, ROOT
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import gt_geometry

SCENE = "7b6477cb95"
FIGURE = Path("experiments/figures/e152n_table1_comparison.png")
REFINED = {"2 dv resdba": "1 dv raw", "4 loopmap resdba": "3 loopmap raw"}


def cloud_of(arm: str) -> dict:
    """An arm's exported cloud with each point's class name."""
    tag = f"{SCENE}__{arm.replace(' ', '_')}"
    cloud = read_ply(OUT / "ply" / f"{tag}.ply")
    known = json.loads((OUT / "lists" / f"{tag}.json").read_text())["classes"]
    cloud["names"] = [known[c] if c >= 0 else None for c in cloud["class"].tolist()]
    return cloud


def truth_cloud(views: Views, gt: GroundTruth) -> dict:
    """The true points of every valid pixel with their benchmark names and ids."""
    valid = gt.depth > 0
    names = benchmark(gt.classes, *vocabulary())
    ids = gt.instance_ids[valid].astype(np.int64)
    return {
        "points": gt_geometry(views, gt).world_points()[valid].astype(np.float64),
        "rgb": views.images[valid] / 255,
        "instance": ids,
        "names": [names.get(i) for i in ids.tolist()],
        "monitor": [i for i, n in names.items() if n == "monitor"],
    }


def main() -> None:
    """Draw the 4 x 4 grid and save it."""
    table = json.loads((OUT / "table1_dev.json").read_text())
    ours = min(REFINED, key=lambda a: table["means"][a]["chamfer"])
    raw = REFINED[ours]
    views = Views.load(ROOT / SCENE / f"{STEM}.npz")
    truth = truth_cloud(views, GroundTruth.load(ROOT / SCENE / f"gt_{STEM}.npz"))
    score = json.loads((OUT / "score" / "dev" / f"{SCENE}.json").read_text())["arms"]
    rows = {
        f"{raw} (raw backbone)": cloud_of(raw),
        "5 panst3r (PanSt3R v2)": cloud_of("5 panst3r"),
        f"{ours} (ours)": cloud_of(ours),
        "ground truth": truth,
    }
    up = up_of(views.cam_to_world)
    forward = views.cam_to_world[:, :3, 2].mean(0)
    forward -= (forward @ up) * up
    forward /= np.linalg.norm(forward)
    focus = truth["points"][np.isin(truth["instance"], truth["monitor"])].mean(0)
    room, close = cameras(truth["points"], up, forward, focus)
    floor, ceiling = np.percentile(truth["points"] @ up, [2, 98])
    cut = floor + CUT * (ceiling - floor)
    columns = (
        ("image colour, room", room, "rgb"),
        ("class, room", room, "class"),
        ("instance, room", room, "instance"),
        ("class, close-up of the monitors", close, "class"),
    )
    fig, axes = plt.subplots(4, 4, figsize=(17, 13))
    for r, (label, cloud) in enumerate(rows.items()):
        below = cloud["points"] @ up < cut
        colours = {
            "rgb": cloud["rgb"],
            "class": named_colours(cloud["names"]),
            "instance": palette(cloud["instance"], 2),
        }
        for c, (title, cam, kind) in enumerate(columns):
            ax = axes[r, c]
            ax.imshow(render(cloud["points"][below], colours[kind][below], cam))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11)
        text = label
        if not label.startswith("ground"):
            s = score[label.split(" (")[0]]
            text += (
                f"\nChamfer {s['chamfer']:.2f} cm"
                f"\nPQ things {s['pq_th']:.3f}, mIoU {s['miou']:.3f}"
            )
        axes[r, 0].set_ylabel(text.replace(" (", "\n("), fontsize=9)
    fig.suptitle(
        "E152n, ScanNet++ dev office 7b6477cb95 (debug figure, not the presentation"
        " bedroom): each cloud after the protocol's Sim(3) onto the truth, same cameras,"
        " points above 80 % of the room height removed.\nClass colours shared by name"
        " across rows, instance colours arbitrary per row, light gray = no label.\n"
        "Look at: the desk clutter (geometry), the floor (gray = unlabelled in ours) and"
        " the monitors in the close-up (ours: class tv, truth and PanSt3R: monitor).",
        fontsize=11,
    )
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
