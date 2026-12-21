"""E152n-p's comparison figures: backbones raw and refined, PanSt3R v2, the truth.

Columns: image colour, class and instance colours of the room, and a class close-up.
Every arm's cloud is its exported `.ply` (after the protocol's Sim(3) onto the truth),
so the figure shows what was scored; one camera pair per figure, points above 80 % of
the room height removed so the ceiling does not hide the room.

- `e152n`: ScanNet++ dev office 7b6477cb95 (debug); rows: the raw backbone of the
  refined arm with the lower dev Chamfer, PanSt3R v2, that refined arm, the truth;
  close-up on the monitors.
- `e152o`: ScanNet++ val (debug: no ScanNet++ scene is a presentation scene); the scene
  is fixed by E152o's rule, the val scene whose Chamfer difference PanSt3R - (Déjà
  View + ResDBA) is the median (lower middle) of the 20; rows Déjà View raw, PanSt3R
  v2, Déjà View + ResDBA, LoopMap raw, the truth; close-up on the largest true object.
- `e152p`: the presentation bedroom ai_006_007 (Hypersim dev, not in Table 2), same
  rows and close-up rule, PanSt3R with the NYU40 prompts.

`uv run python -m experiments.scripts.e152n_figure <e152n|e152o|e152p>`
"""

import json
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e152k_som import up_of
from experiments.scripts.e152m_figures import (
    CUT,
    cameras,
    named_colours,
    palette,
    read_ply,
    render,
)
from experiments.scripts.e152n_table1 import Data, dataset, scenes_of
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import gt_geometry

FIGURES = Path("experiments/figures")
REFINED = {"2 dv resdba": "1 dv raw", "4 loopmap resdba": "3 loopmap raw"}
ROWS = {
    "1 dv raw": "Déjà View raw",
    "5 panst3r": "PanSt3R v2",
    "2 dv resdba": "Déjà View + ResDBA v2",
    "3 loopmap raw": "LoopMap raw",
}
LOOK = {
    "e152o": "Look at: the side walls (PanSt3R's points spread off them), the chairs"
    " round the table (green = chair in every row) and the floor, gray or wall-coloured"
    " in every predicted row: no method names it floor here (truth: olive).",
    "e152p": "Look at: PanSt3R's floor and left wall, which break into ray-like streaks"
    " (Chamfer 27 cm), against the straight walls of the other rows; the bed's points"
    " (gold) scattered into the room in every predicted row; the close-up sits inside"
    " the bed, where the truth is one gold surface.",
}


def cloud_of(data: Data, scene: str, arm: str) -> dict:
    """An arm's exported cloud with each point's class name."""
    tag = f"{scene}__{arm.replace(' ', '_')}"
    cloud = read_ply(data.out / "ply" / f"{tag}.ply")
    known = json.loads((data.out / "lists" / f"{tag}.json").read_text())["classes"]
    cloud["names"] = [known[c] if c >= 0 else None for c in cloud["class"].tolist()]
    return cloud


def truth_cloud(data: Data, views: Views, gt: GroundTruth) -> dict:
    """The true points of every valid pixel with their evaluated names and ids."""
    valid = gt.depth > 0
    names = data.names(gt.classes)
    ids = gt.instance_ids[valid].astype(np.int64)
    return {
        "points": gt_geometry(views, gt).world_points()[valid].astype(np.float64),
        "rgb": views.images[valid] / 255,
        "instance": ids,
        "names": [names.get(i) for i in ids.tolist()],
    }


def median_scene(data: Data) -> str:
    """E152o's figure rule: the median (lower middle) PanSt3R - DV + ResDBA Chamfer."""
    scenes = scenes_of(data, "val")
    arms = {
        s: json.loads((data.out / "score" / "val" / f"{s}.json").read_text())["arms"]
        for s in scenes
    }
    gap = {
        s: a["5 panst3r"]["chamfer"] - a["2 dv resdba"]["chamfer"]
        for s, a in arms.items()
    }
    order = sorted(scenes, key=gap.get)
    return order[(len(order) - 1) // 2]


def largest_object(truth: dict, things: frozenset[str]) -> np.ndarray:
    """The centre of the true thing object with the most pixels."""
    named = np.array([n in things and n not in STUFF for n in truth["names"]])
    ids, counts = np.unique(truth["instance"][named], return_counts=True)
    biggest = ids[np.argmax(counts)]
    return truth["points"][truth["instance"] == biggest].mean(0)


def setup(which: str) -> tuple[Data, str, str, dict[str, str], str]:
    """Dataset, split, scene, rows (arm: label) and close-up target of one figure."""
    if which == "e152n":
        data = dataset("scannetpp")
        table = json.loads((data.out / "table1_dev.json").read_text())
        ours = min(REFINED, key=lambda a: table["means"][a]["chamfer"])
        rows = {
            REFINED[ours]: "raw backbone",
            "5 panst3r": "PanSt3R v2",
            ours: "ours",
        }
        return data, "dev", "7b6477cb95", rows, "monitors"
    if which == "e152o":
        data = dataset("scannetpp")
        return data, "val", median_scene(data), ROWS, "largest true object"
    assert which == "e152p", which
    return dataset("hypersim"), "dev", "ai_006_007_cam_00", ROWS, "largest true object"


def caption(which: str, scene: str) -> str:
    """What the figure is, how it was drawn and what to look at."""
    if which == "e152n":
        return (
            "E152n, ScanNet++ dev office 7b6477cb95 (debug figure, not the presentation"
            " bedroom): each cloud after the protocol's Sim(3) onto the truth, same"
            " cameras, points above 80 % of the room height removed.\nClass colours"
            " shared by name across rows, instance colours arbitrary per row, light"
            " gray = no label.\nLook at: the desk clutter (geometry), the floor (gray ="
            " unlabelled in ours) and the monitors in the close-up (ours: class tv,"
            " truth and PanSt3R: monitor)."
        )
    where = (
        f"E{which[1:]}, ScanNet++ val scene {scene} (debug figure; chosen by the"
        " pre-registered rule: median Chamfer gap PanSt3R - Déjà View + ResDBA)"
        if which == "e152o"
        else f"E{which[1:]}, Hypersim bedroom {scene} (presentation scene; a dev"
        " scene, not in Table 2's val numbers)"
    )
    return (
        f"{where}: each cloud after the protocol's Sim(3) onto the truth, same cameras,"
        " points above 80 % of the room height removed.\nClass colours shared by name"
        " across rows, instance colours arbitrary per row, light gray = no label;"
        " close-up on the largest true object.\n" + LOOK[which]
    )


def main() -> None:
    """Draw one figure's grid and save it."""
    which = sys.argv[1]
    data, split, scene, rows, target = setup(which)
    folder = data.folder(split, scene)
    views = Views.load(folder / f"{STEM}.npz")
    truth = truth_cloud(data, views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
    score = json.loads((data.out / "score" / split / f"{scene}.json").read_text())
    clouds = {
        f"{label} ({arm})": cloud_of(data, scene, arm) for arm, label in rows.items()
    }
    clouds["ground truth"] = truth
    up = up_of(views.cam_to_world)
    forward = views.cam_to_world[:, :3, 2].mean(0)
    forward -= (forward @ up) * up
    forward /= np.linalg.norm(forward)
    if target == "monitors":
        monitor = [n == "monitor" for n in truth["names"]]
        focus = truth["points"][np.array(monitor)].mean(0)
    else:
        focus = largest_object(truth, data.things)
    room, close = cameras(truth["points"], up, forward, focus)
    floor, ceiling = np.percentile(truth["points"] @ up, [2, 98])
    cut = floor + CUT * (ceiling - floor)
    columns = (
        ("image colour, room", room, "rgb"),
        ("class, room", room, "class"),
        ("instance, room", room, "instance"),
        (f"class, close-up of the {target}", close, "class"),
    )
    fig, axes = plt.subplots(len(clouds), 4, figsize=(17, 3.25 * len(clouds)))
    for r, (label, cloud) in enumerate(clouds.items()):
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
        text = label.replace(" (", "\n(")
        if not label.startswith("ground"):
            s = score["arms"][label.split(" (")[-1][:-1]]
            text += (
                f"\nChamfer {s['chamfer']:.2f} cm"
                f"\nPQ things {s['pq_th']:.3f}, mIoU {s['miou']:.3f}"
            )
        axes[r, 0].set_ylabel(text, fontsize=9)
    text = "\n".join(
        textwrap.fill(line, 190) for line in caption(which, scene).split("\n")
    )
    fig.suptitle(text, fontsize=11)
    fig.tight_layout()
    names = {"e152n": "e152n_table1_comparison", "e152o": "e152o_scannetpp_val"}
    out = FIGURES / f"{names.get(which, 'e152p_hypersim_ood')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(out, scene)


if __name__ == "__main__":
    main()
