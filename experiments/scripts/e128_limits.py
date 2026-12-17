"""E128w: is ResDBA limited by its anchor, its matches or the pixels without matches.

`solve` splits each tuning scene's Chamfer distance over its pixels. A true pixel carries
half of two distances, of its refined point to the true surface and of its true point to
the refined surface; their mean over all pixels is the Chamfer distance, so the parts add
up. A pixel has a match if one within 2 px of the truth starts at most 8 px away, which
is the spacing of the matches. Every 8th pixel is queried.
`draw` shows the sweep from the backbone alone to the matches alone, and the oracles.

`uv run python -m experiments.scripts.e128_limits solve|draw`
"""

import json
import statistics
import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt

from experiments.scripts.e128_slides import (
    BACKBONES,
    BLUE,
    GRAY,
    INK,
    ORANGE,
    RUNS,
    bare,
    save,
)

PARTS = RUNS / "limits.json"
REACH = 8  # px
SWEEP = {
    "match_0": "matches\noff",
    "match_001": "matches\nx 0.01",
    "match_01": "matches\nx 0.1",
    "v2": "ours",
    "anchor_01": "anchor\nx 0.1",
    "anchor_001": "anchor\nx 0.01",
    "anchor_0": "anchor\noff",
}
HALL = "ai_047_008"  # 20 cm off before and after, with any matches
LADDER = {
    "raw": "No refinement",
    "match_0": "Matches off",
    "anchor_0": "Anchor off",
    "v2": "ResDBA",
    "clean": "No wrong matches*",
    "exact": "... and exact*",
}
STATES = {"raw": "No refinement", "v2": "ResDBA", "exact": "Perfect matches"}


def solve() -> None:
    """Split the Chamfer distance of every tuning scene into matched and unmatched pixels."""
    import torch  # noqa: PLC0415 - `draw` needs no GPU code
    from scipy.ndimage import maximum_filter  # noqa: PLC0415
    from scipy.spatial import cKDTree  # noqa: PLC0415

    from experiments.scripts import e128_upgrade as run  # noqa: PLC0415

    table = run.arms(run.CONFIG, ["v2", "exact"])
    rows = []
    for folder in [*run.scene_folders("dev"), *run.scene_folders("train")]:
        scene = run.load(folder)
        for name, (start, rig) in scene.starts.items():
            match = run.corrected(scene, scene.matches[name], exact=False)
            kept = len(match) / len(scene.matches[name])
            seed = np.zeros(scene.pixels.shape, bool)
            u, v = match.uv_i.cpu().numpy().T
            seed[match.view_i.cpu().numpy(), v, u] = True
            near = maximum_filter(seed, (1, 2 * REACH + 1, 2 * REACH + 1))[
                scene.pixels
            ][:: run.EVERY]
            row = {
                "scene": scene.name,
                "backbone": name,
                "matched": float(near.mean()),
                "kept": kept,
            }
            for state in STATES:
                with torch.no_grad():
                    cameras, depth = (
                        (rig, start)
                        if state == "raw"
                        else run.solved(scene, name, table[state], true_k=False)
                    )
                points = run.aligned(scene, cameras, depth)
                there = scene.tree.query(points[:: run.EVERY], workers=8)[0]
                back = cKDTree(points).query(scene.truth[:: run.EVERY], workers=8)[0]
                share = 50 * (there + back) / len(there)
                row[state] = [float(share[near].sum()), float(share[~near].sum())]
            rows.append(row)
            print(row, flush=True)
    PARTS.write_text(json.dumps(rows))


def tuning() -> list[dict]:
    """Scores of the 15 tuning scenes of Hypersim."""
    paths = [p for s in ("dev", "train") for p in (RUNS / "upgrade" / s).glob("*.json")]
    rows = [json.loads(p.read_text()) | {"scene": p.stem} for p in sorted(paths)]
    assert len(rows) == 15, len(rows)
    return rows


def draw() -> None:
    """Draw the sweep of the weights beside the split of the remaining error."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 5.4), width_ratios=(1.45, 1)
    )
    figure.subplots_adjust(left=0.05, right=0.985, top=0.74, bottom=0.21, wspace=0.34)
    rows = tuning()
    for (name, label), color in zip(BACKBONES.items(), (BLUE, ORANGE), strict=True):
        means = [statistics.mean(r[arm][name]["cm"] for r in rows) for arm in SWEEP]
        raw = statistics.mean(r["raw"][name]["cm"] for r in rows)
        left.axhline(raw, color=color, ls=(0, (4, 3)), lw=1.3)
        below = (0, 1, 6) if name == "dejaview_k16" else (3, 4, 5)
        left.plot(means, "o-", color=color, lw=2.6, ms=8)
        for x, value in enumerate(means):
            left.annotate(
                f"{value:.2f}", (x, value), (0, -21 if x in below else 9), textcoords="offset points",
                ha="center", fontsize=12, bbox={"fc": "white", "ec": "none", "pad": 0.6},
            )  # fmt: skip
        left.annotate(
            f"{label}, unrefined {raw:.2f}", (6.45, raw), (0, 5 if name == "dejaview_k16" else -15),
            textcoords="offset points", ha="right", fontsize=12, color=color,
        )  # fmt: skip
    left.set_xticks(range(len(SWEEP)), SWEEP.values())
    left.set(xlim=(-0.5, 6.5), ylim=(2.6, 4.0), yticks=(3, 3.5, 4))
    left.set_title("Trust: backbone alone ← → matches alone", loc="left", fontsize=16)
    bare(left, grid="y")
    for at, (arm, _) in enumerate(LADDER.items()):
        lost, kept = (
            sum(
                statistics.mean(r[arm][b]["cm"] for b in BACKBONES)
                for r in rows
                if (HALL in r["scene"]) == hall
            )
            / len(rows)
            for hall in (True, False)
        )
        right.barh(at, kept, 0.86, color=ORANGE if arm == "v2" else BLUE)
        right.barh(at, lost, 0.86, left=kept + 0.015, color=GRAY)
        for x, value in ((kept / 2, kept), (kept + lost / 2, lost)):
            right.text(x, at, f"{value:.2f}", color="white", ha="center", va="center")
        right.text(kept + lost + 0.06, at, f"{kept + lost:.2f}", va="center")
    right.set_yticks(range(len(LADDER)), LADDER.values())
    right.invert_yaxis()
    right.set(xticks=[], xlim=(0, 3.8))
    right.set_title("Mean error (cm), both backbones", loc="left", fontsize=16)
    right.text(
        0, 5.75, "Gray: share of one failed hall (ai_047_008)", fontsize=12, color=INK
    )
    bare(right)
    right.spines["bottom"].set_visible(False)
    figure.text(0.05, 0.91, TITLE, fontsize=20, fontweight="bold", color=BLUE)
    figure.text(0.05, 0.03, NOTE, fontsize=10.5, color=GRAY)
    save(figure, "e128_backup_limits")


TITLE = "On average ResDBA needs both sources; perfect matches would gain only 0.2 cm"
NOTE = (
    "Chamfer distance, mean over the 15 Hypersim tuning scenes with 20 views. Matches off: edge "
    "snapping only. Anchor off: the pose prior stays; without it too, the mean is 5.48 cm.\n"
    "* Oracles that read the ground truth: matches more than 2 px off are dropped, then the others "
    "are moved to their true pixels."
)

if __name__ == "__main__":
    {"solve": solve, "draw": draw}[sys.argv[1]]()
