"""E146a: what refined geometry adds to our own labels, read as objects and as points.

mIoU and PQ compare labels pixel by pixel, so they cannot see where a point lies. Here
the labels of a room stay fixed, voted on Déjà View (E158, E145a), and only the points
under them change. Two scores see the points, after one Sim(3) onto the truth:

- the reader (E130, E152e's exact rule): how many, how large and how far apart the
  objects of the labelled cloud are, mean relative accuracy in percent;
- the label scores within 5 cm (E158l's `strict` rule): a pixel is right only if its
  label is and its point lies within 5 cm of the true surface.

Labels: SAM 3's names, the probe's, and the true labels as the control that shows what
the points alone cost. *own*: labels by the probe, voted on the geometry they are read on.

`uv run python -m experiments.scripts.e146a_labels_on_geometry <run|table|figure>
<dev|val>` writes runs/e146a/<scene>.json, prints means with paired differences to Déjà
View and draws them.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from scipy.stats import binomtest

from experiments.scripts import e152n_table1 as t1
from experiments.scripts import e158l_protocols as protocols
from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e145a_surface_names import SAM3, path_of, scenes_in
from experiments.scripts.e152e_alignment import read
from experiments.scripts.e158_surface import context, data_of, folder_of, geometry_of
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import nearest
from src.loaders.ground_truth import GroundTruth
from src.panoptic_surface import pinholes, surface
from src.segmentation.base import Segmentation

OUT = Path("runs/e146a")
FIGURE = Path("experiments/figures/e146a_labels_on_geometry.jpg")
DV, V02, TRUE = "Déjà View", "Déjà View + ResDBA v0.2", "true points"
POINTS = (DV, V02, "Déjà View + EB", "LoopMap", "LoopMap + EB", TRUE)
OWN = tuple(p for p in POINTS if p not in (DV, V02, TRUE))
LABELS = {SAM3: SAM3, "probe": "things"}  # E145a's file names
KEYS = ("overall", "count", "size", "distance", "miou", "pq_th", "pq_agnostic")
WORKERS = 6


def points_of(scene: str, split: str, name: str, ctx: dict) -> np.ndarray | None:
    """An arm's points (V, H, W, 3) in the true frame; None if it was never solved."""
    if name == TRUE:
        return ctx["sc"].points
    if name == V02:
        out = data_of(scene).out
        if not (out / "geometry" / "dv" / f"{scene}.npz").is_file():
            return None
        geometry = t1.refined_geometry("dv", scene, out)
    else:
        geometry = geometry_of(scene, split, name)
    points = surface(*pinholes(geometry))[0].numpy()
    return t1.onto_truth(points, ctx["sc"].points, ctx["valid"])


def scored(seg: Segmentation, points: np.ndarray, ctx: dict) -> dict[str, float]:
    """The reader's three answers and the label scores within 5 cm."""
    sc, names = ctx["sc"], ctx["data"].names(seg.classes)
    strict = read((seg.instance_ids, names), sc, points, ctx["valid"], {})["strict"]
    means = t1.reader_means(strict)
    off = nearest(sc.cloud.points, points[sc.cloud.pixels])[0] > protocols.NEAR
    ids = seg.instance_ids[sc.cloud.pixels].astype(np.int64)
    near = protocols.scores(sc.cloud, ids, names, seg.scores, sc.evaluated, off)
    return {k.removeprefix("strict "): v for k, v in means.items()} | near


def room(scene: str, split: str) -> str:
    """Every pair of labels and points of one room."""
    torch.set_num_threads(2)
    ctx = context(scene, split)
    gt = GroundTruth.load(folder_of(scene, split) / f"gt_{STEM}.npz")
    labels = {k: Segmentation.load(path_of(scene, DV, f)) for k, f in LABELS.items()}
    labels["true"] = Segmentation(gt.instance_ids, dict(gt.classes))
    out: dict = {"git": git_hash(), "arms": {}}
    for name in POINTS:
        points = points_of(scene, split, name, ctx)
        if points is None:
            continue
        for kind, seg in labels.items():
            out["arms"][f"{name} | {kind}"] = scored(seg, points, ctx)
        own = path_of(scene, name, "things")
        if name in OWN and own.is_file():
            seg = Segmentation.load(own)
            out["arms"][f"{name} | own"] = scored(seg, points, ctx)
    perfect = out["arms"][f"{TRUE} | true"]
    assert all(np.isnan(v) or v in {1, 100} for v in perfect.values()), perfect
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{scene}.json").write_text(json.dumps(out, indent=1))
    return scene


def run(split: str) -> None:
    """Every room without a result, in parallel."""
    todo = [s for s in scenes_in(split) if not (OUT / f"{s}.json").is_file()]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for scene in pool.map(room, todo, [split] * len(todo)):
            print(scene, flush=True)


def paired(new: np.ndarray, old: np.ndarray) -> str:
    """Mean difference with its standard error, rooms up / down and the sign test."""
    d = (new - old)[np.isfinite(new - old)]
    up, down = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(up, up + down).pvalue if up + down else 1.0
    return (
        f"{d.mean():+.3f} ({d.std(ddof=1) / len(d) ** 0.5:.3f}) {up}/{down} p {p:.3f}"
    )


def table(split: str) -> None:
    """Means over rooms; reader and PQ things within 5 cm against Déjà View's points."""
    for name in ("scannetpp", "hypersim"):
        scenes = t1.scenes_of(t1.dataset(name), split)
        rows = [json.loads((OUT / f"{s}.json").read_text())["arms"] for s in scenes]
        print(
            f"\n{name} {split} ({len(rows)}) | {' | '.join(KEYS)} | d overall | d pq_th"
        )
        for arm in rows[0]:
            kind = arm.split(" | ")[1]
            base = f"{DV} | {'probe' if kind == 'own' else kind}"
            if not all(arm in r for r in rows):
                continue
            got, old = (
                np.array([[r[a][k] for k in KEYS] for r in rows]) for a in (arm, base)
            )
            cells = [
                f"{x:.1f}" if i < 4 else f"{x:.3f}"
                for i, x in enumerate(np.nanmean(got, 0))
            ]
            gains = [paired(got[:, k], old[:, k]) for k in (0, 5)]
            print(f"{arm} | {' | '.join([*cells, *gains])}")


def figure(split: str) -> None:
    """Both scores over the points, per kind of label, with standard errors."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    shown = {"true": "0.45", "probe": "tab:blue", SAM3: "tab:orange"}
    panels = {"overall": "object reader (%)", "pq_th": "PQ things within 5 cm"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for column, name in enumerate(("scannetpp", "hypersim")):
        scenes = t1.scenes_of(t1.dataset(name), split)
        rows = [json.loads((OUT / f"{s}.json").read_text())["arms"] for s in scenes]
        for ax, (key, title) in zip(axes[:, column], panels.items(), strict=True):
            for kind, colour in shown.items():
                x = np.array([[r[f"{p} | {kind}"][key] for p in POINTS] for r in rows])
                error = np.nanstd(x, 0, ddof=1) / len(x) ** 0.5
                ax.errorbar(
                    range(len(POINTS)), np.nanmean(x, 0), error, color=colour,
                    marker="o", capsize=3, label=f"{kind} labels",
                )  # fmt: skip
            ax.set_ylabel(title)
        axes[0, column].set_title(f"{name} {split}, {len(rows)} rooms")
        axes[1, column].set_xticks(
            range(len(POINTS)), [p.replace("Déjà View", "DV") for p in POINTS],
            rotation=25, ha="right",
        )  # fmt: skip
    axes[0, 0].legend(frameon=False)
    fig.suptitle("The same labels on different points: what better points add")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=130)


def main() -> None:
    """Run one command on one split."""
    command, split = sys.argv[1:]
    assert split in {"dev", "val"}, f"{split}: test is not read"
    {"run": run, "table": table, "figure": figure}[command](split)


if __name__ == "__main__":
    main()
