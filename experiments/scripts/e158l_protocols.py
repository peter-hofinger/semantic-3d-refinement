"""E158l: what the filter costs the labels under four rules of scoring.

`uv run python -m experiments.scripts.e158l_protocols <run|more|table|draw>`, dev only.

The team's scorer compares label i with the truth at pixel i, so it measures the
segmentation and not where the points lie. A dropped pixel is then a miss, although the
filter may have removed a point that hung in the air. Four rules, each for the cloud of
all pixels and for the filtered one, for E152n's lifted masks and for ours:

- `pixel`: the team's rule; a dropped pixel is unlabelled.
- `lookup`: a dropped pixel takes the label of the nearest kept point.
- `surface`: every true point takes the label of the nearest predicted point within
  `NEAR`, else none. Points in the air neither help nor hurt.
- `strict`: a pixel counts as right only if its point is within `NEAR` of the true
  surface. Otherwise the pixel is a miss and its label a false positive.

`more` adds PanSt3R v2 on its own points (ScanNet++, its far points cut), how far the
dropped points lie from the true surface, and mIoU pooled over a split as in E134a.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.scripts import e134a_naming
from experiments.scripts import e152n_table1 as t1
from experiments.scripts import e158_surface as e
from src.evaluation.labeled import (
    NONE,
    LabeledCloud,
    align_output,
    label_metrics,
    mean,
    nearest,
)
from src.loaders import Views
from src.panoptic_surface import Settings, panoptic_surface
from src.segmentation.base import Segmentation

OUT = Path("runs/e158l")
NEAR = 0.05  # m
FAR = 1e3  # m, where a missing point goes
RADII = (0.01, 0.02, 0.05)  # m
AIR = "in the air"
SCORES = ("miou", "pq_th", "pq_agnostic")
RULES = ("pixel", "lookup", "surface", "strict")
WORKERS = 4
FIGURE = Path("experiments/figures/e158l_protocols.webp")
ORANGE, GRAY, BLUE, INK = "#f2a900", "#8c8c8c", "#2a7de1", "#222222"


def strict(
    truth: LabeledCloud, ids: np.ndarray, names: dict[int, str], *rest: object
) -> dict[str, float]:
    """`label_metrics` where the labels of points off the surface are false positives.

    rest: the points off the surface (N,), scores, and the evaluated classes. Such a
    point is entered twice: unlabelled at its pixel, and labelled on a true segment of
    the class `AIR`, which no prediction can match and which is left out of the means.
    """
    off, scores, evaluated = rest
    here = off & (ids != NONE) & (truth.instance != NONE)
    air = int(truth.instance.max()) + 1
    more = LabeledCloud(
        np.concatenate((truth.points, truth.points[here])),
        np.concatenate((truth.instance, np.full(here.sum(), air))),
        truth.classes | {air: AIR},
    )
    every = np.concatenate((np.where(off, NONE, ids), ids[here]))
    got = label_metrics(more, every, names, scores, [*evaluated, AIR])
    things = [
        v["pq"] for c, v in got["pq_per_class"].items()
        if c not in (AIR, *e.STUFF)
    ]  # fmt: skip
    return {
        "miou": mean([v for c, v in got["iou_per_class"].items() if c != AIR]),
        "pq_th": mean(things),
    }


def scores(
    truth: LabeledCloud,
    ids: np.ndarray,
    names: dict[int, str],
    marks: dict[int, float],
    evaluated: list[str],
    off: np.ndarray | None = None,
) -> dict[str, float]:
    """MIoU, PQ things and class-agnostic PQ things of one label per true point."""

    def one(classes: dict[int, str]) -> dict[int, str]:
        return {
            i: "object" if c in evaluated and c not in e.STUFF else c
            for i, c in classes.items()
        }

    merged = LabeledCloud(truth.points, truth.instance, one(truth.classes))
    kept = ["object", *(c for c in evaluated if c in e.STUFF)]
    if off is None:
        got = label_metrics(truth, ids, names, marks, evaluated)
        same = label_metrics(merged, ids, one(names), marks, kept)
    else:
        got = strict(truth, ids, names, off, marks, evaluated)
        same = strict(merged, ids, one(names), off, marks, kept)
    return {
        "miou": float(got["miou"]),
        "pq_th": float(got["pq_th"]),
        "pq_agnostic": float(same["pq_th"]),
    }


def judged(scene: str, arm: str, files: dict[str, Path], keep: np.ndarray) -> str:
    """Every rule for one room and geometry."""
    torch.set_num_threads(3)
    ctx = e.context(scene, "dev")
    truth, data, evaluated = ctx["sc"].cloud, ctx["data"], ctx["sc"].evaluated
    with np.load(OUT / f"{scene}__{arm}__points.npz") as f:
        points = f["points"].astype(np.float64)
    at, _, _ = align_output(truth, points)
    at = np.where(np.isfinite(at).all(1)[:, None], at, FAR)
    kept, (away, _) = keep[truth.pixels], nearest(truth.points, at)
    off = away > NEAR
    clouds = {"full": np.ones_like(kept)}
    row: dict = {"git": e.git_hash(), "off": float(off.mean())}
    if not keep.all():
        clouds["filtered"] = kept
        refuge = np.flatnonzero(kept)[nearest(at[kept], at[~kept])[1]]
        row |= {
            "dropped": float((~kept).mean()),
            "off, dropped": float(off[~kept].mean()),
            "off, kept": float(off[kept].mean()),
            "caught": float((off & ~kept).sum() / off.sum()),
        }
    found = {
        k: (np.flatnonzero(c), *nearest(at[c], truth.points)) for k, c in clouds.items()
    }
    for label, path in files.items():
        seg = Segmentation.load(path)
        names, ids = data.names(seg.classes), seg.instance_ids[truth.pixels]
        ids = np.where(np.isin(ids, list(names)), ids, NONE).astype(np.int64)
        for cloud, there in clouds.items():
            shown = np.where(there, ids, NONE)
            filled = shown.copy()
            if cloud == "filtered":
                filled[~kept] = ids[refuge]
            index, distance, which = found[cloud]
            onto = np.where(distance < NEAR, ids[index[which]], NONE)
            asked = {"pixel": (shown,), "lookup": (filled,), "surface": (onto,)}
            for rule, (labels,) in asked.items():
                row[f"{label}|{cloud}|{rule}"] = scores(
                    truth, labels, names, seg.scores, evaluated
                )
            row[f"{label}|{cloud}|strict"] = scores(
                truth, shown, names, seg.scores, evaluated, off
            )
    (OUT / f"{scene}__{arm}.json").write_text(json.dumps(row, indent=1))
    return f"{scene} {arm}"


def run() -> None:
    """Predict with the frozen settings on the GPU, score in workers."""
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, jobs = Settings.load(), []
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for scene, arm in product(scenes(), e.ARMS):
            stem = OUT / f"{scene}__{arm}"
            if stem.with_name(f"{stem.name}.json").is_file():
                continue
            data, folder = e.data_of(scene), e.folder_of(scene, "dev")
            geometry = e.geometry_of(scene, "dev", arm)
            linked = Segmentation.load(e.linked_path(scene, arm))
            files = {k: OUT / f"{stem.name}__{k}.npz" for k in ("lifted", "ours")}
            ctx = e.context(scene, "dev")
            e.absorbed(linked, geometry, ctx["valid"]).save(files["lifted"])
            linked.classes = data.names(linked.classes)
            images = Views.load(folder / f"{e.STEM}.npz").images
            got = panoptic_surface(images, geometry, linked, cfg, filter_visible=True)
            got.segmentation.save(files["ours"])
            np.savez(OUT / f"{stem.name}__points.npz", points=got.points, keep=got.keep)
            torch.cuda.empty_cache()
            jobs.append(pool.submit(judged, scene, arm, files, got.keep))
        for job in jobs:
            print(job.result(), flush=True)


def rival(scene: str) -> str:
    """PanSt3R v2's labels on its own points, by the same rules."""
    ctx, path = e.context(scene, "dev"), e.panst3r_path(scene)
    with np.load(path) as f:
        points = f["points"].astype(np.float64)
    points[e.far(points, ctx["valid"])] = np.nan
    np.savez(OUT / f"{scene}__{e.PANST3R}__points.npz", points=points)
    return judged(scene, e.PANST3R, {"PanSt3R": path}, np.ones(points.shape[:3], bool))


def audited(scene: str, arm: str) -> dict:
    """Share of dropped and of kept points beyond each radius; counts for pooling."""
    torch.set_num_threads(3)
    ctx = e.context(scene, "dev")
    truth, data, evaluated = ctx["sc"].cloud, ctx["data"], ctx["sc"].evaluated
    files = {k: OUT / f"{scene}__{arm}__{k}.npz" for k in ("lifted", "ours")}
    if arm == e.PANST3R:
        files = {"PanSt3R": e.panst3r_path(scene)}
    row: dict = {"arms": {}}
    for label, path in files.items():
        seg = Segmentation.load(path)
        names, ids = data.names(seg.classes), seg.instance_ids[truth.pixels]
        ids = np.where(np.isin(ids, list(names)), ids, NONE).astype(np.int64)
        got = label_metrics(truth, ids, names, seg.scores, evaluated)
        row["arms"][label] = {"iou_counts": got["iou_counts"]}
    if arm != e.PANST3R:
        with np.load(OUT / f"{scene}__{arm}__points.npz") as f:
            at, _, _ = align_output(truth, f["points"].astype(np.float64))
            kept = f["keep"][truth.pixels]
        away = nearest(truth.points, at)[0]
        row["beyond"] = {
            who: [float((away[some] > r).mean()) for r in RADII]
            for who, some in (("dropped", ~kept), ("kept", kept))
        }
    return row


def more() -> None:
    """PanSt3R v2, the radii and the pooled mIoU; on Hypersim dev PanSt3R was not run."""
    rooms = [s for s in scenes() if not s.startswith("ai_")]
    pairs = [*product(scenes(), e.ARMS), *((s, e.PANST3R) for s in rooms)]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for line in pool.map(rival, rooms):
            print(line, flush=True)
        rows = list(pool.map(audited, *zip(*pairs, strict=True)))
    (OUT / "more.json").write_text(
        json.dumps(
            [dict(r, scene=s, arm=a) for (s, a), r in zip(pairs, rows, strict=True)]
        )
    )


def scenes() -> list[str]:
    """Both dev sets."""
    sets = ("scannetpp", "hypersim")
    return [s for d in sets for s in t1.scenes_of(t1.dataset(d), "dev")]


def table() -> None:
    """Means per dataset: the filter's audit, the four rules, the pooled mIoU."""
    extra = json.loads((OUT / "more.json").read_text())
    for name, wanted in (("ScanNet++", False), ("Hypersim", True)):
        rooms = [s for s in scenes() if s.startswith("ai_") == wanted]
        rows = [
            json.loads((OUT / f"{s}__{a}.json").read_text())
            for s, a in product(rooms, e.ARMS)
        ]
        rivals = [OUT / f"{s}__{e.PANST3R}.json" for s in rooms]
        others = [json.loads(p.read_text()) for p in rivals if p.is_file()]
        print(f"\n{name}, {len(rows)} room-geometry pairs")
        for k in ("dropped", "off", "off, dropped", "off, kept", "caught"):
            print(f"  {k}: {np.mean([r[k] for r in rows]):.3f}")
        mine = [r for r in extra if r["scene"] in rooms]
        for who in ("dropped", "kept"):
            far = np.mean([r["beyond"][who] for r in mine if "beyond" in r], 0)
            print(f"  {who} beyond {RADII} m: {far.round(3)}")
        print("| labels | cloud |" + "".join(f" {r} |" for r in RULES))
        print("|---" * (2 + len(RULES)) + "|")
        lines = [(rows, *k) for k in product(("lifted", "ours"), ("full", "filtered"))]
        for some, label, cloud in [
            *lines,
            *([(others, "PanSt3R", "full")] if others else []),
        ]:
            cells = [
                " / ".join(
                    f"{np.mean([r[f'{label}|{cloud}|{rule}'][k] for r in some]):.3f}"
                    for k in SCORES
                )
                for rule in RULES
            ]
            print(f"| {label} | {cloud} | " + " | ".join(cells) + " |")
        for arm, label in [
            *product(e.ARMS, ("lifted", "ours")), (e.PANST3R, "PanSt3R"),
        ]:  # fmt: skip
            some = [r for r in mine if r["arm"] == arm]
            if some:
                pooled = e134a_naming.pooled(some, label)
                print(f"  pooled mIoU, {label}, {arm}: {pooled:.3f}")


def draw() -> None:
    """PQ of things under three rules: bars are means, dots are rooms."""
    series = (
        ("PanSt3R v2", "PanSt3R|full", ORANGE, ORANGE),
        ("lifted masks", "lifted|full", GRAY, GRAY),
        ("ours", "ours|full", BLUE, BLUE),
        ("ours, filtered", "ours|filtered", "white", BLUE),
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.8), sharey=True, layout="constrained",
        gridspec_kw={"width_ratios": [4, 3]},
    )  # fmt: skip
    for ax, wanted in zip(axes, (False, True), strict=True):
        rooms = [s for s in scenes() if s.startswith("ai_") == wanted]
        shown = series[1:] if wanted else series
        for (i, rule), (j, (name, key, fill, edge)) in product(
            enumerate(("pixel", "surface", "strict")), enumerate(shown)
        ):
            arms = [e.PANST3R] if key.startswith("PanSt3R") else e.ARMS
            each = [
                np.mean([
                    json.loads((OUT / f"{s}__{a}.json").read_text())[f"{key}|{rule}"][
                        "pq_th"
                    ]
                    for a in arms
                ])
                for s in rooms
            ]  # fmt: skip
            at, high = i + (j - (len(shown) - 1) / 2) * 0.21, float(np.mean(each))
            label = name if i == 0 else None
            ax.bar(at, high, 0.19, color=fill, edgecolor=edge, lw=1.5, label=label)
            ax.plot([at] * len(each), each, "o", ms=3.5, mfc="white", mec=INK, mew=0.8)
            ax.text(at, 0.01, f"{high:.2f}"[1:], ha="center", color=INK if
                    fill in ("white", ORANGE) else "white", fontsize=9)  # fmt: skip
        ax.set_title("Hypersim dev, 3 rooms" if wanted else "ScanNet++ dev, 5 rooms")
        ax.set_xticks(range(3), (
            "by pixel\n(the tables' rule)", "nearest point\nof the true surface",
            "by pixel, point\nwithin 5 cm",
        ))  # fmt: skip
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("PQ of things")
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9)
    fig.savefig(FIGURE, dpi=150)


if __name__ == "__main__":
    {"run": run, "more": more, "table": table, "draw": draw}[sys.argv[1]]()
