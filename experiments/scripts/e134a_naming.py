"""E134a: how much better object names would gain in per-point mIoU, and cheap vote rules.

#130 found wrong class names the largest error fixable from the truth, read by the
simulated object list. The main label metric is now per-point mIoU (`labeled.py`, pooled
over a split as `split_scores`), so the headroom is measured again by it, with PQ and
the reader next to it. The objects are those of the working labels (SAM 3 masks linked
as E17, `merge_touching` 0.3 and `absorb_parts` 0.5:0.1 as E59c/d); every arm keeps
each object's pixels and changes only its class:

- current: the pipeline's class. Each step names a joined object by the class covering
  most of its pixels among the objects it joins, so the vote is nested: a linked
  object votes once with its whole area for its own majority class.
- area: the same vote, flat over the SAM 3 masks inside the object.
- score: the flat vote with each mask's pixels weighted by its SAM 3 score.
- mask: one vote per mask, whatever its size; ties go to the larger area.
- oracle: the class of the object's main true object (the one under most of its valid
  pixels); an object over no true object keeps the current class. Upper bound for any
  rule that names these objects.

A folder under `data/processed/hypersim` is read as Hypersim (NYU40 prompts and
classes), any other as ScanNet++ (top100 prompts, benchmark classes), as E130h.

`uv run python -m experiments.scripts.e134a_naming [--figure] [--out=<dir>] <folder> ...`
(--figure: draw `runs/e134a_{dev,val}` into one figure). E134b adds arms through `rename`.
"""

import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts.e59a_pq_loss import EVALUATED as HYPERSIM_EVALUATED
from experiments.scripts.e130a_label_errors import SEGMENTS as HYPERSIM_SEGMENTS
from experiments.scripts.e130a_label_errors import STEM, STUFF, mains, outcomes
from experiments.scripts.e130a_label_errors import mean as reader_mean
from experiments.scripts.e130c_scannetpp import SEGMENTS as SCANNETPP_SEGMENTS
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40, ruled
from experiments.scripts.e130f_merges import READ, SPLITS
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    NONE,
    class_ious,
    ground_truth_cloud,
    label_metrics,
    mean,
)
from src.evaluation.reader import answers, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.linked import TOP100, working_associator
from src.segmentation.sam3 import load_prompts

OUT = Path("runs/e134a_naming")
CONTACT = 0.3  # merge_touching's contact share (E59c)
ABSORB = (0.5, 0.1)  # absorb_parts' contact share and size ratio (E59d)
ARMS = ("current", "area", "score", "mask", "oracle")
VOTES = ("area", "score", "mask")
METRICS = ("miou", "pq", "pq_th", "ap")
NYU40_PROMPTS = Path("configs/prompts/nyu40.txt")
# views, SAM 3's masks, each kept mask's object, the objects' current classes,
# prompt -> class: arm -> object -> class (classes in SAM 3's vocabulary)
Rename = Callable[
    [Views, Segmentation, dict[int, int], dict[int, str], dict[str, str]],
    dict[str, dict[int, str]],
]


def owners(masks: np.ndarray, objects_: np.ndarray) -> dict[int, int]:
    """Each SAM 3 mask's object; a mask lies in one object or in none (dropped)."""
    assert masks.shape == objects_.shape, (masks.shape, objects_.shape)
    both = (masks >= 0) & (objects_ >= 0)
    pairs = np.unique(np.stack([masks[both], objects_[both]]), axis=1)
    assert len(np.unique(pairs[0])) == pairs.shape[1], "a mask in two objects"
    assert not ((masks < 0) & (objects_ >= 0)).any(), "object pixels without a mask"
    return dict(zip(pairs[0].tolist(), pairs[1].tolist(), strict=True))


def voted(masks: Segmentation, owner: dict[int, int], rule: str) -> dict[int, str]:
    """Each object's class by a flat vote of its masks (`rule` in VOTES, see module)."""
    assert rule in VOTES, rule
    ids, area = np.unique(masks.instance_ids, return_counts=True)
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    sizes: dict[int, Counter[str]] = defaultdict(Counter)
    for m, a in zip(ids.tolist(), area.tolist(), strict=True):
        if m not in owner:
            continue
        o, c = owner[m], masks.classes[m]
        sizes[o][c] += a
        if rule == "area":
            votes[o][c] += a
        elif rule == "score":
            assert 0 <= masks.scores[m] <= 1, masks.scores[m]
            votes[o][c] += a * masks.scores[m]
        else:
            votes[o][c] += 1
    return {o: max(v, key=lambda c: (v[c], sizes[o][c])) for o, v in votes.items()}


def oracle(
    ids: np.ndarray,
    classes: dict[int, str],
    true: np.ndarray,
    names: dict[int, str],
    valid: np.ndarray,
) -> dict[int, str]:
    """Each object's main true object's class; the own class over no true object."""
    main = mains(ids, true, valid)
    return {p: names.get(main.get(p, NO_INSTANCE), c) for p, c in classes.items()}


def labelled(folder: Path, dv: Geometry, segments: str) -> tuple[Segmentation, ...]:
    """SAM 3's masks and the working labels (linked, touching 0.3, absorb 0.5:0.1)."""
    masks = Segmentation.load(folder / segments)
    linked = working_associator().associate(masks, dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    touching = merge_touching(linked, dv, side, CONTACT)
    hosts = set(linked.classes.values()) - STUFF
    return masks, absorb_parts(touching, dv, side, ABSORB, hosts)


def agreement(
    classes: dict[int, str], main: dict[int, int], names: dict[int, str]
) -> list[int]:
    """[objects named as their main true object, objects over a true object]."""
    over = [p for p, t in main.items() if t in names and p in classes]
    return [sum(classes[p] == names[main[p]] for p in over), len(over)]


def changes(
    classes: dict[int, str],
    before: dict[int, str],
    main: dict[int, int],
    names: dict[int, str],
) -> list[int]:
    """[renamed objects over a true object now named as it, ones that were before]."""
    assert set(classes) == set(before), "different objects"
    moved = [
        p
        for p, t in main.items()
        if t in names and p in classes and classes[p] != before[p]
    ]
    return [
        sum(classes[p] == names[main[p]] for p in moved),
        sum(before[p] == names[main[p]] for p in moved),
    ]


def scene(folder: Path, rename: Rename | None = None) -> dict:
    """Label metrics, mIoU counts and the reader of every arm on one scene."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    valid = gt.depth > 0
    hypersim = folder.parent.name == "hypersim"
    if hypersim:
        segments, evaluated, group = HYPERSIM_SEGMENTS, HYPERSIM_EVALUATED, {}
        prompts = load_prompts([NYU40_PROMPTS])

        def name(c: dict[int, str]) -> dict[int, str]:
            return dict(c)

    else:
        remap, things = vocabulary()
        segments, group = SCANNETPP_SEGMENTS, grouping(things, nyu40())
        evaluated = sorted(things | STUFF)
        prompts = load_prompts([TOP100])

        def name(c: dict[int, str]) -> dict[int, str]:
            return benchmark(c, remap, things)

    masks, final = labelled(folder, dv, segments)
    owner = owners(masks.instance_ids, final.instance_ids)
    names = name(gt.classes)
    named = {"current": name(final.classes)} | {
        r: name(voted(masks, owner, r)) for r in VOTES
    }
    if rename is not None:
        renamed = rename(views, masks, owner, dict(final.classes), prompts)
        named |= {k: name(v) for k, v in renamed.items()}
    named["oracle"] = oracle(
        final.instance_ids, named["current"], gt.instance_ids, names, valid
    )
    cloud_gt = ground_truth_cloud(
        gt.depth, gt.instance_ids, names, views.intrinsics, views.cam_to_world
    )
    ids = final.instance_ids[cloud_gt.pixels].astype(np.int64)
    ids = np.where(ids >= 0, ids, NONE)
    points = gt_geometry(views, gt).world_points().astype(np.float64)
    truth = (gt.instance_ids, names, valid)
    main = mains(final.instance_ids, gt.instance_ids, valid)
    out: dict = {"dataset": "hypersim" if hypersim else "scannetpp", "arms": {}}
    for k, classes in named.items():
        assert set(classes) == set(final.classes), k
        m = label_metrics(cloud_gt, ids, classes, final.scores, evaluated)
        arm: dict = {
            "metrics": {x: float(m[x]) for x in METRICS},
            "iou_counts": m["iou_counts"],
            "renamed": sum(classes[p] != named["current"][p] for p in classes),
            "agree": agreement(classes, main, names),
            "fixed_broken": changes(classes, named["current"], main, names),
            "reader": {},
        }
        labels = (final.instance_ids, classes)
        for rule in READ:
            mine, theirs = ruled(labels, truth, group)[0][rule]
            real = objects(*theirs[:2], points, valid)
            arm["reader"][rule] = {
                "scores": answers(real, objects(*mine, points, valid)),
                "outcomes": outcomes(mine, theirs),
            }
        out["arms"][k] = arm
    out["objects"] = len(final.classes)
    return out


def pooled(rows: list[dict], arm: str) -> float:
    """MIoU of one arm over the scenes: intersections and unions summed per class."""
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        for c, n in r["arms"][arm]["iou_counts"].items():
            p = counts.setdefault(c, {"intersection": 0, "union": 0})
            p["intersection"] += n["intersection"]
            p["union"] += n["union"]
    return mean(list(class_ious(counts).values()))


def summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per arm: pooled mIoU, scene means of metrics and reader, renamed, agreement."""
    out = {}
    for k in rows[0]["arms"]:
        got = {"miou_pooled": pooled(rows, k)}
        got |= {
            x: float(np.mean([r["arms"][k]["metrics"][x] for r in rows]))
            for x in METRICS
        }
        for rule in READ:
            got[rule] = float(
                np.mean(
                    [reader_mean(r["arms"][k]["reader"][rule]["scores"]) for r in rows]
                )
            )
        got["renamed"] = float(sum(r["arms"][k]["renamed"] for r in rows))
        if all("agree" in r["arms"][k] for r in rows):
            hits = np.sum([r["arms"][k]["agree"] for r in rows], axis=0)
            got["agree"] = float(hits[0] / max(hits[1], 1))
        if all("fixed_broken" in r["arms"][k] for r in rows):
            fixed, broken = np.sum([r["arms"][k]["fixed_broken"] for r in rows], axis=0)
            got["fixed"], got["broken"] = float(fixed), float(broken)
        out[k] = got
    return out


def run(
    folders: list[Path], out: Path, rename: Rename | None = None, tag: str = "e134a"
) -> None:
    """Every scene into out/<tag>.json; prints each dataset's arms."""
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        s = log["scenes"][folder.name] = scene(folder, rename)
        print(
            folder.name,
            {k: round(v["metrics"]["miou"], 3) for k, v in s["arms"].items()},
            flush=True,
        )
        (out / f"{tag}.json").write_text(json.dumps(log, indent=1))
    for dataset in ("scannetpp", "hypersim"):
        rows = [s for s in log["scenes"].values() if s["dataset"] == dataset]
        if rows:
            print(f"{dataset} ({len(rows)} scenes)", flush=True)
            for k, v in summary(rows).items():
                print(f"  {k:8s}", {x: round(y, 3) for x, y in v.items()}, flush=True)


def figure(
    tag: str = "e134a",
    title: str = "E134a: object classes by vote rule and by the truth (oracle); "
    "same objects, only their class changes",
    path: Path = Path("experiments/figures/e134a_naming.jpg"),
    datasets: tuple[str, ...] = ("scannetpp", "hypersim"),
) -> None:
    """Each arm's change over current: pooled mIoU and per-scene mIoU, per split."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    logs = {
        s: json.loads(p.read_text())
        for s in SPLITS
        if (p := Path(f"runs/{tag}_{s}/{tag}.json")).exists()
    }
    first = next(iter(next(iter(logs.values()))["scenes"].values()))
    shown = [k for k in first["arms"] if k != "current"]
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6.5 * len(datasets), 4.6), sharey=True, squeeze=False
    )
    for ax, dataset in zip(axes[0], datasets, strict=True):
        for j, (split, log) in enumerate(logs.items()):
            rows = [r for r in log["scenes"].values() if r["dataset"] == dataset]
            if not rows:
                continue
            base = pooled(rows, "current")
            for i, k in enumerate(shown):
                x = i + (j - 0.5) * 0.35
                ax.bar(x, pooled(rows, k) - base, 0.3, color=f"C{j}",
                       label=f"{split} ({len(rows)})" if i == 0 else None)  # fmt: skip
                d = [
                    r["arms"][k]["metrics"]["miou"]
                    - r["arms"]["current"]["metrics"]["miou"]
                    for r in rows
                ]
                ax.scatter(np.full(len(d), x), d, s=8, color="k", zorder=3)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(shown)), shown, rotation=30, ha="right")
        ax.set_ylabel("mIoU, arm - current")
        head = "ScanNet++" if dataset == "scannetpp" else "Hypersim"
        ax.set_title(f"{head}: bars pooled mIoU, dots scenes")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight", pil_kwargs={"quality": 90})
    print(path)


if __name__ == "__main__":
    if "--figure" in sys.argv:
        figure()
    else:
        flags = dict(
            a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--out=")
        )
        scenes = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
        run(scenes, Path(flags.get("out", OUT)))
