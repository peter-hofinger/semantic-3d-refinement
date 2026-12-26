"""E173a: the step at which the surface pipeline (v0.2) loses a true object.

A true object is *found* by a set of segments if one of them has IoU > 0.5 with it,
pooled over the pixels of all views, whatever its name. Objects are the evaluated
things; pixels of other classes, or without true depth, are void and count nowhere, as
in PQ. Every object is looked up after each step of the pipeline:

1. *SAM 3*: at most one mask a view, chosen with the truth to maximize

       IoU = sum_v I_v / (|G| + sum_v (m_v - I_v)),

   I_v and m_v the chosen mask's overlap with the object and its size. A ratio of sums
   over independent choices is maximized by Dinkelbach's iteration (1967): for a fixed
   value t each view takes the mask of largest I - t (m - I), or none if that is
   negative; t becomes the IoU of the choice, until it stops growing.
2. *linking*: a linked object has at most one mask a view, so step 1 bounds it.
3. *voting*: `label_points` when no join pays and nothing is dropped.
4. *joining*: `label_points` when nothing is dropped.
5. *size limit*: v0.2, equal to its stored labels in every pixel (asserted).

An object missing at the end is blamed on the first step without it. Steps 3 to 5 can
repair, so a second reading blames the step after the last one that had it.

`uv run python -m experiments.scripts.e173a_lost_objects <command> <dev|val> [geometry]`:
`trace` writes one JSON per room, geometry and kind of masks (SAM 3's, or the true ones as a
known answer) to runs/e173a (GPU) and resumes, `report` prints the tables, `figure`
draws the split's losses and the bedroom's lost objects.
"""

import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts import e152n_table1 as t1
from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e145a_surface_names import BEDROOM, SHOWN, STORED, scenes_in
from experiments.scripts.e158_surface import data_of, folder_of, geometry_of, write
from src.evaluation.labeled import NONE, PQ_IOU, segments
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.panoptic_surface import Settings, panoptic_surface
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation, count_pairs
from src.segmentation.linked import working_associator

OUT = Path("runs/e173a")
FIGURE = Path("experiments/figures/e173a_lost_objects.jpg")
STEPS = ("SAM 3", "linking", "voting", "joining", "size limit")
CAUSES = ("in another object", "in floor, wall, ceiling", "no label", "too large")
ARMS = ("Déjà View", "LoopMap")
KINDS = ("sam3", "true")
NEVER_ASKED = {"otherprop", "otherstructure", "otherfurniture"}  # not in nyu40.txt
NO_JOIN = -1e18  # an object cost that no join can pay
SIZES = (0, 500, 2000, 10000)  # pixels over all views
SEEN = (1, 2, 5, 10)  # views
DRAWS = 2000
COLOURS = ("#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#8c564b")


# --- one object against one set of segments ------------------------------------------


def best_choice(
    size: int, view: np.ndarray, inter: np.ndarray, area: np.ndarray
) -> tuple[float, np.ndarray]:
    """The highest pooled IoU of at most one mask a view, and the chosen rows (K,).

    size: the object's pixels; view, inter, area: (K,) of the masks that touch it,
    which may overlap.
    """
    assert view.shape == inter.shape == area.shape, (view.shape, area.shape)
    assert size > 0 and (inter <= np.minimum(area, size)).all(), size
    best, chosen = 0.0, np.zeros(len(view), bool)
    while len(view):
        gain = inter - best * (area - inter)
        order = np.lexsort((-gain, view))
        first = np.r_[True, view[order][1:] != view[order][:-1]]
        new = np.zeros(len(view), bool)
        new[order[first]] = True
        new &= gain > 0
        iou = inter[new].sum() / (size + (area - inter)[new].sum())
        if iou <= best:
            break
        best, chosen = float(iou), new
    return best, chosen


def cause(
    under: dict[int, int], own: set[int], area: int, classes: dict[int, str]
) -> str:
    """What costs the object most, one of `CAUSES`.

    under: the object's pixels per segment (NONE: without one); own: its best segments,
    of `area` pixels in total. Floor, wall and ceiling are never its own.
    """
    lost = dict.fromkeys(CAUSES, 0)
    for i, n in under.items():
        if i == NONE:
            lost[CAUSES[2]] += n
        elif classes[i] in STUFF:
            lost[CAUSES[1]] += n
        elif i not in own:
            lost[CAUSES[0]] += n
    lost[CAUSES[3]] = area - sum(under.get(i, 0) for i in own)
    return max(CAUSES, key=lambda c: lost[c])


def look_up(
    seg: Segmentation, true: np.ndarray, things: Iterable[int], *, per_view: bool
) -> dict[int, tuple[float, str]]:
    """Each true thing's best IoU with one segment of seg, and `cause`.

    true: (V, H, W) with NONE where void. per_view: seg's ids are local to their view,
    and an object may take one mask of each (`best_choice`).
    """
    assert seg.instance_ids.shape == true.shape, true.shape
    scored = true != NONE
    mine = np.where(seg.instance_ids >= 0, seg.instance_ids, NONE)[scored]
    p, g, n = count_pairs(mine.astype(np.int64), true[scored].astype(np.int64))
    _, where = np.unique(p, return_inverse=True)
    area = np.bincount(where, n).astype(np.int64)[where]
    out = {}
    for thing in things:
        at = g == thing
        size, real = int(n[at].sum()), at & (p != NONE)
        group = p[real] // ID_STRIDE if per_view else np.zeros(real.sum(), np.int64)
        iou, _ = best_choice(size, group, n[real], area[real])
        solid = np.array([seg.classes[int(i)] not in STUFF for i in p[real]], bool)
        some = np.flatnonzero(real)[solid]
        group = p[some] // ID_STRIDE if per_view else np.zeros(len(some), np.int64)
        _, own = best_choice(size, group, n[some], area[some])
        under = dict(zip(p[at].tolist(), n[at].tolist(), strict=True))
        chosen = some[own]
        out[thing] = (
            iou,
            cause(under, set(p[chosen].tolist()), int(area[chosen].sum()), seg.classes),
        )
    return out


# --- one room -------------------------------------------------------------------------


def true_masks(gt: GroundTruth, names: dict[int, str]) -> Segmentation:
    """The truth as a perfect segmenter would give it: a mask per object and view."""
    ids = np.where(gt.depth > 0, gt.instance_ids, NO_INSTANCE)
    known = sorted(set(np.unique(ids).tolist()) & set(names))
    assert len(known) < ID_STRIDE, len(known)
    out, classes = np.full(ids.shape, NO_INSTANCE, np.int32), {}
    for k, i in enumerate(known):
        for v in np.flatnonzero((ids == i).any((1, 2))).tolist():
            out[v][ids[v] == i] = v * ID_STRIDE + k
            classes[v * ID_STRIDE + k] = names[i]
    return Segmentation(out, classes, dict.fromkeys(classes, 1.0))


def stages(
    scene: str, split: str, arm: str, masks: Segmentation
) -> dict[str, Segmentation]:
    """What the pipeline holds after each of `STEPS`."""
    images = Views.load(folder_of(scene, split) / f"{STEM}.npz").images
    geometry, cfg = geometry_of(scene, split, arm), Settings.load()
    linked = working_associator().associate(masks, geometry)
    linked.classes = data_of(scene).names(linked.classes)
    whole = replace(cfg.labels, least=1)
    settings = (replace(whole, object_cost=NO_JOIN), whole, cfg.labels)
    solved = [
        panoptic_surface(
            images, geometry, linked, replace(cfg, labels=labels)
        ).segmentation
        for labels in settings
    ]
    return dict(zip(STEPS, (masks, linked, *solved), strict=True))


def trace(scene: str, split: str, arm: str, kind: str) -> list[dict]:
    """Every evaluated thing of a room with its IoU and `cause` after each step."""
    data, folder = data_of(scene), folder_of(scene, split)
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    names = data.names(gt.classes)
    masks = (
        true_masks(gt, names)
        if kind == "true"
        else Segmentation.load(folder / data.segments)
    )
    held = stages(scene, split, arm, masks)
    if kind == "sam3":
        stored = Segmentation.load(STORED[split] / f"{scene}__{arm}__0.npz")
        last = held[STEPS[-1]]
        same = np.array_equal(last.instance_ids, stored.instance_ids)
        assert same and last.classes == stored.classes, f"{scene} {arm}: not v0.2"
    ids = np.where((gt.depth > 0) & (gt.instance_ids >= 0), gt.instance_ids, NONE)
    true, named = segments(ids, names, list(data.evaluated))
    things = [i for i, c in named.items() if c not in STUFF]
    got = {
        s: look_up(seg, true, things, per_view=s == STEPS[0]) for s, seg in held.items()
    }
    rows = [
        {
            "id": i,
            "class": named[i],
            "pixels": int((true == i).sum()),
            "views": int((true == i).any((1, 2)).sum()),
            "iou": [got[s][i][0] for s in STEPS],
            "cause": [got[s][i][1] for s in STEPS],
        }
        for i in things
    ]
    for row in rows:
        assert row["iou"][1] <= row["iou"][0] + 1e-9, (scene, row)
        assert kind == "sam3" or row["iou"][0] == 1, (scene, row)
    return rows


def path_of(scene: str, arm: str, kind: str) -> Path:
    """Where a room's objects are."""
    return OUT / kind / f"{scene}__{arm}.json"


def trace_all(split: str, *arms: str) -> None:
    """Every missing room, geometry (default: both) and kind of masks."""
    assert set(arms) <= set(ARMS), arms
    for scene, arm, kind in product(scenes_in(split), arms or ARMS, KINDS):
        path = path_of(scene, arm, kind)
        if not path.is_file():
            rows = trace(scene, split, arm, kind)
            write(path, {"objects": rows})
            lost = Counter(first_failure(r["iou"]) for r in rows)
            print(scene, arm, kind, len(rows), dict(lost), flush=True)


# --- tables ---------------------------------------------------------------------------


def first_failure(iou: list[float]) -> str | None:
    """The first step without the object if the last one lacks it, else None."""
    found = [x > PQ_IOU for x in iou]
    return None if found[-1] else STEPS[found.index(False)]


def last_failure(iou: list[float]) -> str | None:
    """The step after the last one with the object if the last one lacks it."""
    found = [x > PQ_IOU for x in iou]
    if found[-1]:
        return None
    return STEPS[max((k for k, f in enumerate(found) if f), default=-1) + 1]


def read(scenes: list[str], arm: str, kind: str) -> list[list[dict]]:
    """The objects of each room."""
    return [json.loads(path_of(s, arm, kind).read_text())["objects"] for s in scenes]


def shares(rooms: list[list[dict]], blame: Callable) -> tuple[np.ndarray, np.ndarray]:
    """Lost objects (rooms, steps) and the 95 % interval of each step's pooled share."""
    blamed = [[blame(r["iou"]) for r in room] for room in rooms]
    lost = np.array([[room.count(s) for s in STEPS] for room in blamed])
    rng = np.random.default_rng(0)
    drawn = lost[rng.integers(0, len(lost), (DRAWS, len(lost)))].sum(1)
    part = drawn / np.maximum(drawn.sum(1, keepdims=True), 1)
    return lost, np.percentile(part, (2.5, 97.5), axis=0)


def band(value: int, edges: tuple[int, ...]) -> str:
    """The half-open band of a value, named by its ends."""
    k = int(np.searchsorted(edges, value, "right")) - 1
    return f"{edges[k]}-{edges[k + 1] - 1}" if k + 1 < len(edges) else f"{edges[k]}+"


def split_table(title: str, groups: dict[str, list[dict]]) -> None:
    """Objects, the share found at the end and the losses by first failure per group."""
    print(f"\n{title} | objects | found | {' | '.join(STEPS)}")
    for name, rows in groups.items():
        lost = Counter(first_failure(r["iou"]) for r in rows)
        cells = [str(lost[s]) for s in STEPS]
        print(f"{name} | {len(rows)} | {lost[None] / len(rows):.2f} | ", end="")
        print(" | ".join(cells))


def grouped(rows: list[dict], key: Callable, order: list[str]) -> dict[str, list[dict]]:
    """Rows by key, in the given order, empty groups left out."""
    out = {name: [r for r in rows if key(r) == name] for name in order}
    assert sum(map(len, out.values())) == len(rows), "a row without a group"
    return {k: v for k, v in out.items() if v}


def within_reach(scenes: list[str], arm: str) -> None:
    """The losses per step that the same pipeline finds if it is given true masks."""
    both = [read(scenes, arm, kind) for kind in KINDS]
    ids = [[r["id"] for room in rooms for r in room] for rooms in both]
    assert ids[0] == ids[1], "the two runs list other objects"
    print(f"\nfound with true masks, of the lost | {' | '.join(STEPS)}")
    pairs = [
        (first_failure(a["iou"]), a["pixels"], first_failure(b["iou"]) is None)
        for one, two in zip(*both, strict=True)
        for a, b in zip(one, two, strict=True)
    ]
    for title, least in (("all", 0), (f"{SIZES[1]}+ pixels", SIZES[1])):
        cells = []
        for step in STEPS:
            back = [b for s, n, b in pairs if s == step and n >= least]
            cells.append(f"{sum(back)} of {len(back)}")
        print(f"{title} | {' | '.join(cells)}")


def report(split: str) -> None:
    """All tables of a split, pooled over its rooms."""
    for name, arm, kind in product(("scannetpp", "hypersim"), ARMS, KINDS):
        scenes = t1.scenes_of(t1.dataset(name), split)
        rooms = read(scenes, arm, kind)
        rows = [r for room in rooms for r in room]
        iou = np.array([r["iou"] for r in rows])
        found = iou > PQ_IOU
        lost = int((~found[:, -1]).sum())
        print(f"\n=== {name} {split}, {arm}, masks: {kind}")
        print(f"{len(scenes)} rooms, {len(rows)} objects, {lost} lost")
        back = int((found[:, -1] & ~found.all(1)).sum())
        print(f"recovered (missed at some step, found at the end): {back}")
        print(f"\n| {' | '.join(STEPS)}")
        print("found after | " + " | ".join(f"{x:.3f}" for x in found.mean(0)))
        asked = [[r for r in room if r["class"] not in NEVER_ASKED] for room in rooms]
        for title, chosen, blame in (
            ("first failure", rooms, first_failure),
            ("last failure", rooms, last_failure),
            ("first failure, classes SAM 3 is asked for", asked, first_failure),
        ):
            count, (low, high) = shares(chosen, blame)
            total = count.sum(0)
            assert chosen is asked or total.sum() == lost, (total, lost)
            cells = [
                f"{n} = {n / max(total.sum(), 1):.2f} [{a:.2f}, {b:.2f}]"
                for n, a, b in zip(total, low, high, strict=True)
            ]
            print(f"lost, {title} | {' | '.join(cells)}")
        print(f"\ncause at the first failure | {' | '.join(CAUSES)}")
        for step in STEPS:
            why = Counter(
                r["cause"][STEPS.index(step)]
                for r in rows
                if first_failure(r["iou"]) == step
            )
            print(f"{step} | {' | '.join(str(why[c]) for c in CAUSES)}")
        if kind == "sam3":
            within_reach(scenes, arm)
        sizes, views = [band(x, SIZES) for x in SIZES], [band(x, SEEN) for x in SEEN]
        split_table("pixels", grouped(rows, lambda r: band(r["pixels"], SIZES), sizes))
        split_table("views", grouped(rows, lambda r: band(r["views"], SEEN), views))
        if kind == "sam3" and arm == ARMS[0]:
            common = [c for c, _ in Counter(r["class"] for r in rows).most_common()]
            split_table("class", grouped(rows, lambda r: r["class"], common))


# --- figure ---------------------------------------------------------------------------


def figure(split: str) -> None:
    """Losses per step on a split, and the bedroom's lost objects in their views."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    fig = plt.figure(figsize=(13, 9.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
    axes = top.subplots(1, 2, sharey=True)
    for ax, (name, title) in zip(
        axes, (("scannetpp", "ScanNet++"), ("hypersim", "Hypersim")), strict=True
    ):
        scenes = t1.scenes_of(t1.dataset(name), split)
        for k, arm in enumerate(ARMS):
            count, (low, high) = shares(read(scenes, arm, "sam3"), first_failure)
            part = count.sum(0) / count.sum()
            x = np.arange(len(STEPS)) + 0.4 * k - 0.2
            ax.bar(
                x, part, 0.36, color=COLOURS, alpha=1 - 0.45 * k,
                yerr=np.maximum((part - low, high - part), 0), capsize=3,
            )  # fmt: skip
            for at, n, up in zip(x, count.sum(0), high, strict=True):
                ax.text(at, up + 0.02, str(n), ha="center", fontsize=9)
        ax.axhline(0.5, color="0.5", lw=0.8, ls="--")
        ax.set(title=f"{title} {split}, {len(scenes)} rooms", ylim=(0, 1.1))
        ax.set_xticks(range(len(STEPS)), STEPS)
    axes[0].set_ylabel("share of the lost objects")
    top.suptitle(
        "Step at which a lost object is first missing "
        "(left bar Déjà View, right bar LoopMap; count above; 95 % over rooms)"
    )
    folder = folder_of(BEDROOM, "dev")
    images = Views.load(folder / f"{STEM}.npz").images
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    rows = json.loads(path_of(BEDROOM, ARMS[0], "sam3").read_text())["objects"]
    views = bottom.subplots(2, len(SHOWN))
    for (photo, ax), v in zip(views.T, SHOWN, strict=True):
        photo.imshow(images[v])
        out = 0.35 * images[v] / 255 + 0.55
        for r in rows:
            step = first_failure(r["iou"])
            colour = COLOURS[STEPS.index(step)] if step else "#2ca02c"
            out[gt.instance_ids[v] == r["id"]] = mpl.colors.to_rgb(colour)
        ax.imshow(out)
        for one in (photo, ax):
            one.set(xticks=[], yticks=[])
    views[0, 0].set_ylabel("photo")
    views[1, 0].set_ylabel("true objects")
    labels = ("found", *(f"lost: {s}" for s in STEPS))
    patches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2ca02c", *COLOURS)]
    bottom.legend(patches, labels, loc="outside lower center", ncols=6, frameon=False)
    bottom.suptitle("Bedroom ai_006_007 (dev), Déjà View, views 18, 0, 12, 6")
    fig.savefig(FIGURE, dpi=110)


def main() -> None:
    """Run one command on one split."""
    command, split, *arms = sys.argv[1:]
    assert split in STORED, f"{split}: test is not read"
    {"trace": trace_all, "report": report, "figure": figure}[command](split, *arms)


if __name__ == "__main__":
    main()
