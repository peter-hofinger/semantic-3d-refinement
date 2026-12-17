"""E130a: which label error costs the object list the most: one oracle fix at a time.

E102ai / E102an found the object list read off our output limited by the labels (about
40 of 100 with SAM 3's linked and merged labels, 70-81 with true ones). Here the geometry
is the true one, so only labels differ, and each kind of label error is repaired from the
ground truth alone, on top of the merged labels (E59c/d), then read by the fixed reader
(`src/evaluation/reader.py`). The gain of a fix is what that error costs.

Every predicted object is assigned its main true object: the true id under most of its
valid pixels. The fixes:
- class: an object mainly on a counted true object takes that object's class;
- extras: an object mainly on walls, floors, vague classes or nothing is dropped;
- merged: an object's pixels on a counted true object other than its main one (at least
  `LEAST` of them) become an object of their own, with the predicted class;
- bleed: an object's pixels on any true id other than its main one are unlabelled;
- split across views: objects of one main true object that share no view are joined;
- split: all objects of one main true object are joined (parts in a view as well);
- missed: unlabelled pixels of a counted true object no object is mainly on take it;
- incomplete: unlabelled pixels of a found true object join its largest object.
`all` applies them in that order, merged first; it should reach the true labels' score,
and what it misses is what this list of errors misses.

`uv run python -m experiments.scripts.e130a_label_errors [--figure]` (--figure: redraw
from the saved json only)
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import numpy as np
import yaml

from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.reader import LEAST, answers, counted, objects, summary
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import STUFF_BASE, GroundTruth
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import NO_INSTANCE, Segmentation, count_pairs
from src.segmentation.linked import working_associator

STEM = "views_n20_uniform_504"
SEGMENTS = f"sam3image-nyu40-t0.3_{STEM}.npz"
STUFF = {"wall", "floor", "ceiling"}
OUT = Path("runs/e130a_label_errors")

Labels = tuple[np.ndarray, dict[int, str]]
Truth = tuple[np.ndarray, dict[int, str], np.ndarray]


def mains(ids: np.ndarray, true: np.ndarray, valid: np.ndarray) -> dict[int, int]:
    """Each predicted id's main true id: the one under most of its valid pixels."""
    a, b, n = count_pairs(ids[valid], true[valid])
    out: dict[int, tuple[int, int]] = {}
    for p, g, k in zip(a.tolist(), b.tolist(), n.tolist(), strict=True):
        if p != NO_INSTANCE and k > out.get(p, (0, -1))[1]:
            out[p] = (g, k)
    return {p: g for p, (g, _) in out.items()}


def fresh(classes: dict[int, str]) -> int:
    """An id no object has, below the ids of stuff."""
    q = max((p for p in classes if p < STUFF_BASE), default=-1) + 1
    assert q < STUFF_BASE, q
    return q


def fix_class(labels: Labels, truth: Truth) -> Labels:
    """Objects mainly on a counted true object take its class."""
    ids, classes = labels
    true, names, valid = truth
    things = counted(true, names, valid)
    out = dict(classes)
    for p, g in mains(ids, true, valid).items():
        if g in things:
            out[p] = names[g]
    return ids, out


def fix_extras(labels: Labels, truth: Truth) -> Labels:
    """Objects mainly on no counted true object are dropped."""
    ids, classes = labels
    true, names, valid = truth
    things = counted(true, names, valid)
    gone = [p for p, g in mains(ids, true, valid).items() if g not in things]
    out = np.where(np.isin(ids, gone), NO_INSTANCE, ids)
    return out, {p: c for p, c in classes.items() if p not in gone}


def pieces(labels: Labels, truth: Truth) -> list[tuple[int, int, int]]:
    """(predicted id, true id, valid pixels) of each share of a counted true object.

    A share is a predicted object's pixels on a counted true object that is not its
    main one, with at least `LEAST` of them.
    """
    ids, _ = labels
    true, names, valid = truth
    things = counted(true, names, valid)
    main = mains(ids, true, valid)
    a, b, n = count_pairs(ids[valid], true[valid])
    return [
        (p, g, k)
        for p, g, k in zip(a.tolist(), b.tolist(), n.tolist(), strict=True)
        if p != NO_INSTANCE and g in things and g != main[p] and k >= LEAST
    ]


def fix_merged(
    labels: Labels, truth: Truth, *, named: bool = False, lost_only: bool = False
) -> Labels:
    """An object's share of another counted true object becomes its own object.

    The piece keeps the merger's class, or with `named` takes its true object's; with
    `lost_only` only true objects no predicted object has as its main one are cut.
    """
    ids, classes = labels
    true, names, valid = truth
    found = set(mains(ids, true, valid).values())
    out, new = ids.copy(), dict(classes)
    for p, g, _ in pieces(labels, truth):
        if not lost_only or g not in found:
            q = fresh(new)
            out[(ids == p) & (true == g)] = q
            new[q] = names[g] if named else classes[p]
    return out, new


def fix_bleed(labels: Labels, truth: Truth) -> Labels:
    """Pixels of an object off its main true object are unlabelled."""
    ids, classes = labels
    true, _, valid = truth
    main = mains(ids, true, valid)
    lookup = np.vectorize(lambda p: main.get(p, NO_INSTANCE - 1), otypes=[np.int64])
    unique, inverse = np.unique(ids, return_inverse=True)
    target = lookup(unique)[inverse].reshape(ids.shape)
    off = (ids != NO_INSTANCE) & (true != target)
    return np.where(off, NO_INSTANCE, ids), classes


def groups(labels: Labels, truth: Truth) -> dict[int, list[int]]:
    """Predicted ids per counted main true object, largest first."""
    ids, _ = labels
    true, names, valid = truth
    things = counted(true, names, valid)
    found, n = np.unique(ids[valid], return_counts=True)
    pixels = dict(zip(found.tolist(), n.tolist(), strict=True))
    out: dict[int, list[int]] = {}
    for p, g in mains(ids, true, valid).items():
        if g in things:
            out.setdefault(g, []).append(p)
    return {g: sorted(v, key=lambda p: -pixels[p]) for g, v in out.items()}


def join(labels: Labels, truth: Truth, *, across_views_only: bool) -> Labels:
    """Objects of one main true object joined into its largest."""
    ids, classes = labels
    out, new = ids.copy(), dict(classes)
    for members in groups(labels, truth).values():
        hosts: list[tuple[int, set[int]]] = []
        for p in members:
            views = set(np.flatnonzero((ids == p).any(axis=(1, 2))).tolist())
            host = next(
                (h for h in hosts if not across_views_only or not h[1] & views), None
            )
            if host is None:
                hosts.append((p, views))
                continue
            out[ids == p] = host[0]
            host[1].update(views)
            del new[p]
    return out, new


def fix_split_views(labels: Labels, truth: Truth) -> Labels:
    """Objects of one true object that share no view are joined."""
    return join(labels, truth, across_views_only=True)


def fix_split(labels: Labels, truth: Truth) -> Labels:
    """All objects of one true object are joined."""
    return join(labels, truth, across_views_only=False)


def fix_missed(labels: Labels, truth: Truth) -> Labels:
    """Counted true objects nothing is mainly on enter where nothing was found."""
    ids, classes = labels
    true, names, valid = truth
    found = set(groups(labels, truth))
    out, new = ids.copy(), dict(classes)
    for g in sorted(counted(true, names, valid) - found):
        q = fresh(new)
        out[(true == g) & (ids == NO_INSTANCE)] = q
        new[q] = names[g]
    return out, new


def fix_incomplete(labels: Labels, truth: Truth) -> Labels:
    """Unlabelled pixels of a found true object join its largest object."""
    ids, classes = labels
    true, _, _ = truth
    out = ids.copy()
    for g, members in groups(labels, truth).items():
        out[(true == g) & (ids == NO_INSTANCE)] = members[0]
    return out, classes


FIXES: dict[str, Callable[[Labels, Truth], Labels]] = {
    "merged": fix_merged,
    "class": fix_class,
    "extras": fix_extras,
    "bleed": fix_bleed,
    "split across views": fix_split_views,
    "split": fix_split,
    "missed": fix_missed,
    "incomplete": fix_incomplete,
}


def fix_all(labels: Labels, truth: Truth) -> Labels:
    """Every fix, in `FIXES` order."""
    for f in FIXES.values():
        labels = f(labels, truth)
    return labels


def outcomes(labels: Labels, truth: Truth) -> dict[str, int]:
    """Each counted true object's first error, and the extra objects the reader counts."""
    ids, classes = labels
    true, names, valid = truth
    by = groups(labels, truth)
    kinds = ("missed", "merged into another", "split across views", "split in a view")
    out = dict.fromkeys((*kinds, "wrong class", "right"), 0)
    for g in sorted(counted(true, names, valid)):
        members = by.get(g, [])
        mine = true == g
        if not members:
            empty = (ids[mine & valid] == NO_INSTANCE).mean()
            out["missed" if empty >= 0.5 else "merged into another"] += 1
            continue
        big = [p for p in members if ((ids == p) & valid).sum() >= LEAST]
        if len(big) > 1:
            shown = [(ids == p).any(axis=(1, 2)) for p in big]
            shared = np.sum(shown, axis=0).max() > 1
            out["split in a view" if shared else "split across views"] += 1
        elif classes[members[0]] != names[g]:
            out["wrong class"] += 1
        else:
            out["right"] += 1
    things = counted(true, names, valid)
    main = mains(ids, true, valid)
    out["extra objects"] = sum(
        main[p] not in things for p in counted(ids, classes, valid)
    )
    return out


def confusions(labels: Labels, truth: Truth) -> dict[str, int]:
    """Counted true class -> predicted class, for objects whose class is wrong."""
    classes, names = labels[1], truth[1]
    out: dict[str, int] = {}
    for g, members in groups(labels, truth).items():
        if classes[members[0]] != names[g]:
            key = f"{names[g]} -> {classes[members[0]]}"
            out[key] = out.get(key, 0) + 1
    return out


def inputs(folder: Path) -> tuple[Labels, Truth, np.ndarray]:
    """One scene's merged SAM 3 labels (E59c/d), its truth and the true points."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    valid = gt.depth > 0
    cloud = gt_geometry(views, gt).world_points().astype(np.float64)
    linked = working_associator().associate(Segmentation.load(folder / SEGMENTS), dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    merged = absorb_parts(
        merge_touching(linked, dv, side, 0.3),
        dv,
        side,
        (0.5, 0.1),
        set(linked.classes.values()) - STUFF,
    )
    return (
        (merged.instance_ids, merged.classes),
        (gt.instance_ids, gt.classes, valid),
        cloud,
    )


def scene(labels: Labels, truth: Truth, cloud: np.ndarray) -> dict:
    """Reader scores of every fix and the error counts of one scene."""
    true, names, valid = truth
    real = objects(true, names, cloud, valid)
    arms = {"none": labels} | {k: f(labels, truth) for k, f in FIXES.items()}
    arms["all"] = fix_all(labels, truth)
    arms["true labels"] = (true, names)
    return {
        "scores": {
            k: answers(real, objects(*v, cloud, valid)) for k, v in arms.items()
        },
        "outcomes": outcomes(labels, truth),
        "confusions": confusions(labels, truth),
    }


def main() -> None:
    """Every dev and val scene; prints the gains per split."""
    splits = yaml.safe_load(Path("configs/hypersim.yaml").read_text())["splits"]
    OUT.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "scenes": {}}
    for split in ("dev", "val"):
        for name, cam in splits[split].items():
            folder = Path(f"data/processed/hypersim/{name}_{cam}")
            log["scenes"][folder.name] = {"split": split} | scene(*inputs(folder))
            print(folder.name, log["scenes"][folder.name]["outcomes"], flush=True)
            (OUT / "e130a.json").write_text(json.dumps(log, indent=1))
    for split in ("dev", "val"):
        rows = [s for s in log["scenes"].values() if s["split"] == split]
        base = summary([r["scores"]["none"] for r in rows])["mean"]
        for arm in rows[0]["scores"]:
            got = summary([r["scores"][arm] for r in rows])
            print(
                f"{split} {arm:20s}",
                {k: round(v, 1) for k, v in got.items()},
                f"gain {got['mean'] - base:+.1f}",
                flush=True,
            )
        total: dict[str, int] = {}
        for r in rows:
            for k, v in r["outcomes"].items():
                total[k] = total.get(k, 0) + v
        print(split, "outcomes", total, flush=True)


def mean(scores: dict[str, list[float]]) -> float:
    """One scene's reader score: mean over its question kinds, in percent."""
    return 100 * float(np.mean([np.mean(v) for v in scores.values() if v]))


def figure() -> None:
    """Gain of each single fix per split, with the scenes, and the first errors."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    log = json.loads((OUT / "e130a.json").read_text())
    arms = list(FIXES)
    colours = {"dev": "#257de0", "val": "#f47230"}
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 2]}
    )
    y = np.arange(len(arms))
    for k, split in enumerate(("dev", "val")):
        rows = [s for s in log["scenes"].values() if s["split"] == split]
        base = summary([r["scores"]["none"] for r in rows])["mean"]
        gains = [summary([r["scores"][a] for r in rows])["mean"] - base for a in arms]
        at = y + (k - 0.5) * 0.38
        left.barh(
            at, gains, 0.36, color=colours[split], label=f"{split} ({len(rows)} scenes)"
        )
        for i, a in enumerate(arms):
            each = [mean(r["scores"][a]) - mean(r["scores"]["none"]) for r in rows]
            left.scatter(each, [at[i]] * len(each), s=9, color="#333333", zorder=3)
    left.axvline(0, color="#999999", lw=0.8)
    left.set_yticks(y, arms)
    left.invert_yaxis()
    left.set_xlabel("gain of the reader's mean accuracy (points); dots: single scenes")
    left.set_title("One oracle fix at a time, true geometry")
    left.legend(loc="lower right", frameon=False)
    kinds = ["missed", "merged into another", "split across views", "split in a view"]
    kinds += ["wrong class", "extra objects"]
    z = np.arange(len(kinds))
    for k, split in enumerate(("dev", "val")):
        rows = [s for s in log["scenes"].values() if s["split"] == split]
        counted_ = sum(
            sum(v for c, v in r["outcomes"].items() if c != "extra objects")
            for r in rows
        )
        share = [100 * sum(r["outcomes"][c] for r in rows) / counted_ for c in kinds]
        right.barh(z + (k - 0.5) * 0.38, share, 0.36, color=colours[split])
    right.set_yticks(z, kinds)
    right.invert_yaxis()
    right.set_xlabel("% of the true objects the reader counts")
    right.set_title("Each true object's first error")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    none = {
        split: summary(
            [s["scores"]["none"] for s in log["scenes"].values() if s["split"] == split]
        )["mean"]
        for split in ("dev", "val")
    }
    fig.suptitle(
        "E130a: SAM 3 linked + merged labels (E59c/d), Hypersim; reader mean without "
        f"fixes dev {none['dev']:.1f}, val {none['val']:.1f}; all fixes 100"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130a_label_errors.jpg")
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 90})
    print(out)


if __name__ == "__main__":
    figure() if "--figure" in sys.argv else main()
