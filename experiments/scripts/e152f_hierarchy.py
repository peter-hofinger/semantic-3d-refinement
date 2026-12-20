"""E152f: a part-whole hierarchy instead of `absorb_parts`' joins.

E130g/h: `absorb_parts` (E59d) joins small objects into the other-class object they
touch; it raises PQ (mostly by removing fragments, E139a) and costs the reader, since
many joined objects are separate objects. No size, contact or class rule tells them
apart (E130h). Here nothing is decided: every join becomes an edge child -> host
(`part_tree`), and each consumer reads the cut it needs. The coarse cut is
`absorb_parts`' output and the fine cut its input, both asserted per scene; two exports
in between are read by E130f's reader (strict and grouped + extras), true geometry:

- H-extent: every node an object for counting; a parent's points are its subtree's
  (its own plus every descendant's), so its size and distance are the whole's;
- H-fold: as H-extent, but a child whose name has its parent's head noun (last word,
  "kitchen cabinet" on "cabinet") is joined into it first, as Struct3D merges name
  variants (Struct3D 2026, Sec. 3.2).

`uv run python -m experiments.scripts.e152f_hierarchy --out=<dir> <folder> ...` writes
<dir>/e152f.json and one JSON export per scene (nodes, boxes on Deja View's aligned
points, parent links); `... summary <dir> ...` prints the pre-registered readings.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.scripts.e130a_label_errors import STEM, STUFF, Labels, mean, outcomes
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import RULES, ruled
from experiments.scripts.e130h_absorb import ARMS, CURRENT, NEED
from experiments.scripts.e152e_alignment import (
    Scene,
    absorbed,
    difference,
    pq,
    scene_of,
    staged,
)
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import umeyama
from src.evaluation.reader import answers, counted
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import coarse, hierarchy_json, joined, part_tree
from src.segmentation.base import Segmentation

Tree = dict[int, tuple[int, str]]
READ = {"strict": RULES[0], "grouped": RULES[2]}
EXPORTS = ("H-extent", "H-fold")


def head(name: str) -> str:
    """The head noun of a class name: its last word."""
    return name.rsplit(maxsplit=1)[-1]


def clouds(labels: Labels, tree: Tree, points: np.ndarray, keep: np.ndarray) -> dict:
    """The reader's objects with each parent's points taken from its whole subtree."""
    ids, classes = labels
    kept, cloud = ids[keep], points[keep]
    children: dict[int, list[int]] = defaultdict(list)
    for a, (b, _) in tree.items():
        children[b].append(a)

    def subtree(i: int) -> list[int]:
        return [i] + [x for c in children[i] for x in subtree(c)]

    out: dict = {}
    for i in sorted(counted(ids, classes, keep)):
        out.setdefault(classes[i], []).append(cloud[np.isin(kept, subtree(i))])
    return {c: sorted(v, key=len, reverse=True) for c, v in out.items()}


def folded(seg: Segmentation, tree: Tree, names: dict[int, str]) -> tuple:
    """Children with their parent's head noun joined into it; the rest of the tree."""
    fold = [(b, a) for a, (b, _) in tree.items() if head(names[a]) == head(names[b])]
    out = joined(seg, fold)
    on = seg.instance_ids >= 0
    pairs = np.unique(np.stack([seg.instance_ids[on], out.instance_ids[on]]), axis=1)
    new = dict(zip(pairs[0].tolist(), pairs[1].tolist(), strict=True))
    assert len(new) == pairs.shape[1], "an object split by joining"
    kept = {new[a]: (new[b], k) for a, (b, k) in tree.items() if new[a] != new[b]}
    return out, kept


def read(labels: Labels, tree: Tree, scene: Scene) -> dict:
    """Strict and grouped + extras scores of an export, and its outcomes."""
    valid = scene.truth[2]
    rules, _ = ruled(labels, scene.truth, scene.group)
    out = {}
    for rule, key in READ.items():
        mine, theirs = rules[key]
        out[rule] = answers(scene.real[rule], clouds(mine, tree, scene.points, valid))
        out[f"{rule} outcomes"] = outcomes(mine, theirs)
    return out


def scene_row(folder: Path, out: Path) -> dict:
    """Every arm of one scene and its hierarchy export."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    remap, things = vocabulary()
    scene = scene_of(gt, views, benchmark(gt.classes, remap, things))
    touching, pairs = staged(folder)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    hosts = set(touching.classes.values()) - STUFF
    tree = part_tree(touching, dv, side, (NEED, ARMS[CURRENT]), hosts)
    assert {a: b for a, (b, _) in tree.items()} == {a: p[0] for a, p in pairs.items()}
    on, whole = absorbed(touching, pairs), coarse(touching, tree)
    assert (whole.instance_ids == on.instance_ids).all(), "coarse cut is not absorb"
    assert whole.classes == on.classes
    names = benchmark(touching.classes, remap, things)
    fold_seg, fold_tree = folded(touching, tree, names)
    arms = {
        "off": ((touching.instance_ids, names), {}),
        "on": ((on.instance_ids, benchmark(on.classes, remap, things)), {}),
        "H-extent": ((touching.instance_ids, names), tree),
        "H-fold": (
            (fold_seg.instance_ids, benchmark(fold_seg.classes, remap, things)),
            fold_tree,
        ),
    }
    row: dict = {"arms": {}, "edges": {}}
    for arm, (labels, t) in arms.items():
        row["arms"][arm] = read(labels, t, scene)
    for arm, seg in (("off", touching), ("on", whole)):
        row["arms"][arm] |= pq(arms[arm][0], seg.scores, scene)
    for kind in tree.values():
        row["edges"][kind[1]] = row["edges"].get(kind[1], 0) + 1
    row["folded"] = len(tree) - len(fold_tree)
    valid = scene.truth[2]
    raw = dv.world_points().astype(np.float64)
    s, r, t = umeyama(raw[valid], scene.points[valid])
    named = Segmentation(touching.instance_ids, names, touching.scores)
    nodes = hierarchy_json(named, tree, s * raw @ r.T + t)
    (out / f"{folder.name}.json").write_text(json.dumps(nodes, indent=1))
    return row


def summary(log: dict) -> dict:
    """The pre-registered readings of one split."""
    scenes = log["scenes"]
    out: dict = {"means": {}}
    for arm in ("off", "on", *EXPORTS):
        rows = [s["arms"][arm] for s in scenes.values()]
        out["means"][arm] = {
            r: float(np.mean([mean(x[r]) for x in rows])) for r in READ
        }
        out["means"][arm]["extras"] = int(
            sum(x["strict outcomes"]["extra objects"] for x in rows)
        )
        if "pq" in rows[0]:
            out["means"][arm] |= {
                k: float(np.mean([x[k] for x in rows])) for k in ("pq", "pq_th")
            }
    for e in EXPORTS:
        out[f"{e} - off"] = {r: difference(scenes, e, "off", r) for r in READ}
        out[f"{e} differs from off"] = sum(
            s["arms"][e]["strict"] != s["arms"]["off"]["strict"]
            or s["arms"][e]["grouped"] != s["arms"]["off"]["grouped"]
            for s in scenes.values()
        )
    out["edges"] = {
        k: sum(s["edges"].get(k, 0) for s in scenes.values())
        for k in ("part_of", "contained_in")
    }
    out["folded"] = sum(s["folded"] for s in scenes.values())
    return out


def figure(folder: Path) -> None:
    """One view: absorb on, off, and the tree (children outlined, linked to hosts)."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from scipy.ndimage import binary_erosion, center_of_mass  # noqa: PLC0415

    views = Views.load(folder / f"{STEM}.npz")
    touching, pairs = staged(folder)
    on = absorbed(touching, pairs)
    ids = touching.instance_ids
    big = [a for a in pairs if (ids == a).sum() >= 500]
    v = int(
        np.argmax([sum((ids[k] == a).sum() > 0 for a in big) for k in range(len(ids))])
    )
    rng = np.random.default_rng(0)
    palette = rng.uniform(0.15, 0.95, (max(touching.classes) + 2, 3))

    def paint(seg_ids: np.ndarray) -> np.ndarray:
        out = views.images[v] / 255 * 0.35
        hit = seg_ids >= 0
        out[hit] = 0.35 * out[hit] + 0.65 * palette[seg_ids[hit] % len(palette)]
        return out

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    axes[0].imshow(paint(on.instance_ids[v]))
    axes[0].set_title(f"absorb on: {len(on.classes)} objects in the scene")
    axes[1].imshow(paint(ids[v]))
    axes[1].set_title(f"absorb off: {len(touching.classes)} objects")
    roots = np.where(np.isin(ids[v], list(pairs)), -1, ids[v])
    axes[2].imshow(paint(roots))
    for a, (b, _, _) in pairs.items():
        mask = ids[v] == a
        if mask.sum() < 30 or not (ids[v] == b).any():
            continue
        rim = mask & ~binary_erosion(mask)
        r, c = np.nonzero(rim)
        colour = "#f2a600" if (ids == a).sum() >= 500 else "#ffffff"
        axes[2].scatter(c, r, s=0.3, color=colour)
        ya, xa = center_of_mass(mask)
        yb, xb = center_of_mass(ids[v] == b)
        axes[2].plot([xa, xb], [ya, yb], color=colour, linewidth=0.8)
    axes[2].set_title(
        "tree: hosts filled, children outlined + linked\n"
        "(yellow >= 500 px, counted; white: fragment)"
    )
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"E152f, ScanNet++ dev {folder.name}, view {v}: the same scene as absorb "
        "on, off, and the part-whole tree that keeps both",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152f_hierarchy.png")
    fig.savefig(out, dpi=150)
    print(out)


def main() -> None:
    """Score the scenes, or print the summaries of finished runs."""
    first, *rest = sys.argv[1:]
    if first == "figure":
        figure(Path(rest[0]))
        return
    if first == "summary":
        for d in map(Path, rest):
            got = summary(json.loads((d / "e152f.json").read_text()))
            (d / "summary.json").write_text(json.dumps(got, indent=1))
            print(d, json.dumps(got, indent=1))
        return
    out = Path(first.removeprefix("--out="))
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in map(Path, rest):
        log["scenes"][folder.name] = scene_row(folder, out)
        a = log["scenes"][folder.name]["arms"]
        print(folder.name, {k: round(mean(v["strict"]), 1) for k, v in a.items()})
        (out / "e152f.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
