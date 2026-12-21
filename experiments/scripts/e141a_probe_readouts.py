"""E141a: what the best names could reach, and whether E136a's probe lacks scenes.

Only object classes change, so mIoU follows from one table per scene: n(o, c), the
scored ground-truth points of class c under object o, and g(c), all scored points of c.
With S_c the objects named c and n(o) = sum_c n(o, c),

    IoU_c(S_c) = sum_{S_c} n(o, c) / (g(c) + sum_{S_c} (n(o) - n(o, c))),

and mIoU is its mean over the classes in the ground truth or in the output. Ceilings:

- oracle: E134a's; the true object under most of an object's valid pixels names it.
- labelled: the same vote over the pixels that carry a true object.
- greedy: coordinate ascent on mIoU from both; a real naming, so a lower bound on the
  best one.
- bound: the mean over true classes of max_S IoU_c(S). Adding o to S raises the IoU
  exactly if n(o, c) / n(o) exceeds it, so the best S is a prefix of the objects sorted
  by that share. Letting an object serve several classes only raises the mean, and a
  class absent from the ground truth only lowers it: no naming is above this.

The learning curve refits E136a's dino+sam probe (lambda 1e-2) on the first n scenes of
seeded permutations of its train scenes.

`uv run python -m experiments.scripts.e141a_probe_readouts tables [--workers=<n>]
<folder> ...` caches the tables in runs/e141a_tables; `... score --train=<f1,f2,...>
--split=<dev|val> <folder> ...` writes runs/e141a_<split>/e141a.json, checked against
E136a's runs/e136a_<split>; `... figure` draws both splits.
"""

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts import e134a_naming, e136a_pooled
from experiments.scripts.e59a_pq_loss import EVALUATED
from experiments.scripts.e130a_label_errors import SEGMENTS, STEM, mains
from experiments.scripts.e139a_gated_absorb import ARM, LAMBDA
from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import NO_INSTANCE, count_pairs
from src.segmentation.sam3 import load_prompts

TABLES = Path("runs/e141a_tables")
SIZES = (10, 20, 40, 80)  # and all train scenes
DRAWS = 10
BEDROOM = Path("data/processed/hypersim/ai_006_007_cam_00")
REFIT = 0.002  # the refit probe's allowed distance from E136a's mIoU


@dataclass(frozen=True)
class Table:
    """Scored ground-truth points under each object (rows) by class (columns)."""

    under: np.ndarray  # (objects, classes) int64, n(o, c)
    total: np.ndarray  # (classes,) int64, g(c)

    def __post_init__(self) -> None:
        """Check shapes; objects share no pixel, so a column never exceeds its total."""
        assert self.under.shape[1:] == self.total.shape, self.under.shape
        assert (self.under >= 0).all(), "negative count"
        assert (self.under.sum(0) <= self.total).all(), "more points than there are"


def joined(tables: list[Table]) -> Table:
    """The objects of several scenes in one table, for mIoU pooled over them."""
    return Table(
        np.concatenate([t.under for t in tables]), np.sum([t.total for t in tables], 0)
    )


def parts(table: Table, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intersection and union per class; names index the columns, past the end: none."""
    n, k = table.under.shape
    assert names.shape == (n,), (names.shape, n)
    assert ((names >= 0) & (names <= k)).all(), "name out of range"
    named = names < k
    inter = np.zeros(k, np.int64)
    mine = np.zeros(k, np.int64)
    np.add.at(inter, names[named], table.under[named, names[named]])
    np.add.at(mine, names[named], table.under[named].sum(1))
    return inter, table.total + mine - inter


def miou(table: Table, names: np.ndarray) -> float:
    """Mean IoU over the classes in the ground truth or the output."""
    inter, union = parts(table, names)
    assert union.any(), "nothing to score"
    return float((inter[union > 0] / union[union > 0]).mean())


def greedy(table: Table, start: np.ndarray) -> np.ndarray:
    """Coordinate ascent: each object in turn takes the class that raises mIoU most."""
    names = start.copy()
    k = len(table.total)
    sizes = table.under.sum(1)
    inter, union = parts(table, names)
    improved = True
    while improved:
        improved = False
        for o in np.flatnonzero(sizes).tolist():
            row, old = table.under[o], names[o]
            if old < k:
                inter[old] -= row[old]
                union[old] -= sizes[o] - row[old]
            iou = inter / np.maximum(union, 1)
            new = (inter + row) / (union + sizes[o] - row).clip(1)
            count = (union > 0).sum() + (union == 0)
            value = (iou.sum() - iou + new) / count
            stay = value[old] if old < k else iou.sum() / (union > 0).sum()
            best = int(value.argmax())
            if value[best] > stay + 1e-12:
                names[o], improved = best, True
            if names[o] < k:
                inter[names[o]] += row[names[o]]
                union[names[o]] += sizes[o] - row[names[o]]
    assert miou(table, names) >= miou(table, start) - 1e-12, "ascent went down"
    return names


def bound(table: Table) -> float:
    """No naming's mIoU is above this: every true class takes its best objects alone."""
    sizes = table.under.sum(1)
    best = []
    for c in np.flatnonzero(table.total).tolist():
        hit = table.under[:, c]
        own = np.flatnonzero(hit)
        order = own[np.argsort(-hit[own] / sizes[own])]
        inter = np.cumsum(hit[order])
        iou = inter / (table.total[c] + np.cumsum(sizes[order] - hit[order]))
        best.append(iou.max(initial=0.0))
    return float(np.mean(best))


def best_greedy(table: Table, starts: list[np.ndarray]) -> np.ndarray:
    """The better end of the ascents from several namings."""
    return max((greedy(table, s) for s in starts), key=lambda n: miou(table, n))


def indices(classes: list[str]) -> np.ndarray:
    """Columns of the table; a class that is not evaluated: past the end."""
    return np.array(
        [EVALUATED.index(c) if c in EVALUATED else len(EVALUATED) for c in classes],
        np.int64,
    )


def tabulate(folder: Path) -> float:
    """Cache one scene's table, its namings and its label map; seconds taken."""
    start = time.perf_counter()
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    final = e134a_naming.labelled(folder, dv, SEGMENTS)[1]
    ids, valid = final.instance_ids, gt.depth > 0
    objects = sorted(final.classes)
    row = {o: i for i, o in enumerate(objects)}
    under = np.zeros((len(objects), len(EVALUATED)), np.int64)
    total = np.zeros(len(EVALUATED), np.int64)
    pairs = count_pairs(
        ids[valid].astype(np.int64), gt.instance_ids[valid].astype(np.int64)
    )
    for p, g, n in zip(*(a.tolist() for a in pairs), strict=True):
        if gt.classes.get(g) in EVALUATED:
            c = EVALUATED.index(gt.classes[g])
            total[c] += n
            if p != NO_INSTANCE:
                under[row[p], c] += n
    on_object = valid & (gt.instance_ids != NO_INSTANCE)
    votes = {
        "oracle": mains(ids, gt.instance_ids, valid),
        "labelled": mains(ids, gt.instance_ids, on_object),
    }
    named = {
        k: [gt.classes.get(m.get(o, NO_INSTANCE), final.classes[o]) for o in objects]
        for k, m in votes.items()
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TABLES / f"{folder.name}.npz",
        objects=np.array(objects),
        under=under,
        total=total,
        current=np.array([final.classes[o] for o in objects]),
        ids=ids,
        **{k: np.array(v) for k, v in named.items()},
    )
    return time.perf_counter() - start


def score(train: list[Path], split: str, folders: list[Path]) -> None:
    """The ceilings and the learning curve of one split, checked against E136a's run."""
    rows = []
    for f in folders:
        with np.load(TABLES / f"{f.name}.npz") as z:
            rows.append({k: z[k] for k in z.files if k != "ids"})
    caches = [e136a_pooled.load(f) for f in folders]
    for r, c in zip(rows, caches, strict=True):
        assert r["objects"].tolist() == c["objects"].tolist(), "other objects"
        assert r["current"].tolist() == c["current"].tolist(), "other classes"
    tables = [Table(r["under"], r["total"]) for r in rows]
    pooled = joined(tables)
    before = json.loads(Path(f"runs/e136a_{split}/e136a.json").read_text())["scenes"]
    known = [before[f.name] for f in folders]

    def scores(names: list[np.ndarray]) -> dict:
        return {
            "pooled": miou(pooled, np.concatenate(names)),
            "scenes": [miou(t, n) for t, n in zip(tables, names, strict=True)],
        }

    named = {
        k: [indices(r[k].tolist()) for r in rows]
        for k in ("current", "oracle", "labelled")
    }
    arms = {k: scores(v) for k, v in named.items()}
    starts = [np.concatenate(named[k]) for k in ("oracle", "labelled")]
    top = best_greedy(pooled, starts)
    arms["greedy"] = {
        "pooled": miou(pooled, top),
        "scenes": [
            miou(t, best_greedy(t, [named["oracle"][i], named["labelled"][i]]))
            for i, t in enumerate(tables)
        ],
    }
    arms["bound"] = {"pooled": bound(pooled), "scenes": [bound(t) for t in tables]}
    for k in known[0]["arms"]:
        recorded = {
            "pooled": e134a_naming.pooled(known, k),
            "scenes": [s["arms"][k]["metrics"]["miou"] for s in known],
        }
        if k in arms:
            assert np.isclose(arms[k]["pooled"], recorded["pooled"]), k
            assert np.allclose(arms[k]["scenes"], recorded["scenes"]), k
        else:
            arms[k] = recorded
    highest = max(v["pooled"] for k, v in arms.items() if k not in ("greedy", "bound"))
    assert arms["bound"]["pooled"] >= arms["greedy"]["pooled"] >= highest, highest

    cached = [p for p in train if (e136a_pooled.CACHE / f"{p.name}.npz").exists()]
    scenes = [e136a_pooled.load(p) for p in cached]
    print(f"train: {len(cached)} of {len(train)} scenes cached", flush=True)
    vocabulary = sorted(set(load_prompts([e134a_naming.NYU40_PROMPTS]).values()))
    inputs = [e136a_pooled.inputs(c, "dino", vocabulary) for c in caches]
    names_of = {}

    def probed(chosen: list[int]) -> dict:
        start = time.perf_counter()
        sample = [scenes[i] for i in chosen]
        x, y, w = e136a_pooled.stacked(sample, ARM, vocabulary)
        probe = e136a_pooled.fit(x, y, w, LAMBDA)
        got = [e136a_pooled.predict(probe, z) for z in inputs]
        names_of["last"] = got
        return scores([indices(g) for g in got]) | {
            "objects": len(y),
            "classes": len(probe.classes),
            "seconds": time.perf_counter() - start,
        }

    curve: dict[int, list[dict]] = {}
    for n in SIZES:
        curve[n] = [
            probed(np.random.default_rng(s).permutation(len(scenes))[:n].tolist())
            for s in range(DRAWS)
        ]
        got = [d["pooled"] for d in curve[n]]
        print(f"{n} scenes: {np.mean(got):.3f} sd {np.std(got, ddof=1):.3f}",
              flush=True)  # fmt: skip
    full = probed(list(range(len(scenes))))
    curve[len(scenes)] = [full]
    print(f"{len(scenes)} scenes: {full['pooled']:.3f}", flush=True)
    assert abs(full["pooled"] - arms[ARM]["pooled"]) <= REFIT, full["pooled"]
    assert np.allclose(full["scenes"], arms[ARM]["scenes"], atol=REFIT), full["scenes"]
    out = Path(f"runs/e141a_{split}")
    out.mkdir(parents=True, exist_ok=True)
    log = {
        "git": git_hash(),
        "folders": [f.name for f in folders],
        "train": [p.name for p in cached],
        "arms": arms,
        "curve": curve,
        "names": {
            f.name: {
                "probe": names_of["last"][i],
                "greedy": [EVALUATED[c] if c < len(EVALUATED) else "" for c in part],
            }
            for i, (f, part) in enumerate(
                zip(
                    folders,
                    np.split(top, np.cumsum([len(t.under) for t in tables])[:-1]),
                    strict=True,
                )
            )
        },
    }
    (out / "e141a.json").write_text(json.dumps(log, indent=1))
    base = arms["current"]["pooled"]
    gain = arms[ARM]["pooled"] - base
    for k, v in arms.items():
        room = v["pooled"] - base
        share = f", {ARM} closes {gain / room:.0%}" if room > 0 else ""
        print(f"  {k:10s} {v['pooled']:.3f}{share}", flush=True)


def coloured(
    ids: np.ndarray, names: dict[int, str], colours: dict[str, tuple[float, ...]]
) -> np.ndarray:
    """One view painted by class, unlabelled white, with black object borders."""
    out = np.ones((*ids.shape, 3))
    for o in np.unique(ids).tolist():
        if names.get(o) in colours:
            out[ids == o] = colours[names[o]]
    edge = np.zeros(ids.shape, bool)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:] |= ids[1:] != ids[:-1]
    out[edge] = 0
    return out


def figure(shown: tuple[int, ...] = (18, 12)) -> None:
    """The bedroom's names per arm, both splits' ceilings and learning curves."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    logs = {
        s: json.loads(Path(f"runs/e141a_{s}/e141a.json").read_text())
        for s in ("dev", "val")
    }
    views = Views.load(BEDROOM / f"{STEM}.npz")
    gt = GroundTruth.load(BEDROOM / f"gt_{STEM}.npz")
    with np.load(TABLES / f"{BEDROOM.name}.npz") as z:
        table = dict(z)
    objects = table["objects"].tolist()
    got = logs["dev"]["names"][BEDROOM.name]
    panels = {
        "SAM 3's names (current)": (table["ids"], table["current"].tolist()),
        "E136a's probe (dino+sam)": (table["ids"], got["probe"]),
        "best names found (greedy)": (table["ids"], got["greedy"]),
    }
    maps = {
        k: (ids, dict(zip(objects, names, strict=True)))
        for k, (ids, names) in panels.items()
    } | {"true objects": (gt.instance_ids, dict(gt.classes))}
    seen = sorted(
        {
            names[o]
            for ids, names in maps.values()
            for o in np.unique(ids[list(shown)]).tolist()
            if names.get(o)
        }
    )
    palette = [*mpl.colormaps["tab20"].colors, *mpl.colormaps["tab20b"].colors]
    assert len(seen) <= len(palette), seen
    colours = dict(zip(seen, palette, strict=False))
    fig = plt.figure(figsize=(20, 3.3 * len(shown) + 6.2))
    grid = fig.add_gridspec(
        len(shown) + 2, 1, height_ratios=[3.3] * len(shown) + [0.5, 5], hspace=0.12
    )
    for row, v in enumerate(shown):
        axes = grid[row].subgridspec(1, 5, wspace=0.03).subplots()
        axes[0].imshow(views.images[v])
        axes[0].set_title(f"bedroom, view {v}")
        for ax, (title, (ids, names)) in zip(axes[1:], maps.items(), strict=True):
            ax.imshow(coloured(ids[v], names, colours))
            ax.set_title(title)
        for ax in axes:
            ax.axis("off")
    key = fig.add_subplot(grid[len(shown)])
    key.axis("off")
    patches = [mpl.patches.Patch(color=c, label=k) for k, c in colours.items()]
    key.legend(handles=patches, ncol=10, loc="center", frameon=False)
    left, right = grid[len(shown) + 1].subgridspec(1, 2, wspace=0.15).subplots()
    arms = ("current", ARM, "oracle", "labelled", "greedy", "bound")
    for j, (split, log) in enumerate(logs.items()):
        n = len(log["folders"])
        for i, k in enumerate(arms):
            x, y = i + (j - 0.5) * 0.4, log["arms"][k]["pooled"]
            left.bar(x, y, 0.38, color=f"C{j}",
                     label=f"{split} ({n} scenes)" if i == 0 else None)  # fmt: skip
            left.text(x, y + 0.01, f"{y:.3f}", ha="center")
        sizes = [int(k) for k in log["curve"]]
        draws = [[d["pooled"] for d in c] for c in log["curve"].values()]
        for size, d in zip(sizes, draws, strict=True):
            right.scatter([size] * len(d), d, s=14, color=f"C{j}", alpha=0.4)
        right.plot(sizes, [np.mean(d) for d in draws], color=f"C{j}", marker="o",
                   label=f"{split}, mean of {DRAWS} draws")  # fmt: skip
        right.axhline(log["arms"]["current"]["pooled"], color=f"C{j}", ls=":",
                      label=f"{split}, SAM 3's names")  # fmt: skip
    left.set_xticks(
        range(len(arms)),
        ["SAM 3\n(current)", "probe\n(dino+sam)", "old oracle",
         "oracle, labelled\npixels vote", "greedy\n(a real naming)",
         "bound\n(none is above)"],
    )  # fmt: skip
    left.set_ylabel("pooled mIoU")
    left.set_title("Ceilings for renaming the same objects (Hypersim)")
    left.legend(loc="upper left")
    right.set_xscale("log")
    right.set_xticks(sizes, [str(s) for s in sizes])
    right.minorticks_off()
    right.set_xlabel("train scenes of the probe (dots: draws)")
    right.set_ylabel("pooled mIoU")
    right.set_title("Learning curve of the probe")
    right.legend()
    fig.suptitle(
        "E141a: same objects, only their names change. Colour: class; white: none",
        y=0.92,
    )
    path = Path("experiments/figures/e141a_probe_readouts.jpg")
    fig.savefig(path, dpi=100, bbox_inches="tight", pil_kwargs={"quality": 88})
    print(path)


def main() -> None:
    """Cache the tables, score a split, or draw the figure."""
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "figure":
        figure()
        return
    flags = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    folders = [Path(a) for a in rest if not a.startswith("--")]
    if command == "tables":
        with ProcessPoolExecutor(
            int(flags.get("workers", 1)), multiprocessing.get_context("spawn")
        ) as pool:
            for f, s in zip(folders, pool.map(tabulate, folders), strict=True):
                print(f"{f.name}: {s:.0f} s", flush=True)
    else:
        assert command == "score", command
        score([Path(p) for p in flags["train"].split(",")], flags["split"], folders)


if __name__ == "__main__":
    main()
