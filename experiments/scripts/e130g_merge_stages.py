"""E130g: at which step of the labelling a merged true object is lost.

E130f found merges as costly to the reader as wrong class names, once each piece is cut
out and named. The labels pass four stages (E59c/d, `e130c_scannetpp.stages`): SAM 3's
per-view masks, the masks linked across views, same-class objects that touch joined
(`merge_touching`) and small objects joined to the other-class object they touch most
(`absorb_parts`). A true object is found at a stage if some object (a per-view mask at
the first stage) has it as its main true object. For every true object merged into
another at the end (`merged_true`, E130f), this traces the first stage it is not found
at, which object then holds most of its pixels, and the class of its own object one
stage before: whether the step merged an object that was named right. The reader also
reads the labels after linking, after `merge_touching` and at the end, which is the
first look at turning a step off. Inputs, reader and rules are E130f's.

`uv run python -m experiments.scripts.e130g_merge_stages [--figure] [--out=<dir>] <folder> ...`
(--figure: draw `runs/e130g_{dev,val}` side by side; --out: where the json goes)
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts.e130a_label_errors import (
    Labels,
    Truth,
    mains,
    mean,
    outcomes,
)
from experiments.scripts.e130c_scannetpp import (
    STAGES,
    STEM,
    benchmark,
    stages,
    vocabulary,
)
from experiments.scripts.e130e_vocabulary import grouping, nyu40, ruled
from experiments.scripts.e130f_merges import READ, SPLITS, merged_true
from src.analysis.scene_eval import git_hash
from src.evaluation.reader import answers, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import gt_geometry
from src.segmentation.base import NO_INSTANCE, count_pairs

OUT = Path("runs/e130g_merge_stages")
READ_FROM = STAGES[1:]


def shares(labels: Labels, truth: Truth) -> dict[int, dict[int, int]]:
    """True id -> predicted id (NO_INSTANCE too) -> valid pixels they share."""
    ids, _ = labels
    true, _, valid = truth
    a, b, n = count_pairs(ids[valid], true[valid])
    out: dict[int, dict[int, int]] = {}
    for p, g, k in zip(a.tolist(), b.tolist(), n.tolist(), strict=True):
        out.setdefault(g, {})[p] = k
    return out


def owners(
    main: dict[int, int], table: dict[int, dict[int, int]]
) -> dict[int, list[int]]:
    """True id -> predicted ids that have it as their main one, largest share first."""
    out: dict[int, list[int]] = {}
    for p, g in main.items():
        out.setdefault(g, []).append(p)
    return {g: sorted(ps, key=lambda p: -table[g][p]) for g, ps in out.items()}


def traces(steps: list[Labels], truth: Truth) -> list[dict]:
    """Per true object merged at the last stage: where it stops being any object's main one."""
    assert len(steps) == len(STAGES), len(steps)
    true, names, valid = truth
    tables = [shares(s, truth) for s in steps]
    main = [mains(s[0], true, valid) for s in steps]
    own = [owners(m, t) for m, t in zip(main, tables, strict=True)]
    out = []
    for g in merged_true(steps[-1], truth):
        found = [g in o for o in own]
        assert not found[-1], g
        s = found.index(False)
        row = tables[s][g]
        held = {p: k for p, k in row.items() if p != NO_INSTANCE}
        assert held, g
        taker = max(held, key=held.__getitem__)
        out.append(
            {
                "true": names[g],
                "pixels": sum(row.values()),
                "found": found,
                "right": [
                    any(c[p] == names[g] for p in o.get(g, []))
                    for (_, c), o in zip(steps, own, strict=True)
                ],
                "lost at": STAGES[s],
                "own class before": steps[s - 1][1][own[s - 1][g][0]] if s else None,
                "taker class": steps[s][1][taker],
                "taker on": names.get(main[s][taker], ""),
                "unlabelled": row.get(NO_INSTANCE, 0) / sum(row.values()),
            }
        )
    return out


def scene(folder: Path, group: dict[str, str]) -> dict:
    """Each rule's trace of every merged true object and its reader per stage."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    valid = gt.depth > 0
    cloud = gt_geometry(views, gt).world_points().astype(np.float64)
    remap, things = vocabulary()
    truth = (gt.instance_ids, benchmark(gt.classes, remap, things), valid)
    labelled = {
        k: (s.instance_ids, benchmark(s.classes, remap, things))
        for k, s in stages(folder, dv).items()
    }
    out = {}
    for rule in READ:
        each = {k: ruled(v, truth, group)[0][rule] for k, v in labelled.items()}
        steps = [each[k][0] for k in STAGES]
        true = each[STAGES[-1]][1]
        real = objects(true[0], true[1], cloud, valid)
        out[rule] = {
            "objects": traces(steps, true),
            "scores": {
                k: answers(real, objects(*each[k][0], cloud, valid)) for k in READ_FROM
            }
            | {"true labels": answers(real, real)},
            "outcomes": {k: outcomes(*each[k]) for k in READ_FROM},
        }
    return out


def tally(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Per stage: merged objects first lost there, own object named right before, same class taker."""
    out = {}
    for k in STAGES:
        lost = [o for r in rows for o in r["objects"] if o["lost at"] == k]
        out[k] = {
            "lost": len(lost),
            "own right before": sum(o["own class before"] == o["true"] for o in lost),
            "taker same class as own": sum(
                o["own class before"] == o["taker class"] for o in lost
            ),
            "regained later": sum(any(o["found"][STAGES.index(k) :]) for o in lost),
        }
    return out


def run(folders: list[Path], out: Path) -> None:
    """Every scene's traces and stage readings into out/e130g.json; prints the split's sums."""
    out.mkdir(parents=True, exist_ok=True)
    _, things = vocabulary()
    group = grouping(things, nyu40())
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        log["scenes"][folder.name] = scene(folder, group)
        s = log["scenes"][folder.name]
        print(
            folder.name,
            {r: [o["lost at"] for o in s[r]["objects"]] for r in READ},
            flush=True,
        )
        (out / "e130g.json").write_text(json.dumps(log, indent=1))
    for rule in READ:
        rows = [s[rule] for s in log["scenes"].values()]
        print(f"{rule}: merged {sum(len(r['objects']) for r in rows)}", flush=True)
        for k, v in tally(rows).items():
            print(f"  {k:10s}", v, flush=True)
        for k in [*READ_FROM, "true labels"]:
            score = np.mean([mean(r["scores"][k]) for r in rows])
            merged = sum(
                r["outcomes"].get(k, {}).get("merged into another", 0) for r in rows
            )
            print(f"  reader after {k:12s} {score:5.1f}, merged {merged}", flush=True)


def figure() -> None:
    """Where merged objects are lost, by split and rule, and the reader per stage."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    logs = {
        s: json.loads(Path(f"runs/e130g_{s}/e130g.json").read_text()) for s in SPLITS
    }
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [3, 2]}
    )
    keys = [(sp, r) for sp in SPLITS for r in READ]
    z = np.arange(len(keys))
    start = np.zeros(len(z))
    shades = {
        "masks": ("#6b6b6b", "#c4c4c4"),
        "linked": ("#2a5caa", "#a7bfe6"),
        "touching": ("#1b7f3b", "#9ad0a8"),
        "absorbed": ("#c2551b", "#f3b48f"),
    }
    for k in STAGES:
        for named, shade in zip((True, False), shades[k], strict=True):
            if k == STAGES[0] and named:
                continue
            n = []
            for sp, r in keys:
                t = [
                    o
                    for s in logs[sp]["scenes"].values()
                    for o in s[r]["objects"]
                    if o["lost at"] == k
                ]
                n.append(sum((o["own class before"] == o["true"]) == named for o in t))
            what = "own object named right just before" if named else "not"
            if k == STAGES[0]:
                what = "no stage before"
            left.barh(z, n, 0.6, left=start, color=shade, label=f"{k}: {what}")
            start += n
    left.set_yticks(z, [f"{sp}, {r}" for sp, r in keys])
    left.invert_yaxis()
    left.set_xlabel("merged true objects, all scenes of the split")
    left.set_title("Stage at which a merged true object is first lost")
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        frameon=False,
        ncols=2,
        fontsize=8,
    )
    y = np.arange(len(READ_FROM))
    for k, (sp, r) in enumerate(keys):
        rows = [s[r] for s in logs[sp]["scenes"].values()]
        score = [np.mean([mean(x["scores"][a]) for x in rows]) for a in READ_FROM]
        right.plot(score, y, "o-", label=f"{sp}, {r}", color=f"C{k}")
    right.set_yticks(y, [f"after {a}" for a in READ_FROM])
    right.invert_yaxis()
    right.set_xlabel("reader's mean accuracy (points), true geometry")
    right.set_title("Reader after each step (true labels: 100)")
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        frameon=False,
        ncols=2,
        fontsize=8,
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(
        "E130g: where SAM 3's labels merge true objects on ScanNet++ (masks -> linking"
        " -> merge_touching -> absorb_parts), strict and grouped + extras rules"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130g_merge_stages.jpg")
    fig.savefig(out, dpi=140, bbox_inches="tight", pil_kwargs={"quality": 90})
    print(out)


if __name__ == "__main__":
    if "--figure" in sys.argv:
        figure()
    else:
        flags = dict(
            a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--out=")
        )
        run(
            [Path(a) for a in sys.argv[1:] if not a.startswith("--")],
            Path(flags.get("out", OUT)),
        )
