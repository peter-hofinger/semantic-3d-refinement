"""E130f: why cutting merged objects apart barely raises the reader.

E130d / E130e found "merged into another" the most common first error on ScanNet++ val
(25.3 % of the counted true objects), yet E130a's merged fix alone moves the reader by
-0.9 to +0.6 points. That fix cuts every share of 500 pixels or more of another counted
true object out of a predicted object, and the piece keeps the merger's class. Two
suspected reasons it measures merges badly, each turned off on its own (2 x 2):
- the piece keeps the merger's class, usually wrong for its true object (`named`: it
  takes its true object's class instead);
- pieces are cut from true objects another predicted object already covers, adding
  duplicates (`lost_only`: only true objects no predicted object has as its main one).
Each piece is also recorded by kind (lost or found, class right or wrong) and size.
Inputs, reader and the strict and grouped + extras rules are E130e's.

`uv run python -m experiments.scripts.e130f_merges [--figure] [--out=<dir>] <folder> ...`
(--figure: draw `runs/e130f_{dev,val}` side by side; --out: where the json goes)
"""

import json
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts.e130a_label_errors import (
    FIXES,
    Labels,
    Truth,
    fix_all,
    fix_bleed,
    fix_class,
    fix_merged,
    fix_missed,
    mains,
    mean,
    outcomes,
    pieces,
)
from experiments.scripts.e130c_scannetpp import inputs, vocabulary
from experiments.scripts.e130e_vocabulary import RULES, grouping, nyu40, ruled
from src.analysis.scene_eval import git_hash
from src.evaluation.reader import QUESTIONS, answers, counted, objects
from src.segmentation.base import NO_INSTANCE

READ = (RULES[0], RULES[2])
SPLITS = ("dev", "val")
OUT = Path("runs/e130f_merges")
CLEAN = "merged, lost only, true class"
KINDS = (
    "lost, right class",
    "lost, wrong class",
    "found, right class",
    "found, wrong class",
)


def all_but_merged(labels: Labels, truth: Truth) -> Labels:
    """Every fix but the merged one, in `FIXES` order."""
    for k, f in FIXES.items():
        if k != "merged":
            labels = f(labels, truth)
    return labels


ARMS: dict[str, Callable[[Labels, Truth], Labels]] = {
    "none": lambda labels, _: labels,
    "merged": fix_merged,
    "merged, true class": partial(fix_merged, named=True),
    "merged, lost only": partial(fix_merged, lost_only=True),
    CLEAN: partial(fix_merged, named=True, lost_only=True),
    "class": fix_class,
    "merged then class": lambda labels, truth: fix_class(
        fix_merged(labels, truth), truth
    ),
    "bleed": fix_bleed,
    "missed": fix_missed,
    "all": fix_all,
    "all but merged": all_but_merged,
}


def kinds(labels: Labels, truth: Truth) -> list[dict]:
    """Each piece the merged fix cuts: its true and predicted class, lost or not, size."""
    ids, classes = labels
    true, names, valid = truth
    found = set(mains(ids, true, valid).values())
    return [
        {"true": names[g], "class": classes[p], "lost": g not in found, "pixels": k}
        for p, g, k in pieces(labels, truth)
    ]


def kind(piece: dict) -> str:
    """One of `KINDS`."""
    right = piece["class"] == piece["true"]
    if piece["lost"]:
        return KINDS[0] if right else KINDS[1]
    return KINDS[2] if right else KINDS[3]


def merged_true(labels: Labels, truth: Truth) -> list[int]:
    """Counted true objects merged into another, as `outcomes` calls them."""
    ids, _ = labels
    true, names, valid = truth
    found = set(mains(ids, true, valid).values())
    return [
        g
        for g in sorted(counted(true, names, valid) - found)
        if (ids[(true == g) & valid] == NO_INSTANCE).mean() < 0.5
    ]


def merged_objects(labels: Labels, truth: Truth) -> tuple[int, int]:
    """Counted true objects merged into another, and how many get a piece."""
    cut = {g for _, g, _ in pieces(labels, truth)}
    merged = merged_true(labels, truth)
    return len(merged), sum(g in cut for g in merged)


def scene(labels: Labels, truth: Truth, cloud: np.ndarray) -> dict:
    """Reader scores of every arm, the first errors and the pieces of one rule."""
    true, names, valid = truth
    real = objects(true, names, cloud, valid)
    scores = {
        k: answers(real, objects(*f(labels, truth), cloud, valid))
        for k, f in ARMS.items()
    }
    scores["true labels"] = answers(real, real)
    n, cut = merged_objects(labels, truth)
    first = outcomes(labels, truth)
    assert first["merged into another"] == n, (first, n)
    return {
        "scores": scores,
        "outcomes": first,
        "merged": n,
        "merged with a piece": cut,
        "pieces": kinds(labels, truth),
    }


def gain(rows: list[dict], arm: str, question: str | None = None) -> float:
    """Mean over scenes of an arm's gain over none, all questions or one."""
    if question is None:
        return float(
            np.mean([mean(r["scores"][arm]) - mean(r["scores"]["none"]) for r in rows])
        )
    each = [r["scores"] for r in rows if r["scores"]["none"][question]]
    return 100 * float(
        np.mean(
            [np.mean(s[arm][question]) - np.mean(s["none"][question]) for s in each]
        )
    )


def run(folders: list[Path], out: Path) -> None:
    """Every scene's arms under both rules into out/e130f.json; prints the split's means."""
    out.mkdir(parents=True, exist_ok=True)
    _, things = vocabulary()
    group = grouping(things, nyu40())
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        labels, truth, cloud, _ = inputs(folder)
        each, _ = ruled(labels, truth, group)
        log["scenes"][folder.name] = {r: scene(*each[r], cloud) for r in READ}
        print(
            folder.name,
            {
                r: (s["merged"], s["merged with a piece"], len(s["pieces"]))
                for r, s in log["scenes"][folder.name].items()
            },
            flush=True,
        )
        (out / "e130f.json").write_text(json.dumps(log, indent=1))
    for rule in READ:
        rows = [s[rule] for s in log["scenes"].values()]
        base = np.mean([mean(r["scores"]["none"]) for r in rows])
        print(f"{rule}: none {base:.1f}", flush=True)
        for arm in [*ARMS, "true labels"][1:]:
            by = {q: round(gain(rows, arm, q), 1) for q in QUESTIONS}
            print(f"  {arm:32s} {gain(rows, arm):+5.1f}", by, flush=True)
        tally = dict.fromkeys(KINDS, 0)
        for r in rows:
            for p in r["pieces"]:
                tally[kind(p)] += 1
        merged = sum(r["merged"] for r in rows)
        cut = sum(r["merged with a piece"] for r in rows)
        print(f"  merged {merged}, with a piece {cut}; pieces", tally, flush=True)


def figure() -> None:
    """Gains of the merge arms next to the other fixes, and the pieces by kind."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    logs = {
        s: json.loads(Path(f"runs/e130f_{s}/e130f.json").read_text()) for s in SPLITS
    }
    colours = dict(zip(READ, ("#888888", "#f47230"), strict=True))
    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [3, 3, 2]}
    )
    arms = [a for a in ARMS if a not in {"none", "all", "all but merged"}]
    y = np.arange(len(arms))
    axes[1].sharex(axes[0])
    for ax, split in zip(axes[:2], SPLITS, strict=True):
        scenes = list(logs[split]["scenes"].values())
        for k, rule in enumerate(READ):
            rows = [s[rule] for s in scenes]
            ax.barh(
                y + (k - 0.5) * 0.38,
                [gain(rows, a) for a in arms],
                0.36,
                color=colours[rule],
                label=rule,
            )
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks(y, arms)
        ax.invert_yaxis()
        ax.set_xlabel("gain of the reader's mean accuracy (points)")
        ax.set_title(f"One oracle fix, {split} ({len(scenes)} scenes), true geometry")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    z = np.arange(len(SPLITS) * len(READ))
    left = np.zeros(len(z))
    shades = ("#1b7f3b", "#9ad0a8", "#2a5caa", "#a7bfe6")
    for c, name in zip(shades, KINDS, strict=True):
        n = [
            sum(
                kind(p) == name
                for s in logs[sp]["scenes"].values()
                for p in s[r]["pieces"]
            )
            for sp in SPLITS
            for r in READ
        ]
        axes[2].barh(z, n, 0.6, left=left, color=c, label=name)
        left += n
    axes[2].set_yticks(z, [f"{sp}, {r}" for sp in SPLITS for r in READ])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("pieces cut, all scenes of the split")
    axes[2].set_title("Pieces by kind")
    axes[2].legend(loc="upper right", frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.suptitle(
        "E130f: E130a's merged fix with the piece's true class and / or only on lost true "
        "objects, ScanNet++, strict and grouped + extras rules"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130f_merges.jpg")
    fig.savefig(out, dpi=140, pil_kwargs={"quality": 90})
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
