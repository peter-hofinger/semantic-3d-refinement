"""E130e: the reader with synonym groups and out-of-vocabulary extras left out.

E130d found the reader on ScanNet++ limited by exact names twice: near-synonyms inside
the 84 benchmark classes count as wrong classes (office chair read as chair), and objects
ScanNet++ names outside the 84 become extras when SAM 3 gives them a name inside. Two
changes, fixed before any run, each read next to the strict reading of E130c:
- grouped: two of the 84 classes form one group when ScanNet v2's label map (Dai et al.
  2017, `scannetv2-labels.combined.tsv`) sends both to the same NYU40 class and that
  class is not a catch-all; truth and prediction are renamed alike, so the reader asks
  about groups (how many chairs, office chairs included);
- grouped + extras: on top, a predicted object whose main true object is one the reader
  ignores as vague (a label outside the 84) is ignored too, as its true object is.
Everything else is E130c's: inputs, E130a's oracle fixes, the reader.

`uv run python -m experiments.scripts.e130e_vocabulary [--figure] [--out=<dir>] <folder> ...`
(--figure: draw `runs/e130e_{dev,val}` side by side; --out: where the json goes)
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts.e130a_label_errors import FIXES, Labels, Truth, mains, mean
from experiments.scripts.e130a_label_errors import scene as read
from experiments.scripts.e130b_extras import BINS, where
from experiments.scripts.e130c_scannetpp import VAGUE_NAME, inputs, vocabulary
from src.analysis.scene_eval import git_hash

TABLE = Path("data/third_party/scannet/scannetv2-labels.combined.tsv")
CATCH_ALLS = frozenset({"otherprop", "otherfurniture", "otherstructure"})
RULES = ("strict", "grouped", "grouped + extras")
SPLITS = ("dev", "val")
OUT = Path("runs/e130e_vocabulary")


def nyu40() -> dict[str, str]:
    """ScanNet v2's raw category -> NYU40 class."""
    with TABLE.open(encoding="utf-8") as f:
        out = {
            r["raw_category"]: r["nyu40class"]
            for r in csv.DictReader(f, delimiter="\t")
        }
    assert len(out) > 500, len(out)
    return out


def grouping(things: frozenset[str], table: dict[str, str]) -> dict[str, str]:
    """Each class's name to read: the NYU40 class it shares with another, else itself."""
    shared: dict[str, list[str]] = {}
    for c in sorted(things):
        if table.get(c, "otherprop") not in CATCH_ALLS:
            shared.setdefault(table[c], []).append(c)
    out = {c: c for c in things}
    for k, members in shared.items():
        if len(members) > 1:
            assert k not in things or k in members, (k, members)
            out |= dict.fromkeys(members, k)
    assert set(out) == set(things)
    return out


def renamed(labels: Labels, group: dict[str, str]) -> Labels:
    """The same objects, each class replaced by its group."""
    ids, classes = labels
    return ids, {i: group.get(c, c) for i, c in classes.items()}


def left_out(labels: Labels, truth: Truth) -> tuple[Labels, list[int]]:
    """Objects mainly on a true object the reader ignores as vague turn vague too."""
    ids, classes = labels
    true, names, valid = truth
    gone = [p for p, g in mains(ids, true, valid).items() if where(g, names) == BINS[1]]
    out = dict(classes) | dict.fromkeys(gone, VAGUE_NAME)
    return (ids, out), gone


def ruled(
    labels: Labels, truth: Truth, group: dict[str, str]
) -> tuple[dict[str, tuple[Labels, Truth]], list[int]]:
    """Labels and truth as each rule reads them, and the ids the extras rule leaves out."""
    true, names, valid = truth
    grouped = (*renamed((true, names), group), valid)
    mine = renamed(labels, group)
    kept, gone = left_out(mine, grouped)
    return {
        RULES[0]: (labels, truth),
        RULES[1]: (mine, grouped),
        RULES[2]: (kept, grouped),
    }, gone


def readings(
    labels: Labels, truth: Truth, cloud: np.ndarray, group: dict[str, str]
) -> tuple[dict[str, dict], list[int]]:
    """E130a's scores under each rule, and the ids the extras rule leaves out."""
    each, gone = ruled(labels, truth, group)
    return {r: read(*v, cloud) for r, v in each.items()}, gone


def run(folders: list[Path], out: Path) -> None:
    """Every scene's three readings into out/e130e.json; prints the split's means."""
    out.mkdir(parents=True, exist_ok=True)
    _, things = vocabulary()
    group = grouping(things, nyu40())
    log: dict = {
        "git": git_hash(),
        "groups": {
            g: sorted(c for c in things if group[c] == g) for g in set(group.values())
        },
        "scenes": {},
    }
    for folder in folders:
        labels, truth, cloud, raw = inputs(folder)
        scores, gone = readings(labels, truth, cloud, group)
        main = mains(labels[0], truth[0], truth[2])
        log["scenes"][folder.name] = scores | {
            "left out": sorted(raw[main[p]] for p in gone)
        }
        print(
            folder.name,
            {r: round(mean(scores[r]["scores"]["none"]), 1) for r in RULES},
            "left out",
            len(gone),
            flush=True,
        )
        (out / "e130e.json").write_text(json.dumps(log, indent=1))
    for rule in RULES:
        rows = [s[rule]["scores"] for s in log["scenes"].values()]
        base = np.mean([mean(r["none"]) for r in rows])
        gains = {a: round(np.mean([mean(r[a]) for r in rows]) - base, 1) for a in FIXES}
        print(f"{rule:17s} none {base:.1f}", gains, flush=True)


def figure() -> None:
    """Reader without fixes per rule, and each fix's gain per rule, dev and val."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    logs = {
        s: json.loads(Path(f"runs/e130e_{s}/e130e.json").read_text()) for s in SPLITS
    }
    colours = dict(zip(RULES, ("#888888", "#257de0", "#f47230"), strict=True))
    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.6, 3, 3]}
    )
    x = np.arange(len(SPLITS))
    for k, rule in enumerate(RULES):
        at = x + (k - 1) * 0.27
        values = [
            [mean(s[rule]["scores"]["none"]) for s in logs[split]["scenes"].values()]
            for split in SPLITS
        ]
        axes[0].bar(
            at, [np.mean(v) for v in values], 0.25, color=colours[rule], label=rule
        )
        for i, v in enumerate(values):
            axes[0].scatter([at[i]] * len(v), v, s=8, color="#333333", zorder=3)
    axes[0].set_xticks(x, [f"{s} ({len(logs[s]['scenes'])} scenes)" for s in SPLITS])
    axes[0].set_ylabel("reader's mean accuracy without fixes (points)")
    axes[0].set_title("Reader on SAM 3's labels; dots: scenes")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].sharex(axes[1])
    arms = list(FIXES)
    y = np.arange(len(arms))
    for ax, split in zip(axes[1:], SPLITS, strict=True):
        rows = list(logs[split]["scenes"].values())
        for k, rule in enumerate(RULES):
            gains = [
                np.mean(
                    [
                        mean(r[rule]["scores"][a]) - mean(r[rule]["scores"]["none"])
                        for r in rows
                    ]
                )
                for a in arms
            ]
            ax.barh(y + (k - 1) * 0.27, gains, 0.25, color=colours[rule], label=rule)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks(y, arms)
        ax.invert_yaxis()
        ax.set_xlabel("gain of the reader's mean accuracy (points)")
        ax.set_title(f"One oracle fix at a time, {split}, true geometry")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.suptitle(
        "E130e: the reader on ScanNet++ with the 84 benchmark classes (strict), with "
        "NYU40 synonym groups, and with extras on out-of-vocabulary objects left out"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130e_vocabulary.jpg")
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
