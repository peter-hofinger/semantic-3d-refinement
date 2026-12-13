"""E130b: where E130a's extra objects lie in Hypersim's ground truth.

E130a counts as extra every predicted object the reader counts whose main true id (the
one under most of its valid pixels) is not an object the reader counts. That is a label
error only if the truth has something better there; where Hypersim gives no label or a
vague class (otherprop, otherfurniture, ...), SAM 3 may have found a real object the
dataset never named. Each extra is put in one bin by its main true id:
- no label: Hypersim gives the pixels no instance;
- vague class: an instance of a class the reader ignores as too vague;
- wall / floor / ceiling: a part of the room's shell;
- small object: a named object under `LEAST` pixels, too small for the reader.

`uv run python -m experiments.scripts.e130b_extras [--figure]`
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import yaml

from experiments.scripts.e130a_label_errors import STUFF, Labels, Truth, inputs, mains
from src.analysis.scene_eval import git_hash
from src.evaluation.reader import VAGUE, counted
from src.loaders.ground_truth import STUFF_BASE
from src.segmentation.base import NO_INSTANCE

OUT = Path("runs/e130b_extras")
BINS = ("no label", "vague class", "wall / floor / ceiling", "small object")


def where(g: int, names: dict[int, str]) -> str:
    """The bin of a main true id that the reader does not count."""
    if g == NO_INSTANCE:
        return "no label"
    if g >= STUFF_BASE or names[g] in STUFF:
        return "wall / floor / ceiling"
    if names[g] in VAGUE:
        return "vague class"
    return "small object"


def extras(labels: Labels, truth: Truth) -> list[tuple[str, str]]:
    """(bin, predicted class) of every extra object the reader counts."""
    ids, classes = labels
    true, names, valid = truth
    things = counted(true, names, valid)
    main = mains(ids, true, valid)
    return [
        (where(main[p], names), classes[p])
        for p in sorted(counted(ids, classes, valid))
        if main[p] not in things
    ]


def main() -> None:
    """Every dev and val scene of E130a."""
    splits = yaml.safe_load(Path("configs/hypersim.yaml").read_text())["splits"]
    OUT.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "scenes": {}}
    for split in ("dev", "val"):
        for name, cam in splits[split].items():
            folder = Path(f"data/processed/hypersim/{name}_{cam}")
            labels, truth, _ = inputs(folder)
            true, _, valid = truth
            found = extras(labels, truth)
            log["scenes"][folder.name] = {
                "split": split,
                "extras": found,
                "unlabelled share": float((true[valid] == NO_INSTANCE).mean()),
            }
            print(
                folder.name,
                {b: sum(x == b for x, _ in found) for b in BINS},
                flush=True,
            )
            (OUT / "e130b.json").write_text(json.dumps(log, indent=1))
    for split in ("dev", "val"):
        rows = [s for s in log["scenes"].values() if s["split"] == split]
        found = [x for r in rows for x in r["extras"]]
        print(split, {b: sum(x == b for x, _ in found) for b in BINS}, flush=True)
        top: dict[str, int] = {}
        for b, c in found:
            if b in ("no label", "vague class"):
                top[c] = top.get(c, 0) + 1
        print(split, "classes", sorted(top.items(), key=lambda x: -x[1])[:12])


def figure() -> None:
    """Extras per bin and split, and the predicted classes of the unnamed ones."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    log = json.loads((OUT / "e130b.json").read_text())
    colours = {"dev": "#257de0", "val": "#f47230"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    y = np.arange(len(BINS))
    top: dict[str, int] = {}
    for k, split in enumerate(("dev", "val")):
        found = [
            x
            for s in log["scenes"].values()
            if s["split"] == split
            for x in s["extras"]
        ]
        n = [sum(b == x for x, _ in found) for b in BINS]
        left.barh(
            y + (k - 0.5) * 0.38,
            n,
            0.36,
            color=colours[split],
            label=f"{split} ({len(found)} extras)",
        )
        for b, c in found:
            if b in ("no label", "vague class"):
                top[c] = top.get(c, 0) + 1
    left.set_yticks(y, BINS)
    left.invert_yaxis()
    left.set_xlabel("extra objects the reader counts (14 scenes)")
    left.set_title("Where each extra object mainly lies in Hypersim's truth")
    left.legend(loc="lower right", frameon=False)
    best = sorted(top.items(), key=lambda x: -x[1])[:12]
    z = np.arange(len(best))
    right.barh(z, [v for _, v in best], 0.6, color="#666666")
    right.set_yticks(z, [c for c, _ in best])
    right.invert_yaxis()
    right.set_xlabel("extras on 'no label' or 'vague class', dev + val")
    right.set_title("What SAM 3 named them")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(
        "E130b: E130a's extra objects (SAM 3 linked + merged labels, Hypersim)"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130b_extras.jpg")
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 90})
    print(out)


if __name__ == "__main__":
    figure() if "--figure" in sys.argv else main()
