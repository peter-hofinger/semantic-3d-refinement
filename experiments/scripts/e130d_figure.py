"""E130d: E130c's readout on ScanNet++ dev (5 scenes) and val (20), drawn per split.

Reads `runs/e130d_{dev,val}/e130c.json` (written by `e130c_scannetpp.py --out=...`) and
draws the gain of each oracle fix with its scenes, each true object's first error and
where the extra objects lie in the truth, next to Hypersim val (E130b).

`uv run python -m experiments.scripts.e130d_figure`
"""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts.e130a_label_errors import FIXES, mean
from experiments.scripts.e130b_extras import BINS

SPLITS = ("dev", "val")
COLOURS = {"dev": "#257de0", "val": "#f47230", "Hypersim val": "#888888"}
KINDS = (
    "missed",
    "merged into another",
    "split across views",
    "split in a view",
    "wrong class",
)


def load() -> dict[str, dict]:
    """Each split's scenes as E130c's readout saved them."""
    out = {
        s: json.loads(Path(f"runs/e130d_{s}/e130c.json").read_text()) for s in SPLITS
    }
    assert all(len(v["scenes"]) for v in out.values())
    return {s: v["scenes"] for s, v in out.items()}


def main() -> None:
    """Three panels: fix gains, first errors, extras' bins; saved as a JPEG."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    scenes = load()
    hyper = json.loads(Path("runs/e130b_extras/e130b.json").read_text())["scenes"]
    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [3, 2.2, 2.2]}
    )
    left, middle, right = axes
    arms = list(FIXES)
    y = np.arange(len(arms))
    for k, split in enumerate(SPLITS):
        rows = list(scenes[split].values())
        gains = np.array(
            [
                [mean(r["scores"][a]) - mean(r["scores"]["none"]) for a in arms]
                for r in rows
            ]
        )
        at = y + (k - 0.5) * 0.38
        left.barh(
            at,
            gains.mean(axis=0),
            0.36,
            color=COLOURS[split],
            label=f"{split} ({len(rows)} scenes)",
        )
        for i in range(len(arms)):
            left.scatter(
                gains[:, i], [at[i]] * len(rows), s=8, color="#333333", zorder=3
            )
    left.axvline(0, color="#999999", lw=0.8)
    left.set_yticks(y, arms)
    left.invert_yaxis()
    left.set_xlabel("gain of the reader's mean accuracy (points); dots: single scenes")
    left.set_title("One oracle fix at a time, true geometry")
    left.legend(loc="lower right", frameon=False)
    z = np.arange(len(KINDS))
    for k, split in enumerate(SPLITS):
        rows = list(scenes[split].values())
        counted = sum(
            v for r in rows for c, v in r["outcomes"].items() if c != "extra objects"
        )
        share = [100 * sum(r["outcomes"][c] for r in rows) / counted for c in KINDS]
        middle.barh(
            z + (k - 0.5) * 0.38,
            share,
            0.36,
            color=COLOURS[split],
            label=f"{split}: {counted} true objects",
        )
    middle.set_yticks(z, KINDS)
    middle.invert_yaxis()
    middle.set_xlabel("% of the true objects the reader counts (rest: right)")
    middle.set_title("Each true object's first error")
    middle.legend(loc="lower right", frameon=False, fontsize=8)
    found = {s: [x[0] for r in scenes[s].values() for x in r["extras"]] for s in SPLITS}
    found["Hypersim val"] = [
        b for r in hyper.values() if r["split"] == "val" for b, _ in r["extras"]
    ]
    w = np.arange(len(BINS))
    for k, (label, bins) in enumerate(found.items()):
        share = [100 * bins.count(b) / len(bins) for b in BINS]
        right.barh(
            w + (k - 1) * 0.27,
            share,
            0.25,
            color=COLOURS[label],
            label=f"{label}: {len(bins)} extras",
        )
    right.axvline(25, color="#cc0000", lw=0.8, ls="--")
    right.set_yticks(w, BINS)
    right.invert_yaxis()
    right.set_xlabel("% of the extra objects the reader counts (red: 25 % bar)")
    right.set_title("Where each extra mainly lies in the truth")
    right.legend(loc="lower right", frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    none = {
        s: np.mean([mean(r["scores"]["none"]) for r in scenes[s].values()])
        for s in SPLITS
    }
    fig.suptitle(
        "E130d: SAM 3 top100 linked + merged labels on ScanNet++ (benchmark vocabulary, "
        f"84 instance classes); reader mean without fixes dev {none['dev']:.1f}, "
        f"val {none['val']:.1f}; all fixes 100"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130d_scannetpp.jpg")
    fig.savefig(out, dpi=140, pil_kwargs={"quality": 90})
    print(out)


if __name__ == "__main__":
    main()
