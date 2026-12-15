"""E130c: E130a's oracle fixes and E130b's extras bins on ScanNet++ scenes.

E130b found most of Hypersim's extra objects on its label holes, so the labels work moves
to ScanNet++, whose scans are labelled densely. The code is E130a's and E130b's; only
the inputs change: SAM 3 top100 labels, linked and merged as in E59c/d, and the
vocabulary of ScanNet++'s semantic benchmark (Yeshwanth et al. 2023). Every raw label,
true or predicted, goes through `map_benchmark.csv`; it names an object if it lands in
`top100_instance` (84 classes), wall / floor / ceiling keep their names, and every other
label becomes `otherprop`, which the reader ignores as vague. The raw true label under
each extra is kept, to tell objects named outside the vocabulary from ScanNet++'s own
catch-alls.

`uv run python -m experiments.scripts.e130c_scannetpp [--figure | --crops] [--out=<dir>] <folder> ...`
(--figure: redraw from the saved json; --crops: every extra on no label or a vague class;
--out: where the json goes, default runs/e130c_scannetpp, so E130d's splits keep their own)
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

from experiments.scripts.e130a_label_errors import (
    FIXES,
    STEM,
    STUFF,
    Labels,
    Truth,
    mains,
    mean,
    scene,
)
from experiments.scripts.e130b_extras import BINS, located
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.linked import working_associator

BENCH = Path("data/scannetpp/metadata/semantic_benchmark")
SEGMENTS = f"sam3image-top100-t0.3_{STEM}.npz"
OUT = Path("runs/e130c_scannetpp")
VAGUE_NAME = "otherprop"
STAGES = ("masks", "linked", "touching", "absorbed")


def vocabulary() -> tuple[dict[str, str], frozenset[str]]:
    """ScanNet++'s raw label -> benchmark label map and its instance classes."""
    with (BENCH / "map_benchmark.csv").open(encoding="utf-8") as f:
        remap = {r["class"]: r["semantic_map_to"] for r in csv.DictReader(f)}
    things = (BENCH / "top100_instance.txt").read_text(encoding="utf-8").split("\n")
    out = frozenset(s.strip() for s in things if s.strip())
    assert len(out) == 84, len(out)
    return {k: v for k, v in remap.items() if v}, out


def benchmark(classes: dict[int, str], remap: dict, things: frozenset) -> dict:
    """Each id's benchmark class: an instance class, wall / floor / ceiling or vague."""
    out = {}
    for i, raw in classes.items():
        name = remap.get(raw, raw)
        out[i] = name if name in things or name in STUFF else VAGUE_NAME
    return out


def stages(folder: Path, dv: Geometry) -> dict[str, Segmentation]:
    """SAM 3's per-view masks and the labels after each step of E59c/d, in order."""
    masks = Segmentation.load(folder / SEGMENTS)
    linked = working_associator().associate(masks, dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    touching = merge_touching(linked, dv, side, 0.3)
    absorbed = absorb_parts(
        touching, dv, side, (0.5, 0.1), set(linked.classes.values()) - STUFF
    )
    return dict(zip(STAGES, (masks, linked, touching, absorbed), strict=True))


def inputs(folder: Path) -> tuple[Labels, Truth, np.ndarray, dict[int, str]]:
    """One scene's merged SAM 3 labels, its truth, the true points and raw true labels."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    valid = gt.depth > 0
    cloud = gt_geometry(views, gt).world_points().astype(np.float64)
    merged = stages(folder, dv)[STAGES[-1]]
    remap, things = vocabulary()
    return (
        (merged.instance_ids, benchmark(merged.classes, remap, things)),
        (gt.instance_ids, benchmark(gt.classes, remap, things), valid),
        cloud,
        gt.classes,
    )


def run(folders: list[Path], out: Path) -> None:
    """E130a's scores and E130b's extras for each scene into out/e130c.json; prints both."""
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        name = folder.name
        labels, truth, cloud, raw = inputs(folder)
        true, _, valid = truth
        main = mains(labels[0], true, valid)
        log["scenes"][name] = scene(labels, truth, cloud) | {
            "extras": [
                (b, c, raw.get(main[p], "")) for b, c, p in located(labels, truth)
            ],
            "unlabelled share": float((true[valid] == NO_INSTANCE).mean()),
        }
        s = log["scenes"][name]
        print(name, "outcomes", s["outcomes"], flush=True)
        print(name, "bins", {b: sum(x[0] == b for x in s["extras"]) for b in BINS})
        print(name, "raw under vague", [x[2] for x in s["extras"] if x[0] == BINS[1]])
        print(name, "scores", {a: round(mean(v), 1) for a, v in s["scores"].items()})
        print(name, "confusions", s["confusions"], flush=True)
        (out / "e130c.json").write_text(json.dumps(log, indent=1))


def figure() -> None:
    """Gain of each fix per scene, and the extras' bins next to Hypersim's (E130b)."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    log = json.loads((OUT / "e130c.json").read_text())
    hyper = json.loads(Path("runs/e130b_extras/e130b.json").read_text())
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 2]}
    )
    arms = list(FIXES)
    y = np.arange(len(arms))
    colours = ["#257de0", "#f47230"]
    for k, (name, s) in enumerate(log["scenes"].items()):
        base = mean(s["scores"]["none"])
        gains = [mean(s["scores"][a]) - base for a in arms]
        left.barh(
            y + (k - 0.5) * 0.38,
            gains,
            0.36,
            color=colours[k],
            label=f"{name} (none {base:.1f}, all {mean(s['scores']['all']):.0f})",
        )
    left.axvline(0, color="#999999", lw=0.8)
    left.set_yticks(y, arms)
    left.invert_yaxis()
    left.set_xlabel("gain of the reader's mean accuracy (points)")
    left.set_title("One oracle fix at a time, true geometry")
    left.legend(loc="lower right", frameon=False, fontsize=8)
    z = np.arange(len(BINS))
    rows = {
        "ScanNet++ (2 scenes)": [
            x[0] for s in log["scenes"].values() for x in s["extras"]
        ],
        "Hypersim val (11)": [
            b
            for s in hyper["scenes"].values()
            if s["split"] == "val"
            for b, _ in s["extras"]
        ],
    }
    for k, (label, found) in enumerate(rows.items()):
        share = [100 * found.count(b) / max(len(found), 1) for b in BINS]
        right.barh(
            z + (k - 0.5) * 0.38,
            share,
            0.36,
            color=["#2a9d4b", "#888888"][k],
            label=f"{label}: {len(found)} extras",
        )
    right.set_yticks(z, [f"{b}" for b in BINS])
    right.invert_yaxis()
    right.set_xlabel("% of the extra objects the reader counts")
    right.set_title("Where each extra mainly lies in the truth")
    right.legend(loc="lower right", frameon=False, fontsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(
        "E130c: SAM 3 top100 linked + merged labels on ScanNet++ (benchmark vocabulary,"
        " 84 instance classes); a pipeline check, not a ranking"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130c_scannetpp.jpg")
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 90})
    print(out)


def crops(folders: list[Path]) -> None:
    """Every extra on no label or a vague class, outlined in its view with most pixels."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    pool = []
    for folder in folders:
        name = folder.name
        labels, truth, _, raw = inputs(folder)
        main = mains(labels[0], truth[0], truth[2])
        images = Views.load(folder / f"{STEM}.npz").images
        for b, c, p in located(labels, truth):
            if b in BINS[:2]:
                mask = labels[0] == p
                v = int(mask.sum(axis=(1, 2)).argmax())
                pool.append((name, c, raw.get(main[p], "no label"), images[v], mask[v]))
    cols = 6
    fig, axes = plt.subplots(
        -(-len(pool) // cols),
        cols,
        figsize=(15, 2.4 * -(-len(pool) // cols)),
        squeeze=False,
    )
    for ax, (name, c, under, image, mask) in zip(axes.flat, pool, strict=False):
        rows, columns = np.nonzero(mask)
        pad = 20
        r0, r1 = max(rows.min() - pad, 0), rows.max() + pad
        c0, c1 = max(columns.min() - pad, 0), columns.max() + pad
        ax.imshow(image[r0:r1, c0:c1])
        ax.contour(mask[r0:r1, c0:c1], levels=[0.5], colors="#ff2d2d", linewidths=1.2)
        ax.set_title(f"{c}\n{name}, truth: {under}", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(
        f"E130c: all {len(pool)} extras on ScanNet++ pixels with no label or a class "
        "outside the benchmark (red: SAM 3's mask; title: its class, the raw true label)"
    )
    fig.tight_layout()
    out = Path("experiments/figures/e130c_scannetpp_crops.jpg")
    fig.savefig(out, dpi=120, pil_kwargs={"quality": 90})
    print(out)


if __name__ == "__main__":
    scenes = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    if "--figure" in sys.argv:
        figure()
    elif "--crops" in sys.argv:
        crops(scenes)
    else:
        flags = dict(
            a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--out=")
        )
        run(scenes, Path(flags.get("out", OUT)))
