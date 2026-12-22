"""E140a: SAM 3 prompted by a VLM's list per scene, inside and outside top100's domain.

Every earlier comparison of a VLM's list with ScanNet++'s top100 ran on indoor scenes
that top100 fits (E28, E30). Here the same comparison also runs on KITTI-360. Only the
prompts differ between the arms; SAM 3 (image mode, threshold 0.3) and all that follows
stay as they are. Naming must not enter, so an object g counts as found by overlap alone:

    found(g)  iff  max_{view v, mask m} IoU_v(g, m) >= 0.5.

One lucky view of 20 is easy to get with many masks, so two numbers stand next to it: the
precision of the masks, and the same recall with the linked and merged objects' IoU taken
over all views at once.

`... segment --arm=<arm> <folder> ...` runs SAM 3 and caches its masks next to the views;
`... score --arms=<a,b,...> [--workers=<n>] --out=<dir> <folder> ...` scores the caches;
`... without --names=<a,b> <folder>` reruns the VLM's list without these names, uncached;
`... report <score dir> ...` pools and draws them, with masks from `data/processed`
(`uv run python -m experiments.scripts.e140a_prompt_lists`). The VLM's lists come from
`vlm-vocabulary --checkpoint Qwen/Qwen3.8-27B --max-new-tokens 64` (E28).
"""

import colorsys
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch

from experiments.scripts.e130c_scannetpp import STUFF, vocabulary
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.instances import (
    IOU_MATCH,
    MIN_AREA,
    NOT_OBJECTS,
    STRUCTURE,
    overlap_counts,
    score,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import STUFF_BASE, GroundTruth
from src.loaders.scannetpp.config import load_config
from src.segmentation.associate import absorb_parts, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import TOP100, working_associator
from src.segmentation.sam3 import Sam3ImageSegmenter, load_prompts

VLM = "vlm-qwen3827b-mt64"
KITTI = Path("configs/prompts/kitti360.txt")
# fixed before any KITTI-360 list was seen: E28 / E30's failures and their relatives
ABSTRACT = frozenset(
    [
        "edge",
        "corner",
        "surface",
        "top",
        "bottom",
        "side",
        "front",
        "back",
        "inner",
        "outer",
        "upper",
        "lower",
        "interior",
        "exterior",
        "view",
        "background",
        "reflection",
        "shadow",
        "object",
        "item",
        "part",
        "frame",
        "panel",
        "base",
        "room",
        "area",
        "scene",
    ]
)
ARMS = ("top100", "vlm", "vlm-filtered", "top100+vlm", "top100+vlm-filtered", "own")
CHOSEN = "vlm-filtered"  # by precision on ScanNet++ dev, recall within 0.01
LABELS = {
    "top100": "top100",
    CHOSEN: "VLM's list",
    f"top100+{CHOSEN}": "top100 + VLM's list",
    "own": "own classes",
}
SHOWN = frozenset(LABELS)
COLOURS = ("#9a9a9a", "#257de0", "#7b5bc4", "#2a9d4b")
GROUPS = ("KITTI-360 country", "KITTI-360 town", "ScanNet++ val", "ScanNet++ dev")
FIGURE = Path("experiments/figures/e140a_prompt_lists.jpg")


def concrete(names: list[str]) -> list[str]:
    """The names with at least one word that is not abstract."""
    return [n for n in names if not set(n.split()) <= ABSTRACT]


def stem(folder: Path) -> str:
    """The file stem of a scene's prepared views."""
    (views,) = folder.glob("views_*.npz")
    return views.stem


def masks_path(folder: Path, arm: str) -> Path:
    """Where an arm's masks are cached; arms that ran before keep their old file."""
    own = "kitti360" if folder.parent.name == "kitti360" else "e140a-own"
    tag = {"top100": "top100", "own": own}.get(arm, f"e140a-{arm}")
    return folder / f"sam3image-{tag}-t0.3_{stem(folder)}.npz"


def prompts(folder: Path, arm: str) -> tuple[str, ...]:
    """The arm's prompts for one scene, without duplicates, in order."""
    assert arm in ARMS, arm
    if arm == "own" and folder.parent.name == "kitti360":
        return tuple(load_prompts([KITTI]))
    if arm == "own":
        gt = GroundTruth.load(folder / f"gt_{stem(folder)}.npz")
        seen = set(np.unique(gt.instance_ids).tolist())
        names = [c.strip().lower() for i, c in gt.classes.items() if i in seen]
        return tuple(dict.fromkeys(n for n in names if n and n not in NOT_OBJECTS))
    names = list(load_prompts([TOP100])) if arm.startswith("top100") else []
    if "vlm" in arm:
        listed = list(load_prompts([folder / f"{VLM}_{stem(folder)}.txt"]))
        names += concrete(listed) if arm.endswith("filtered") else listed
    return tuple(dict.fromkeys(names))


def segment(folders: list[Path], arm: str) -> None:
    """SAM 3 with the arm's prompts on every scene that has no cache yet."""
    segmenter = Sam3ImageSegmenter(threshold=0.3)
    for folder in folders:
        out = masks_path(folder, arm)
        if out.exists():
            continue
        start = time.perf_counter()
        segmenter.prompts = prompts(folder, arm)
        seg = segmenter.segment(Views.load(folder / f"{stem(folder)}.npz"))
        seg.save(out)
        print(
            f"{folder.name} {arm}: {len(segmenter.prompts)} prompts, "
            f"{len(seg.classes)} masks, {time.perf_counter() - start:.0f} s, "
            f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
            flush=True,
        )


def found(truth: np.ndarray, masks: np.ndarray) -> dict[int, tuple[int, float]]:
    """Each true id's pixels in its largest view and its best IoU with a mask in a view."""
    assert truth.shape == masks.shape, (truth.shape, masks.shape)
    out: dict[int, tuple[int, float]] = {}
    for true, pred in zip(truth, masks, strict=True):
        g, p, inter = overlap_counts(true, pred)
        area = inter.sum(1)
        iou = inter / np.maximum(area[:, None] + inter.sum(0) - inter, 1)
        best = iou[:, p >= 0].max(1, initial=0)
        for i, a, b in zip(g.tolist(), area.tolist(), best.tolist(), strict=True):
            if i >= 0:
                size, top = out.get(i, (0, 0.0))
                out[i] = max(size, a), max(top, b)
    return out


def is_thing(index: int, name: str) -> bool:
    """A countable object: neither one-instance-per-class stuff nor structure."""
    return index < STUFF_BASE and name.lower() not in (*STRUCTURE, *NOT_OBJECTS)


def objects(folder: Path, arm: str) -> dict:
    """One scene's scored objects under one arm, and the precision of its masks."""
    name = stem(folder)
    gt = GroundTruth.load(folder / f"gt_{name}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{name}.npz")
    seg = Segmentation.load(masks_path(folder, arm))
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    linked = merge_touching(working_associator().associate(seg, dv), dv, side, 0.3)
    hosts = set(linked.classes.values()) - STUFF
    merged = absorb_parts(linked, dv, side, (0.5, 0.1), hosts)
    h, w = gt.instance_ids.shape[1:]
    views = found(gt.instance_ids, seg.instance_ids)
    # all views side by side are one image: its IoU is the IoU over the scene
    scene = found(
        gt.instance_ids.reshape(1, -1, w), merged.instance_ids.reshape(1, -1, w)
    )
    remap, _ = vocabulary()
    top = set(load_prompts([TOP100]))
    rows = [
        {
            "class": gt.classes[i],
            "thing": is_thing(i, gt.classes[i]),
            "in top100": remap.get(gt.classes[i], gt.classes[i]) in top,
            "pixels": scene[i][0],
            "view IoU": best,
            "scene IoU": scene[i][1],
        }
        for i, (largest, best) in views.items()
        if largest >= MIN_AREA * h * w and gt.classes[i].lower() not in NOT_OBJECTS
    ]
    return {
        "prompts": len(prompts(folder, arm)),
        "masks": len(seg.classes),
        "objects after merging": len(merged.classes),
        "precision": score(gt, seg).precision,
        "rows": rows,
    }


def recall(rows: list[dict], key: str = "view IoU") -> tuple[int, int]:
    """How many of the rows are found, and how many there are."""
    return sum(r[key] >= IOU_MATCH for r in rows), len(rows)


def summary(scenes: dict[str, dict]) -> dict:
    """Counts pooled over scenes; precision, prompts and masks as scene means."""
    rows = [r for s in scenes.values() for r in s["rows"]]
    things = [r for r in rows if r["thing"]]
    stuff = [r for r in rows if not r["thing"]]
    covered = sum(r["pixels"] for r in stuff if r["scene IoU"] >= IOU_MATCH)
    return {
        "things": recall(things),
        "things in top100": recall([r for r in things if r["in top100"]]),
        "things outside top100": recall([r for r in things if not r["in top100"]]),
        "things, scene IoU": recall(things, "scene IoU"),
        "stuff, scene IoU, pixels": covered / max(sum(r["pixels"] for r in stuff), 1),
    } | {
        k: float(np.mean([s[k] for s in scenes.values()]))
        for k in ("precision", "prompts", "masks", "objects after merging")
    }


def without(folder: Path, names: set[str]) -> None:
    """Print what the VLM's list finds in one scene, with and without these names."""
    full = prompts(folder, CHOSEN)
    assert names <= set(full), names - set(full)
    segmenter = Sam3ImageSegmenter(threshold=0.3)
    segmenter.prompts = tuple(n for n in full if n not in names)
    gt = GroundTruth.load(folder / f"gt_{stem(folder)}.npz")
    least = MIN_AREA * gt.instance_ids[0].size
    for label, seg in (
        ("full", Segmentation.load(masks_path(folder, CHOSEN))),
        ("without", segmenter.segment(Views.load(folder / f"{stem(folder)}.npz"))),
    ):
        hits = [
            iou >= IOU_MATCH
            for i, (largest, iou) in found(gt.instance_ids, seg.instance_ids).items()
            if largest >= least and is_thing(i, gt.classes[i])
        ]
        print(
            f"{folder.name} {label} {sorted(names)}: {sum(hits)} / {len(hits)} things, "
            f"{len(seg.classes)} masks, precision {score(gt, seg).precision:.3f}"
        )


def run(folders: list[Path], arms: list[str], out: Path, workers: int) -> None:
    """Score every arm on every scene into out/e140a.json and print the pooled rows."""
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "arms": {}}
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn) as pool:
        for arm in arms:
            done = pool.map(partial(objects, arm=arm), folders)
            scenes = dict(zip([f.name for f in folders], done, strict=True))
            log["arms"][arm] = {"pooled": summary(scenes), "scenes": scenes}
            print(arm)
            for key, value in summary(scenes).items():
                text = (
                    f"{value[0]} / {value[1]} = {value[0] / max(value[1], 1):.3f}"
                    if isinstance(value, tuple)
                    else f"{value:.3f}"
                )
                print(f"  {key}: {text}", flush=True)
            (out / "e140a.json").write_text(json.dumps(log, indent=1))


def pooled(runs: list[Path]) -> dict[str, dict[str, dict[str, dict]]]:
    """Group of scenes -> arm -> scene -> scores, from several `score` folders."""
    val = set(load_config(Path("configs/scannetpp.yaml")).scenes(["val"]))
    out: dict = {g: {} for g in GROUPS}
    for path in runs:
        for arm, got in json.loads((path / "e140a.json").read_text())["arms"].items():
            for name, scene in got["scenes"].items():
                if name.startswith("0003_"):
                    group = "KITTI-360 country"
                elif name.startswith("0010_"):
                    group = "KITTI-360 town"
                else:
                    group = "ScanNet++ val" if name in val else "ScanNet++ dev"
                out[group].setdefault(arm, {})[name] = scene
    for group, arms in out.items():
        assert len({frozenset(s) for s in arms.values()}) <= 1, (group, "scenes differ")
    return out


def thing_recall(scene: dict, *, outside: bool = False) -> tuple[int, int]:
    """One scene's found and scored things, all or only those outside top100."""
    rows = [r for r in scene["rows"] if r["thing"]]
    return recall([r for r in rows if not (outside and r["in top100"])])


def ordered(arms: dict[str, dict[str, dict]]) -> list[str]:
    """The scenes by their gain in recall, VLM's list over top100, lowest first."""

    def gain(name: str) -> float:
        (a, n), (b, _) = (thing_recall(arms[k][name]) for k in ("top100", CHOSEN))
        return (b - a) / max(n, 1)

    return sorted(arms[CHOSEN], key=lambda name: (gain(name), name))


def drawn(
    image: np.ndarray, truth: np.ndarray, mask: np.ndarray, things: set[int]
) -> tuple[np.ndarray, int]:
    """The view with each found thing's best mask in the thing's colour, and how many."""
    out = 0.35 * image.astype(np.float64) + 0.65 * 255 * 0.85
    g, p, inter = overlap_counts(truth, mask)
    iou = inter / np.maximum(inter.sum(1)[:, None] + inter.sum(0) - inter, 1)
    iou[:, p < 0] = 0
    hits = 0
    for i, row in zip(g.tolist(), iou, strict=True):
        if i in things and row.max() >= IOU_MATCH:
            hue = sorted(things).index(i) * 0.618 % 1  # golden steps keep hues apart
            colour = 255 * np.array(colorsys.hsv_to_rgb(hue, 1, 0.95))
            here = mask == p[row.argmax()]
            out[here] = 0.4 * image[here] + 0.6 * colour
            hits += 1
    return out.astype(np.uint8), hits


def report(runs: list[Path], out: Path) -> None:
    """Print each group's pooled scores and draw them above one median scene each."""
    groups = pooled(runs)
    for group, arms in groups.items():
        for arm, scenes in arms.items():
            print(group, arm, json.dumps(summary(scenes)))
        if CHOSEN in arms:
            pairs = [
                [thing_recall(arms[a][s], outside=True) for a in ("top100", CHOSEN)]
                for s in arms[CHOSEN]
            ]
            diff = [b[0] - a[0] for a, b in pairs if a[1]]
            print(
                group,
                f"outside top100, {CHOSEN} against top100 per scene:",
                f"more {sum(d > 0 for d in diff)}, equal {diff.count(0)},",
                f"fewer {sum(d < 0 for d in diff)} of {len(diff)}",
            )
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415  # the backend is set first

    shown = [g for g in GROUPS if g != "ScanNet++ dev" and set(groups[g]) >= SHOWN]
    assert shown, "no group has every arm"
    orders = {g: ordered(groups[g]) for g in shown}
    rows = [(g, "median", o[len(o) // 2]) for g, o in orders.items()]
    if "ScanNet++ val" in orders:
        rows.append(("ScanNet++ val", "worst", orders["ScanNet++ val"][0]))
    # inches per row: a KITTI-360 view is 2.7 times as wide as high, a ScanNet++ one 1.5
    tall = [1.7 if g.startswith("KITTI") else 2.6 for g, _, _ in rows]
    fig = plt.figure(figsize=(17, 3.8 + sum(tall)), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.4, 0.4 + sum(tall)])
    labels = [a for a in LABELS if a in SHOWN]
    for ax, (title, key) in zip(
        top.subplots(1, 2),
        [
            ("Objects found (recall, IoU >= 0.5 in any view)", "things"),
            ("Precision of the masks (mean of scenes)", "precision"),
        ],
        strict=True,
    ):
        for k, arm in enumerate(labels):
            values = [summary(groups[g][arm])[key] for g in shown]
            heights = [v[0] / v[1] if isinstance(v, tuple) else v for v in values]
            x = np.arange(len(shown)) + (k - 1.5) * 0.2
            bars = ax.bar(x, heights, 0.19, color=COLOURS[k], label=LABELS[arm])
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.set_xticks(range(len(shown)), shown)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    top.axes[1].legend(frameon=False, fontsize=9)
    axes = bottom.subplots(
        len(rows), 1 + len(labels), squeeze=False, height_ratios=tall
    )
    for line, (group, which, name) in zip(axes, rows, strict=True):
        root = "kitti360" if group.startswith("KITTI") else "scannetpp"
        folder = Path("data/processed") / root / name
        gt = GroundTruth.load(folder / f"gt_{stem(folder)}.npz")
        images = Views.load(folder / f"{stem(folder)}.npz").images
        least = MIN_AREA * gt.instance_ids[0].size
        scored = [
            {
                i
                for i, n in zip(*np.unique(v, return_counts=True), strict=True)
                if i >= 0 and n >= least and is_thing(int(i), gt.classes[int(i)])
            }
            for v in gt.instance_ids
        ]
        v = int(np.argmax([len(s) for s in scored]))
        truth = gt.instance_ids[v]
        for ax, arm in zip(line, ["truth", *labels], strict=True):
            mask = truth
            if arm != "truth":
                mask = Segmentation.load(masks_path(folder, arm)).instance_ids[v]
            picture, hits = drawn(images[v], truth, mask, scored[v])
            ax.imshow(picture)
            ax.axis("off")
            title = f"{LABELS.get(arm, 'true objects')}: {hits}"
            ax.set_title(title + (f" of {len(scored[v])}" if mask is not truth else ""))
        line[0].text(
            -0.03,
            0.5,
            f"{group}\n{which}: {name[:10]}",
            rotation=90,
            va="center",
            ha="right",
            transform=line[0].transAxes,
        )
    bottom.suptitle(
        "One view (most objects) of each group's median scene by gain over top100, and of "
        "the worst: masks that find an object, in that object's colour",
        fontsize=11,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, pil_kwargs={"quality": 88})
    print(out)


def main() -> None:
    """Dispatch `segment`, `score`, `without` and `report`."""
    command, *rest = sys.argv[1:]
    options = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    folders = [Path(a) for a in rest if not a.startswith("--")]
    assert folders, "no folders given"
    if command == "segment":
        segment(folders, options["arm"])
    elif command == "without":
        without(folders[0], set(options["names"].split(",")))
    elif command == "report":
        report(folders, FIGURE)
    else:
        assert command == "score", command
        workers = int(options.get("workers", "4"))
        run(folders, options["arms"].split(","), Path(options["out"]), workers)


if __name__ == "__main__":
    main()
