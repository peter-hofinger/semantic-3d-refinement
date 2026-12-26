"""E173b: which part of SAM 3's step loses the true objects.

E173a's step 1 (`best_choice`: at most one mask a view, chosen with the truth, IoU > 0.5
over all views) is counted again after changing SAM 3's step. The working setting asks
the dataset's own prompts at threshold 0.3 and gives a shared pixel to the higher score.
Four changes, alone and in all 16 combinations:

- *overlap*: every mask is kept whole.
- *threshold*: 0.1.
- *prompts*: the prompts of every other list as well.
- *crops*: the own prompts also on 2 x 2 crops of `SIDE` of the view's sides, which SAM 3
  scales to its input size. Neighbours share 2 `SIDE` - 1 of the view, so whatever is
  smaller lies whole in one of them. A mask at a cut edge is dropped: its object goes on
  outside the crop.

The threshold only filters what SAM 3 has already scored, so one run at 0.1 holds the
masks of every combination.

`uv run python -m experiments.scripts.e173b_sam3_losses <command> <train|val>`: `count`
writes one JSON per room to runs/e173b (GPU) and resumes, or counts only the scenes named
after the split; `report` prints the tables; `figure`
draws the split's shares and the bedroom's objects.
"""

import json
import sys
import time
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
import yaml
from torch import Tensor

from experiments.scripts import e152n_table1 as t1
from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e145a_surface_names import BEDROOM, SHOWN
from experiments.scripts.e158_surface import data_of, write
from experiments.scripts.e173a_lost_objects import (
    DRAWS,
    NEVER_ASKED,
    SIZES,
    band,
    best_choice,
)
from src.evaluation.labeled import NONE, PQ_IOU, segments
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import ID_STRIDE, Segmentation, count_pairs
from src.segmentation.sam3 import (
    Found,
    Sam3ImageSegmenter,
    load_prompts,
    resolve_overlaps,
)

DATA, OUT = Path("data/processed"), Path("runs/e173b")
LISTS = (t1.PROMPTS, t1.NYU40_PROMPTS, Path("configs/prompts/catchall.txt"))
CHANGES = ("overlap", "threshold", "prompts", "crops")
SETTINGS = [frozenset(c for c, on in zip(CHANGES, bits, strict=True) if on)
            for bits in product((False, True), repeat=4)]  # fmt: skip
WORKING = frozenset[str]()
LOW = 0.1
SIDE = 5 / 8
ROOMS = 20  # train rooms per dataset
LEAST = SIZES[1]  # pixels over all views, the main reading
SOURCES = ("own", "prompts", "crops")
FIGURE = Path("experiments/figures/e173b_sam3_losses.jpg")
DRAWN = (
    *CHANGES, "overlap + threshold", "overlap + prompts",
    "overlap + threshold + prompts", "overlap + threshold + prompts + crops",
)  # fmt: skip
FIRST = {  # colour of an object in the bedroom, by the first setting that finds it
    "working": "#2ca02c", "overlap + threshold": "#1f77b4",
    "overlap + threshold + prompts": "#ff7f0e",
    "overlap + threshold + prompts + crops": "#9467bd",
}  # fmt: skip
NEVER = "#d62728"
BLOCK, ROWS = 256, 48  # masks and rows at a time: dense views have 3000 masks
Counts = tuple[np.ndarray, np.ndarray]  # (N,) sizes and (N, T) overlaps of masks


def name_of(setting: frozenset[str]) -> str:
    """A setting by its changes, in order."""
    return " + ".join(c for c in CHANGES if c in setting) or "working"


# --- SAM 3's masks --------------------------------------------------------------------


def corners(height: int, width: int) -> list[tuple[slice, slice]]:
    """The four crops of a view."""
    h, w = round(SIDE * height), round(SIDE * width)
    return [
        (slice(y, y + h), slice(x, x + w))
        for y, x in product((0, height - h), (0, width - w))
    ]


def is_cut(masks: Tensor, crop: tuple[slice, slice], shape: tuple[int, int]) -> Tensor:
    """Which masks (N, h, w) of a crop touch an edge that is not the view's own."""
    rows, cols = crop
    out = torch.zeros(len(masks), dtype=torch.bool, device=masks.device)
    for inner, edge in (
        (rows.start > 0, masks[:, 0]),
        (rows.stop < shape[0], masks[:, -1]),
        (cols.start > 0, masks[:, :, 0]),
        (cols.stop < shape[1], masks[:, :, -1]),
    ):
        if inner:
            out |= edge.any(1)
    return out


def on_crops(segmenter: Sam3ImageSegmenter, image: np.ndarray) -> Found:
    """The detections in an image's crops, in the image's frame, without cut masks."""
    shape = image.shape[:2]
    owner, scores, masks = [], [], []
    for crop in corners(*shape):
        found = segmenter.detect(image[crop])
        whole = ~is_cut(found.masks, crop, shape)
        full = torch.zeros(
            int(whole.sum()), *shape, dtype=torch.bool, device=whole.device
        )
        full[(slice(None), *crop)] = found.masks[whole]
        owner += [o for o, w in zip(found.owner, whole.tolist(), strict=True) if w]
        scores.append(found.score[whole])
        masks.append(full)
    return Found(owner, torch.cat(scores), torch.cat(masks))


def chosen(setting: frozenset[str], score: Tensor, source: Tensor) -> Tensor:
    """The detections (N,) a setting has. source: indices into `SOURCES`."""
    least = LOW if "threshold" in setting else t1.THRESHOLD
    keep = score.to(torch.bfloat16) > least  # as `detect` compares, in SAM 3's own type
    for k, name in enumerate(SOURCES[1:], 1):
        if name not in setting:
            keep &= source != k
    return keep


# --- counting -------------------------------------------------------------------------


def tally(masks: Tensor, true: Tensor, things: Tensor) -> Counts:
    """Sizes of masks (N, H, W) without void, and their overlaps with things (T,).

    true: (H, W) segment ids, NONE where void.
    """
    assert masks.shape[1:] == true.shape, (masks.shape, true.shape)
    scored = true != NONE
    on = (true[scored][:, None] == things).float()
    area, inter = [on.new_zeros(0)], [on.new_zeros(0, len(things))]
    for part in masks.split(BLOCK):
        flat = part[:, scored].float()
        area.append(flat.sum(1))
        inter.append(flat @ on)
    sizes, overlap = torch.cat(area), torch.cat(inter)
    return sizes.long().cpu().numpy(), overlap.round().long().cpu().numpy()


def owners(masks: Tensor, score: Tensor) -> Tensor:
    """`resolve_overlaps` a band of rows at a time: a pixel's owner depends on it alone."""
    return torch.cat(
        [resolve_overlaps(band, score) for band in masks.split(ROWS, dim=1)]
    )


def tally_owned(owner: Tensor, true: Tensor, things: Tensor, num: int) -> Counts:
    """`tally` of num masks that share no pixel, from each pixel's owner (H, W).

    A pixel on none of the T things is counted under T, which also holds for T = 0.
    """
    at = (true != NONE) & (owner >= 0)
    same = true[at][:, None] == things
    place = torch.arange(len(things), device=things.device) - len(things)
    thing = (same * place).sum(1) + len(things)
    pairs = torch.bincount(
        owner[at] * (len(things) + 1) + thing, minlength=num * (len(things) + 1)
    ).reshape(num, -1)
    return pairs.sum(1).cpu().numpy(), pairs[:, :-1].cpu().numpy()


def ious(sizes: np.ndarray, per_view: list[Counts]) -> np.ndarray:
    """Each thing's IoU (T,) with its best choice of masks. sizes: (T,) pixels."""
    view = np.repeat(np.arange(len(per_view)), [len(a) for a, _ in per_view])
    area = np.concatenate([a for a, _ in per_view])
    inter = np.concatenate([i for _, i in per_view])
    out = np.zeros(len(sizes))
    for t, size in enumerate(sizes.tolist()):
        at = inter[:, t] > 0
        out[t], _ = best_choice(size, view[at], inter[at, t], area[at])
    return out


def count(scene: str, own: Sam3ImageSegmenter, other: Sam3ImageSegmenter) -> dict:
    """Every evaluated thing of a room with its IoU under each setting."""
    data = data_of(scene)
    folder = DATA / data.name / scene
    images = Views.load(folder / f"{STEM}.npz").images
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    stored = Segmentation.load(folder / data.segments).instance_ids
    ids = np.where((gt.depth > 0) & (gt.instance_ids >= 0), gt.instance_ids, NONE)
    true, named = segments(ids, data.names(gt.classes), list(data.evaluated))
    names = {i: c for i, c in named.items() if c not in STUFF}
    device = "cuda"
    things = torch.tensor(list(names), dtype=torch.long, device=device)
    got: dict[str, list[Counts]] = {name_of(s): [] for s in SETTINGS}
    got["cached"] = []
    seconds, equal = dict.fromkeys(SOURCES, 0.0), 0
    for v, image in enumerate(images):
        parts = []
        for source, run in zip(
            SOURCES, (own.detect, other.detect, lambda x: on_crops(own, x)), strict=True
        ):
            torch.cuda.synchronize()
            start = time.perf_counter()
            parts.append(run(image))
            torch.cuda.synchronize()
            seconds[source] += time.perf_counter() - start
        score = torch.cat([p.score for p in parts])
        masks = torch.cat([p.masks for p in parts])
        lengths = torch.tensor([len(p.score) for p in parts], device=device)
        source = torch.arange(len(SOURCES), device=device).repeat_interleave(lengths)
        seen = torch.tensor(true[v], dtype=torch.long, device=device)
        area, inter = tally(masks, seen, things)
        for setting in SETTINGS:
            at = chosen(setting, score, source)
            if "overlap" in setting:
                keep = at.cpu().numpy()
                got[name_of(setting)].append((area[keep], inter[keep]))
                continue
            owner = owners(masks[at], score[at])
            pair = tally_owned(owner, seen, things, int(at.sum()))
            got[name_of(setting)].append(pair)
            if setting == WORKING:
                equal += same_masks(owner.cpu().numpy(), stored[v])
        old = torch.tensor(stored[v], dtype=torch.long, device=device)
        old = torch.where(old >= 0, old % ID_STRIDE, old)
        got["cached"].append(tally_owned(old, seen, things, int(old.max()) + 1))
    sizes = np.array([(true == i).sum() for i in names])
    best = {k: ious(sizes, per_view) for k, per_view in got.items()}
    check(best)
    return {
        "seconds": seconds,
        "equal": equal / stored.size,
        "masks": {
            k: sum(int((a > 0).sum()) for a, _ in per_view) / len(images)
            for k, per_view in got.items()
        },
        "objects": [
            {
                "id": i,
                "class": names[i],
                "pixels": int(sizes[t]),
                "views": int((true == i).any((1, 2)).sum()),
                "iou": {k: float(x[t]) for k, x in best.items()},
            }
            for t, i in enumerate(names)
        ],
    }


def same_masks(owner: np.ndarray, stored: np.ndarray) -> int:
    """Pixels on which two id maps (H, W) agree, ids matched by their largest overlap."""
    pairs = count_pairs(owner.ravel(), stored.ravel())
    best: dict[int, tuple[int, int]] = {}
    for a, b, k in zip(*(x.tolist() for x in pairs), strict=True):
        if (a < 0) == (b < 0):
            best[a] = max(best.get(a, (0, 0)), (k, b))
    return sum(k for k, _ in best.values())


def check(best: dict[str, np.ndarray]) -> None:
    """More masks lower no IoU: kept whole, or added under every other score."""
    for small, large in product(SETTINGS, SETTINGS):
        whole = "overlap" in small and small < large
        if whole or large == small | {"threshold"}:
            low, high = best[name_of(small)], best[name_of(large)]
            assert (high >= low - 1e-9).all(), (name_of(small), name_of(large))


# --- rooms ----------------------------------------------------------------------------


def scenes_of(name: str, split: str) -> list[str]:
    """A dataset's rooms: `ROOMS` of train, evenly spaced by name, or all of val."""
    if split != "train":
        return t1.scenes_of(t1.dataset(name), split)
    splits = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())["splits"]
    if name == "scannetpp":
        every = sorted(str(s) for s in splits["train"])
    else:
        both = {**splits["train"], **splits["train_extra"]}
        every = sorted(f"{s}_{cam}" for s, cam in both.items())
    at = np.linspace(0, len(every) - 1, ROOMS).round().astype(int)
    return [every[i] for i in at]


def segmenters(name: str) -> tuple[Sam3ImageSegmenter, Sam3ImageSegmenter]:
    """SAM 3 with a dataset's own prompts, and with those only the other lists have."""
    own = load_prompts([t1.dataset(name).prompts])
    other = [p for p in load_prompts(list(LISTS)) if p not in own]
    return (
        Sam3ImageSegmenter(prompts=tuple(own), threshold=LOW),
        Sam3ImageSegmenter(prompts=tuple(other), threshold=LOW),
    )


def count_all(split: str, *only: str) -> None:
    """Every missing room of a split, or of the named ones."""
    for name in ("hypersim", "scannetpp"):
        scenes = [s for s in only if data_of(s).name == name]
        own, other = segmenters(name)
        for scene in scenes if only else scenes_of(name, split):
            path = OUT / f"{scene}.json"
            if path.is_file():
                continue
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            row = count(scene, own, other)
            row["prompts"] = [len(own.prompts), len(other.prompts)]
            write(path, row)
            took = {k: round(s) for k, s in row["seconds"].items()}
            print(
                f"{scene}: {len(row['objects'])} objects, "
                f"{time.perf_counter() - start:.0f} s, {took}, "
                f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
                f"cached masks {row['equal']:.4f} equal",
                flush=True,
            )


# --- tables ---------------------------------------------------------------------------


def brought_back(rooms: list[dict], arm: str, least: int = LEAST) -> np.ndarray:
    """Per room (R, 2): the working setting's misses, and those the arm finds."""
    out = np.zeros((len(rooms), 2), int)
    for r, room in enumerate(rooms):
        for o in room["objects"]:
            if o["pixels"] >= least and o["iou"]["working"] <= PQ_IOU:
                out[r] += (1, o["iou"][arm] > PQ_IOU)
    return out


def interval(counts: np.ndarray) -> tuple[float, float]:
    """95 % interval of a pooled share, rooms (R, 2) resampled."""
    rng = np.random.default_rng(0)
    lost, back = counts[rng.integers(0, len(counts), (DRAWS, len(counts)))].sum(1).T
    low, high = np.percentile(back / np.maximum(lost, 1), (2.5, 97.5))
    return float(low), float(high)


def report(split: str) -> None:
    """Objects found and brought back per setting, pooled over a split's rooms."""
    for name in ("scannetpp", "hypersim"):
        scenes = scenes_of(name, split)
        rooms = [json.loads((OUT / f"{s}.json").read_text()) for s in scenes]
        rows = [o for room in rooms for o in room["objects"]]
        big = [o for o in rows if o["pixels"] >= LEAST]
        lost = int(brought_back(rooms, "working")[:, 0].sum())
        print(
            f"\n=== {name} {split}: {len(rooms)} rooms, {len(rows)} objects, ", end=""
        )
        print(f"{len(big)} of {LEAST}+ pixels, {lost} of these missed")
        took = {k: np.median([r["seconds"][k] for r in rooms]) for k in SOURCES}
        print(
            "median seconds a room | "
            + " | ".join(f"{k} {s:.0f}" for k, s in took.items())
        )
        equal = [r["equal"] for r in rooms]
        differ = [
            (o["id"], round(o["iou"]["working"], 3), round(o["iou"]["cached"], 3))
            for o in rows
            if (o["iou"]["working"] > PQ_IOU) != (o["iou"]["cached"] > PQ_IOU)
        ]
        print(f"cached masks: {min(equal):.4f} to {max(equal):.4f} of a room's pixels "
              f"equal, found differently: {differ}")  # fmt: skip
        print(
            f"setting | masks a view | found | found, {LEAST}+ | brought back, {LEAST}+"
        )
        for setting in sorted(SETTINGS, key=len):
            arm = name_of(setting)
            found = [np.mean([o["iou"][arm] > PQ_IOU for o in x]) for x in (rows, big)]
            counts = brought_back(rooms, arm)
            back, (low, high) = int(counts[:, 1].sum()), interval(counts)
            masks = np.mean([r["masks"][arm] for r in rooms])
            print(
                f"{arm} | {masks:.0f} | {found[0]:.3f} | {found[1]:.3f} | "
                f"{back} = {back / max(lost, 1):.2f} [{low:.2f}, {high:.2f}]"
            )
        singles = [name_of(frozenset([c])) for c in CHANGES] + [name_of(SETTINGS[-1])]
        print(f"\nfound by size | objects | working | {' | '.join(singles)}")
        for edge in SIZES:
            size = band(edge, SIZES)
            of = [o for o in rows if band(o["pixels"], SIZES) == size]
            cells = [
                f"{np.mean([o['iou'][a] > PQ_IOU for o in of]):.2f}"
                for a in ("working", *singles)
            ]
            print(f"{size} | {len(of)} | {' | '.join(cells)}")
        if name == "hypersim":
            missed = [o for o in big if o["iou"]["working"] <= PQ_IOU]
            print(f"\nbrought back, {LEAST}+ | missed | {' | '.join(DRAWN)}")
            for title, never in (("classes never asked for", True), ("others", False)):
                of = [o for o in missed if (o["class"] in NEVER_ASKED) == never]
                back = [sum(o["iou"][a] > PQ_IOU for o in of) for a in DRAWN]
                print(f"{title} | {len(of)} | {' | '.join(map(str, back))}")


# --- figure ---------------------------------------------------------------------------


def figure(split: str) -> None:
    """Shares brought back on a split, and the first setting that finds each object."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    fig = plt.figure(figsize=(13, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.25])
    axes = top.subplots(1, 2, sharey=True)
    for ax, (name, title) in zip(
        axes, (("scannetpp", "ScanNet++"), ("hypersim", "Hypersim")), strict=True
    ):
        rooms = [
            json.loads((OUT / f"{s}.json").read_text()) for s in scenes_of(name, split)
        ]
        lost = int(brought_back(rooms, "working")[:, 0].sum())
        for y, arm in enumerate(DRAWN):
            counts = brought_back(rooms, arm)
            part, (low, high) = counts[:, 1].sum() / lost, interval(counts)
            error = [[max(part - low, 0)], [max(high - part, 0)]]
            colour = "#1f77b4" if arm in CHANGES else "#7f7f7f"
            ax.barh(y, part, 0.7, color=colour, xerr=error, capsize=3)
            masks = np.mean([r["masks"][arm] for r in rooms])
            ax.text(high + 0.02, y, f"{masks:.0f}", va="center", fontsize=9)
        ax.axvline(1 / 3, color="0.3", lw=0.8, ls="--")
        masks = np.mean([r["masks"]["working"] for r in rooms])
        ax.set(
            title=f"{title} {split}: {lost} missed objects, {masks:.0f} masks a view",
            xlim=(0, 1.08), xlabel="share of the missed objects brought back",
        )  # fmt: skip
        ax.set_yticks(range(len(DRAWN)), DRAWN)
    axes[0].invert_yaxis()
    top.suptitle(
        f"Objects of {LEAST}+ pixels that SAM 3's working setting misses, found after a "
        "change\n(bound: masks chosen with the truth; bars: 95 % over rooms; number: "
        "masks a view; dashed: a third)"
    )
    folder = DATA / "hypersim" / BEDROOM
    images = Views.load(folder / f"{STEM}.npz").images
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    rows = json.loads((OUT / f"{BEDROOM}.json").read_text())["objects"]
    views = bottom.subplots(2, len(SHOWN))
    for (photo, ax), v in zip(views.T, SHOWN, strict=True):
        photo.imshow(images[v])
        out = 0.35 * images[v] / 255 + 0.55
        for r in rows:
            finds = [c for a, c in FIRST.items() if r["iou"][a] > PQ_IOU]
            out[gt.instance_ids[v] == r["id"]] = mpl.colors.to_rgb([*finds, NEVER][0])
        ax.imshow(out)
        for one in (photo, ax):
            one.set(xticks=[], yticks=[])
    views[0, 0].set_ylabel("photo")
    views[1, 0].set_ylabel("true objects")
    labels = ("working setting", *(f"with {a}" for a in list(FIRST)[1:]), "never")
    patches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (*FIRST.values(), NEVER)]
    bottom.legend(patches, labels, loc="outside lower center", ncols=3, frameon=False)
    bottom.suptitle(
        "Bedroom ai_006_007 (dev), views 18, 0, 12, 6: the first setting that finds "
        "each object"
    )
    fig.savefig(FIGURE, dpi=110)


def main() -> None:
    """Run one command on one split."""
    command, split, *only = sys.argv[1:]
    assert split in ("train", "dev", "val"), f"{split}: test is not read"
    {"count": count_all, "report": report, "figure": figure}[command](split, *only)


if __name__ == "__main__":
    main()
