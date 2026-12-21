"""E136b: E136a's probe fit on ScanNet++ names ScanNet++ objects.

E136a's pooling, loss and lambda rule are kept; what changes is the dataset. Objects are
the working labels from SAM 3's top100 masks (E134a), each with its mean DINOv3 token
over its pixels in all views. Two probes: *dino* on that vector, *dino+sam* with SAM 3's
class (one of the 100 prompts) as a one-hot next to it.

- Target: the benchmark class (84 instance classes, wall, floor, ceiling; E130c) of the
  object's main true object, `otherprop` if that object is named outside the benchmark,
  as E136a kept NYU40's catch-alls. Objects over no true object are not fit.
- labelled: the ceiling arm of E141a. Each object takes the class of the true object
  under most of its pixels that carry a benchmark class; on none it keeps its own.

The gain of an arm over *current* is read with a 95% interval from resampling scenes.

`uv run python -m experiments.scripts.e136b_scannetpp_probe extract <folder> ...` caches
each scene in runs/e136b_features (one process per call, several calls may share the
folders); `... score --train=<f1,f2,...> --split=<dev|val> [--lambda=<l>]
[--workers=<n>] [--out=<dir>] <folder> ...` fits both probes, scores E134a's arms plus
theirs and checks *current* and *oracle* against runs/e134a_<split>; `... figure` draws
runs/e136b_{dev,val}.
"""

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

from experiments.scripts import e134a_naming, e136a_pooled
from experiments.scripts.e130a_label_errors import STEM, STUFF, mains
from experiments.scripts.e130c_scannetpp import SEGMENTS, benchmark, vocabulary
from experiments.scripts.e136a_pooled import NONE, Dino, Probe, patch_pooled
from experiments.scripts.e141a_probe_readouts import coloured
from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.scannetpp.config import load_config
from src.segmentation.base import Segmentation
from src.segmentation.linked import TOP100
from src.segmentation.sam3 import load_prompts

CACHE = Path("runs/e136b_features")
ARMS = ("dino", "dino+sam")
SHOWN = ("current", *ARMS, "oracle", "labelled")
RESAMPLES = 2000
OFFICE = Path("data/processed/scannetpp/7b6477cb95")


def voted(
    ids: np.ndarray, true: np.ndarray, names: dict[int, str], where: np.ndarray
) -> dict[int, str]:
    """Each object's main true object's class over the pixels `where`, if it has one."""
    main = mains(ids, true, where)
    return {o: names[t] for o, t in main.items() if t in names}


def extract(folder: Path, dino: Dino) -> dict[str, np.ndarray]:
    """One scene's label map and its objects' vector, SAM 3 class, targets and area."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    final = e134a_naming.labelled(folder, dv, SEGMENTS)[1]
    ids, objects = final.instance_ids, sorted(final.classes)
    sums, counts = 0.0, 0.0
    for v in range(len(views)):
        s, c = patch_pooled(dino(views.images[v]), ids[v], objects)
        sums, counts = sums + s, counts + c
    assert (counts > 0).all(), "objects without pixels"
    remap, things = vocabulary()
    names = benchmark(gt.classes, remap, things)
    valid = gt.depth > 0
    evaluated = [i for i, c in names.items() if c in things | STUFF]
    scored = valid & np.isin(gt.instance_ids, evaluated)
    target = voted(ids, gt.instance_ids, names, valid)
    best = voted(ids, gt.instance_ids, names, scored)
    return {
        "objects": np.array(objects),
        "dino": (sums / counts[:, None]).astype(np.float32),
        "current": np.array([final.classes[o] for o in objects]),
        "target": np.array([target.get(o, NONE) for o in objects]),
        "labelled": np.array([best.get(o, final.classes[o]) for o in objects]),
        "area": counts,
        "ids": ids,
    }


def load(folder: Path) -> dict[str, np.ndarray]:
    """One scene's cache."""
    with np.load(CACHE / f"{folder.name}.npz") as f:
        return dict(f)


def scored(folder: Path, probes: dict[str, Probe], prompted: list[str]) -> dict:
    """E134a's arms, both probes and the labelled vote on one scene, with the names."""
    torch.set_num_threads(2)
    cache = load(folder)
    objects = cache["objects"].tolist()
    names = {"labelled": cache["labelled"].tolist()}
    for arm, probe in probes.items():
        x = e136a_pooled.inputs(cache, "dino", prompted if "+" in arm else None)
        names[arm] = e136a_pooled.predict(probe, x)
    renamed = {k: dict(zip(objects, v, strict=True)) for k, v in names.items()}

    def rename(
        _views: Views,
        _masks: Segmentation,
        _owner: dict[int, int],
        current: dict[int, str],
        _prompts: dict[str, str],
    ) -> dict[str, dict[int, str]]:
        assert sorted(current) == objects, "cache from other labels"
        assert [current[o] for o in objects] == cache["current"].tolist()
        return renamed

    return e134a_naming.scene(folder, rename) | {"names": names}


def interval(rows: list[dict], arm: str, base: str = "current") -> tuple[float, float]:
    """95% interval of the pooled mIoU gain of arm over base, scenes resampled."""
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(RESAMPLES):
        some = [rows[i] for i in rng.integers(0, len(rows), len(rows)).tolist()]
        gains.append(e134a_naming.pooled(some, arm) - e134a_naming.pooled(some, base))
    low, high = np.percentile(gains, (2.5, 97.5)).tolist()
    assert low <= high, (low, high)
    return low, high


def fitted(train: list[dict], lam: float | None) -> tuple[dict[str, Probe], list[str]]:
    """Both probes, lambda by E136a's held-out rule unless given, and the prompts."""
    prompted = sorted(set(load_prompts([TOP100]).values()))
    probes = {}
    for arm in ARMS:
        best = lam if lam is not None else e136a_pooled.chosen(train, arm, prompted)
        x, y, w = e136a_pooled.stacked(train, arm, prompted)
        start = time.perf_counter()
        probes[arm] = e136a_pooled.fit(x, y, w, best)
        hit = e136a_pooled.accuracy(probes[arm], x, y, w)
        print(
            f"{arm}: lambda {best}, {len(y)} objects, {len(probes[arm].classes)} "
            f"classes, {time.perf_counter() - start:.0f} s, train accuracy {hit:.3f}",
            flush=True,
        )
    return probes, prompted


def score(folders: list[Path], flags: dict[str, str]) -> None:
    """Fit on the train caches and write out/e136b.json for the folders."""
    train = [load(Path(p)) for p in flags["train"].split(",")]
    lam = float(flags["lambda"]) if "lambda" in flags else None
    probes, prompted = fitted(train, lam)
    before = json.loads(
        Path(f"runs/e134a_{flags['split']}/e134a.json").read_text(encoding="utf-8")
    )["scenes"]
    log: dict = {"git": git_hash(), "scenes": {}}
    work = partial(scored, probes=probes, prompted=prompted)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(int(flags.get("workers", 1)), context) as pool:
        for f, s in zip(folders, pool.map(work, folders), strict=True):
            for arm in ("current", "oracle"):
                was = before[f.name]["arms"][arm]["iou_counts"]
                assert s["arms"][arm]["iou_counts"] == was, (f.name, arm)
            log["scenes"][f.name] = s
            got = {k: round(s["arms"][k]["metrics"]["miou"], 3) for k in SHOWN}
            print(f.name, got, flush=True)
    rows = list(log["scenes"].values())
    log["gain"] = {k: interval(rows, k) for k in SHOWN[1:]}
    out = Path(flags.get("out", f"runs/e136b_{flags['split']}"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "e136b.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    base = e134a_naming.pooled(rows, "current")
    for k, v in e134a_naming.summary(rows).items():
        if k in SHOWN:
            up = [
                r["arms"][k]["metrics"]["miou"]
                - r["arms"]["current"]["metrics"]["miou"]
                for r in rows
            ]
            print(f"  {k:8s}", {x: round(y, 3) for x, y in v.items()})
            print(f"           gain {v['miou_pooled'] - base:+.3f}",
                  [round(x, 3) for x in log["gain"].get(k, (0.0, 0.0))],
                  f"scenes up {sum(u > 0 for u in up)}, down {sum(u < 0 for u in up)}",
                  flush=True)  # fmt: skip


def class_iou(rows: list[dict], arm: str) -> dict[str, float]:
    """IoU of each class pooled over the scenes; its mean is the pooled mIoU."""
    counts: dict[str, list[int]] = {}
    for r in rows:
        for c, n in r["arms"][arm]["iou_counts"].items():
            both = counts.setdefault(c, [0, 0])
            both[0] += n["intersection"]
            both[1] += n["union"]
    return {c: i / u for c, (i, u) in counts.items() if u}


def shares(folders: list[Path]) -> dict[str, float]:
    """Each target class's share of the area the probe is fit on, in percent."""
    area: dict[str, float] = {}
    for f in folders:
        cache = load(f)
        for c, a in zip(cache["target"].tolist(), cache["area"].tolist(), strict=True):
            if c != NONE:
                area[c] = area.get(c, 0.0) + a
    whole = sum(area.values())
    return {c: 100 * a / whole for c, a in area.items()}


def figure(folder: Path = OFFICE, shown: tuple[int, ...] = (14, 11)) -> None:
    """The office's names per arm, each split's gains, and val's change per class."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    logs = {
        s: json.loads(Path(f"runs/e136b_{s}/e136b.json").read_text(encoding="utf-8"))
        for s in ("dev", "val")
    }
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    cache = load(folder)
    remap, things = vocabulary()
    objects = cache["objects"].tolist()
    got = logs["dev"]["scenes"][folder.name]["names"]
    named = {
        "SAM 3's names (current)": cache["current"].tolist(),
        "probe (dino+sam)": got["dino+sam"],
        "best vote of the truth (labelled)": got["labelled"],
    }
    maps = {
        k: (cache["ids"], dict(zip(objects, v, strict=True))) for k, v in named.items()
    } | {"true objects": (gt.instance_ids, dict(gt.classes))}
    maps = {k: (i, benchmark(c, remap, things)) for k, (i, c) in maps.items()}
    area: dict[str, int] = {}
    for ids, names in maps.values():
        some, n = np.unique(ids[list(shown)], return_counts=True)
        for o, a in zip(some.tolist(), n.tolist(), strict=True):
            if names.get(o) in things | STUFF:
                area[names[o]] = area.get(names[o], 0) + a
    palette = [*mpl.colormaps["tab20"].colors, *mpl.colormaps["tab20b"].colors]
    largest = sorted(area, key=area.__getitem__, reverse=True)[: len(palette)]
    colours = dict(zip(largest, palette, strict=False))
    fig = plt.figure(figsize=(20, 3.4 * len(shown) + 6.8))
    grid = fig.add_gridspec(
        len(shown) + 2, 1, height_ratios=[3.4] * len(shown) + [1, 5], hspace=0.12
    )
    for row, v in enumerate(shown):
        axes = grid[row].subgridspec(1, 5, wspace=0.03).subplots()
        axes[0].imshow(views.images[v])
        axes[0].set_title(f"ScanNet++ office, view {v}")
        for ax, (title, (ids, names)) in zip(axes[1:], maps.items(), strict=True):
            ax.imshow(coloured(ids[v], names, colours))
            ax.set_title(title)
        for ax in axes:
            ax.axis("off")
    key = fig.add_subplot(grid[len(shown)])
    key.axis("off")
    patches = [mpl.patches.Patch(color=c, label=k) for k, c in colours.items()]
    key.legend(handles=patches, ncol=10, loc="center", frameon=False)
    ax, right = grid[len(shown) + 1].subgridspec(1, 2, wspace=0.12).subplots()
    for j, (split, log) in enumerate(logs.items()):
        rows = list(log["scenes"].values())
        base = e134a_naming.pooled(rows, "current")
        for i, k in enumerate(SHOWN[1:]):
            x, gain = i + (j - 0.5) * 0.4, e134a_naming.pooled(rows, k) - base
            low, high = log["gain"][k]
            ax.bar(x, gain, 0.36, color=f"C{j}",
                   label=f"{split} ({len(rows)} scenes), SAM 3 {base:.3f}"
                   if i == 0 else None)  # fmt: skip
            ax.plot([x, x], [low, high], color="k", lw=1.5)
            change = [
                r["arms"][k]["metrics"]["miou"]
                - r["arms"]["current"]["metrics"]["miou"]
                for r in rows
            ]
            ax.scatter([x + 0.1] * len(rows), change, s=10, color="grey", zorder=3)
            ax.text(x - 0.17, gain + 0.005, f"{gain:+.3f}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(SHOWN) - 1), SHOWN[1:])
    ax.set_ylabel("mIoU, arm - SAM 3's names")
    ax.set_title("Bars: pooled mIoU gain, line: 95% over scenes, dots: scenes")
    ax.legend(loc="upper left")
    rows = list(logs["val"]["scenes"].values())
    before, after = class_iou(rows, "current"), class_iou(rows, "dino+sam")
    split = load_config(Path("configs/scannetpp.yaml")).splits["train"]
    share = shares([folder.parent / k for k in split])
    used = {n for r in rows for n in r["names"]["dino+sam"]}
    floor = min(share.values())
    for never, colour in ((False, "C0"), (True, "C3")):
        some = [c for c in before if (c not in used) == never]
        change = [after.get(c, 0.0) - before[c] for c in some]
        label = "never named by the probe" if never else "named by the probe"
        right.scatter([share.get(c, floor) for c in some], change, s=22, color=colour,
                      label=f"{label}: {len(some)} classes")  # fmt: skip
        for c, d in zip(some, change, strict=True):
            if abs(d) > 0.3:
                right.annotate(c, (share.get(c, floor), d), fontsize=8)
    right.axhline(0, color="grey", lw=0.8)
    right.set_xscale("log")
    right.set_xlabel("share of the training area, % (the weight in the probe's loss)")
    right.set_ylabel("IoU of a class, probe (dino+sam) - SAM 3")
    right.set_title("Val: large classes gain, small ones are never named")
    right.legend(loc="upper left")
    fig.suptitle(
        "E136b: same objects, only their names change. Colour: class; white: none. "
        "The two office views with the most renamed pixels",
        y=0.92,
    )
    path = Path("experiments/figures/e136b_scannetpp_probe.jpg")
    fig.savefig(path, dpi=100, bbox_inches="tight", pil_kwargs={"quality": 88})
    print(path)


def main() -> None:
    """Cache the scenes, score a split, or draw the figure."""
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "figure":
        figure()
        return
    flags = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    folders = [Path(a) for a in rest if not a.startswith("--")]
    if command == "score":
        score(folders, flags)
        return
    assert command == "extract", command
    CACHE.mkdir(parents=True, exist_ok=True)
    dino = Dino()
    for folder in folders:
        if (CACHE / f"{folder.name}.npz").exists():
            continue
        if not Segmentation.load(folder / SEGMENTS).classes:
            print(f"{folder.name}: SAM 3 found no masks, skipped", flush=True)
            continue
        start = time.perf_counter()
        np.savez_compressed(CACHE / folder.name, **extract(folder, dino))
        print(f"{folder.name}: {time.perf_counter() - start:.0f} s", flush=True)
    print(f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
