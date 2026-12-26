"""E145a: the naming probe on the surface labels, its names given after or before the vote.

E158's surface labels (v0.2) decide which points form an object and keep SAM 3's names;
E136a's and E136d's probes name objects better but were only tried on E59d's objects.
Here the probe names the surface labels. A segment's vector is the mean DINOv3 token of
its pixels over all views (`e136a_pooled.patch_pooled`) next to its SAM 3 class one-hot.
The arms differ in what the probe names:

- *SAM 3*: nothing, v0.2 as it is.
- *things*: the finished objects; floor, wall and ceiling keep their names.
- *all*: the finished objects and floor, wall and ceiling.
- *before*: the linked masks, so the votes are cast for the probe's classes.
- *oracle*: every finished segment is named as the true object under most of its pixels.
- *E59d*, *E59d + probe*: the older lifted objects, without and with the probe.

The probes are fit on train scenes only, on E59d's objects, with the settings chosen
there: Hypersim E136a's *dino+sam* (lambda 1e-2), ScanNet++ E136d's *dino+sam p1*
(lambda 1e-2). E158 maps ScanNet++'s names to benchmark classes before the vote, so the
ScanNet++ probe is fit on SAM 3's classes mapped the same way.

`uv run python -m experiments.scripts.e145a_surface_names <command> <dev|val> [arm ...]`:
`fit` saves both probes for `src.panoptic_surface --names` to runs/e145a/probes (its
split is not used), `label` writes each arm's labels to runs/e145a (GPU), `score` scores them with E158's
scorer, `table` prints means and paired differences and `figure` draws the bedroom and
val's gains. Every command resumes.
"""

import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from scipy.stats import binomtest

from experiments.scripts import e134a_naming, e136a_pooled, e136b_scannetpp_probe
from experiments.scripts import e152n_table1 as t1
from experiments.scripts.e130a_label_errors import STEM, STUFF, mains
from experiments.scripts.e130c_scannetpp import VAGUE_NAME
from experiments.scripts.e136a_pooled import Dino
from experiments.scripts.e136d_balanced_probe import weights
from experiments.scripts.e141a_probe_readouts import coloured
from experiments.scripts.e144a_panst3r import pooled_dino, probes
from experiments.scripts.e158_surface import (
    ARMS,
    context,
    data_of,
    folder_of,
    geometry_of,
    label_scores,
    write,
)
from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.scannetpp.config import load_config
from src.panoptic_surface import Settings, panoptic_surface
from src.segmentation.base import Segmentation
from src.segmentation.linked import TOP100, working_associator
from src.segmentation.naming import Namer, relabelled
from src.segmentation.sam3 import load_prompts

OUT = Path("runs/e145a")
STORED = {"dev": Path("runs/e159/v02/labels"), "val": Path("runs/e159/val/labels")}
GEOMETRIES = {"dev": ("Déjà View", "LoopMap"), "val": tuple(ARMS)}
SAM3, OLD = "SAM 3", "E59d"
NAMED = (SAM3, "things", "all", "before", "oracle")
LAMBDA = 1e-2  # E136a's and E136d's choice, on train
KEYS = ("miou", "pq", "pq_th", "pq_agnostic", "floor right")
WORKERS = 6
BEDROOM, SHOWN = "ai_006_007_cam_00", (18, 0, 12, 6)
FIGURE = Path("experiments/figures/e145a_surface_names.jpg")


def scannetpp_probe() -> Namer:
    """E136d's *dino+sam p1*, SAM 3's classes mapped to the benchmark's."""
    data = t1.dataset("scannetpp")
    splits = load_config(Path("configs/scannetpp.yaml")).splits
    held = {s for k in ("dev", "val", "test") for s in splits[k]}
    caches = []
    for path in sorted(e136b_scannetpp_probe.CACHE.glob("*.npz")):
        if path.stem in held:
            continue
        with np.load(path) as f:
            cache = {k: f[k] for k in ("dino", "current", "target", "area")}
        mapped = data.names(dict(enumerate(cache["current"].tolist())))
        caches.append(cache | {"current": np.array(list(mapped.values()))})
    vocabulary = sorted({*data.evaluated, VAGUE_NAME})
    x, y, area = e136a_pooled.stacked(caches, "dino+sam", vocabulary)
    print(f"ScanNet++ probe fit on {len(caches)} scenes", flush=True)
    probe = e136a_pooled.fit(x, y, weights(y, area, 1.0), LAMBDA)
    raw = sorted(set(load_prompts([TOP100]).values()))
    alias = dict(zip(raw, data.names(dict(enumerate(raw))).values(), strict=True))
    return Namer(probe, tuple(vocabulary), alias)


def hypersim_probe() -> Namer:
    """E136a's *dino+sam*."""
    fitted, vocabulary = probes()
    return Namer(fitted["dino+sam"], tuple(vocabulary), {})


def probed(seg: Segmentation, views: Views, dino: Dino, fitted: Namer) -> dict:
    """The probe's name of every segment that has pixels, its own name for the rest."""
    found, x = pooled_dino(views, seg.instance_ids, dino)
    assert set(found) <= set(seg.classes), "pixels of a segment without a class"
    names = fitted.named(x, [seg.classes[i] for i in found])
    return seg.classes | dict(zip(found, names, strict=True))


def true_names(seg: Segmentation, gt: GroundTruth, names: Callable) -> dict[int, str]:
    """Each segment's main true object's class, its own over none."""
    main, true = (
        mains(seg.instance_ids, gt.instance_ids, gt.depth > 0),
        names(gt.classes),
    )
    return {i: true.get(main.get(i, -1), c) for i, c in seg.classes.items()}


def path_of(scene: str, arm: str, kind: str) -> Path:
    """Where one room's labels of an arm are."""
    return OUT / "labels" / f"{scene}__{arm}__{kind}.npz"


def scenes_in(split: str) -> list[str]:
    """Both datasets' scenes of a split."""
    return [
        s for n in ("scannetpp", "hypersim") for s in t1.scenes_of(t1.dataset(n), split)
    ]


def surface_arms(
    scene: str, split: str, arm: str, dino: Dino, fitted: Namer, kinds: list[str]
) -> dict[str, float]:
    """Write the wanted arms of one room and geometry; seconds of the naming."""
    data, folder = data_of(scene), folder_of(scene, split)
    views = Views.load(folder / f"{STEM}.npz")
    stored = Segmentation.load(STORED[split] / f"{scene}__{arm}__0.npz")
    start = time.perf_counter()
    named = probed(stored, views, dino, fitted)
    seconds = {"after": time.perf_counter() - start}
    things = {i: c if c in STUFF else named[i] for i, c in stored.classes.items()}
    out = {SAM3: stored, "all": relabelled(stored, named)}
    out["things"] = relabelled(stored, things)
    if "oracle" in kinds:
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        out["oracle"] = relabelled(stored, true_names(stored, gt, data.names))
    if "before" in kinds:
        geometry = geometry_of(scene, split, arm)
        masks = Segmentation.load(folder / data.segments)
        linked = working_associator().associate(masks, geometry)
        linked.classes = data.names(linked.classes)
        if split == "dev":
            again = panoptic_surface(views.images, geometry, linked, Settings.load())
            same = np.array_equal(again.segmentation.instance_ids, stored.instance_ids)
            assert same and again.segmentation.classes == stored.classes, scene
        start = time.perf_counter()
        linked.classes = probed(linked, views, dino, fitted)
        seconds["before"] = time.perf_counter() - start
        got = panoptic_surface(views.images, geometry, linked, Settings.load())
        out["before"] = got.segmentation
    for kind in kinds:
        out[kind].save(path_of(scene, arm, kind))
    return seconds


def old_arms(scene: str, split: str, dino: Dino, fitted: Namer) -> None:
    """E59d's objects with SAM 3's names and with the probe's."""
    data, folder = data_of(scene), folder_of(scene, split)
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    seg = e134a_naming.labelled(folder, dv, data.segments)[1]
    seg.classes = data.names(seg.classes)
    views = Views.load(folder / f"{STEM}.npz")
    seg.save(path_of(scene, OLD, SAM3))
    relabelled(seg, probed(seg, views, dino, fitted)).save(path_of(scene, OLD, "all"))


def label(split: str, kinds: list[str]) -> None:
    """Every missing label file of a split."""
    fitted = {True: hypersim_probe(), False: scannetpp_probe()}
    dino = Dino()
    for scene in scenes_in(split):
        own = fitted[scene.startswith("ai_")]
        for arm in GEOMETRIES[split]:
            todo = [k for k in kinds if not path_of(scene, arm, k).is_file()]
            if todo:
                seconds = surface_arms(scene, split, arm, dino, own, todo)
                write(OUT / "seconds" / f"{scene}__{arm}.json", seconds)
                print(
                    scene, arm, {k: round(s, 2) for k, s in seconds.items()}, flush=True
                )
        if not path_of(scene, OLD, "all").is_file():
            old_arms(scene, split, dino, own)
    print(f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def scored(scene: str, split: str, paths: list[Path]) -> None:
    """Score all label files of one room."""
    torch.set_num_threads(2)
    ctx = context(scene, split)
    for path in paths:
        row = label_scores(Segmentation.load(path), ctx)
        path.with_suffix(".json").write_text(json.dumps({"git": git_hash()} | row))


def score(split: str) -> None:
    """Score what is missing, rooms in parallel."""
    jobs = {}
    for scene in scenes_in(split):
        paths = sorted((OUT / "labels").glob(f"{scene}__*.npz"))
        jobs[scene] = [p for p in paths if not p.with_suffix(".json").is_file()]
    jobs = {k: v for k, v in jobs.items() if v}
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        list(pool.map(scored, jobs, [split] * len(jobs), jobs.values()))


def read(scenes: list[str], arm: str, kind: str) -> np.ndarray:
    """Scores (rooms, KEYS) of an arm."""
    rows = [
        json.loads(path_of(s, arm, kind).with_suffix(".json").read_text())
        for s in scenes
    ]
    return np.array([[r[k] for k in KEYS] for r in rows])


def table(split: str) -> None:
    """Means over rooms, then paired mIoU and PQ differences to v0.2."""
    for name in ("scannetpp", "hypersim"):
        scenes = t1.scenes_of(t1.dataset(name), split)
        print(f"\n{name} {split} ({len(scenes)}) | {' | '.join(KEYS)} | d mIoU | d PQ")
        for arm, kind in product((*GEOMETRIES[split], OLD), NAMED):
            if not path_of(scenes[0], arm, kind).with_suffix(".json").is_file():
                continue
            got, base = read(scenes, arm, kind), read(scenes, arm, SAM3)
            cells = [" | ".join(f"{x:.4f}" for x in np.nanmean(got, 0))]
            for k in (0, 1):
                d = got[:, k] - base[:, k]
                up, down = int((d > 0).sum()), int((d < 0).sum())
                p = binomtest(up, up + down).pvalue if up + down else 1.0
                error = d.std(ddof=1) / len(d) ** 0.5
                cells.append(f"{d.mean():+.3f} ({error:.3f}) {up}/{down} p {p:.3f}")
            print(f"{arm}, {kind} | {' | '.join(cells)}")


def figure() -> None:
    """The bedroom's classes before and after, and every val room's mIoU gain."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    folder = folder_of(BEDROOM, "dev")
    images = Views.load(folder / f"{STEM}.npz").images
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    before, after = (
        Segmentation.load(path_of(BEDROOM, "Déjà View", k)) for k in (SAM3, "things")
    )
    rows = {
        "SAM 3's names (v0.2)": (before.instance_ids, before.classes),
        "named by the probe": (after.instance_ids, after.classes),
        "true": (gt.instance_ids, gt.classes),
    }
    shown = {
        c for ids, names in rows.values() for i, c in names.items()
        if (ids[list(SHOWN)] == i).sum() > 300
    }  # fmt: skip
    palette = [*plt.get_cmap("tab20").colors, *plt.get_cmap("tab20b").colors]
    colours = dict(zip(sorted(shown), palette, strict=False))
    fig, axes = plt.subplots(5, 4, figsize=(12, 13), height_ratios=[1, 1, 1, 1, 1.25])
    for column, v in enumerate(SHOWN):
        axes[0, column].imshow(images[v])
        for ax, (title, (ids, names)) in zip(
            axes[1:4, column], rows.items(), strict=True
        ):
            ax.imshow(coloured(ids[v], names, colours))
            if not column:
                ax.set_ylabel(title)
    for ax in axes[:4].flat:
        ax.set(xticks=[], yticks=[])
    axes[0, 0].set_ylabel("photo")
    grid = axes[4, 0].get_gridspec()
    for ax in axes[4]:
        ax.remove()
    for k, name in enumerate(("scannetpp", "hypersim")):
        ax = fig.add_subplot(grid[4, 2 * k : 2 * k + 2])
        scenes = t1.scenes_of(t1.dataset(name), "val")
        old, new = (read(scenes, "Déjà View", x)[:, 0] for x in (SAM3, "things"))
        order, x = np.argsort(new - old), np.arange(len(scenes))
        up = new[order] > old[order]
        ax.vlines(
            x, old[order], new[order], colors=np.where(up, "tab:green", "tab:red")
        )
        ax.scatter(
            x, old[order], facecolors="none", edgecolors="0.4", label="SAM 3's names"
        )
        ax.scatter(x, new[order], color="black", s=18, label="probe's names")
        ax.set(title=f"{name} val, Déjà View", xticks=[], ylabel="mIoU", ylim=(0, 0.85))
        ax.set_xlabel("rooms, by gain")
        ax.legend(frameon=False, loc="upper left", ncols=2)
    patches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()]
    fig.legend(patches, colours, loc="lower center", ncols=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURE, dpi=110)


def main() -> None:
    """Run one command on one split."""
    command, split, *kinds = sys.argv[1:]
    assert split in STORED, f"{split}: test is not read"
    assert set(kinds) <= set(NAMED), kinds
    if command == "fit":
        hypersim_probe().save(OUT / "probes" / "hypersim.npz")
        scannetpp_probe().save(OUT / "probes" / "scannetpp.npz")
    elif command == "figure":
        figure()
    elif command == "label":
        label(split, kinds or list(NAMED))
    else:
        {"score": score, "table": table}[command](split)


if __name__ == "__main__":
    main()
