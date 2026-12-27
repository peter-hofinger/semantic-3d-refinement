"""E178a (issue #178): the label scores against the number of photos the method is given.

A room's 20 cached photos are cut to E101a's nested sets of 4, 7, 13 and 20. Every stage
sees only the given photos: Déjà View predicts their geometry, the cached SAM 3 masks
(made photo by photo) are linked on it, and two methods label the points:

- *lifted*: the linked masks, fragments under 500 px joined to what they touch (E152n);
- *surface*: v0.2's surface labels, where photos vote on each other's points;

with *PanSt3R v2* on the same photos beside them (`e144a_panst3r_predict --photos`, its
own environment). All are scored on the 4 photos that every set holds, by E158's
`label_scores` on the output and the truth cut to them. It compares labels per pixel, so
no predicted point enters a score. The *lead* is surface minus lifted, per room. A
second reading scores each output on all the photos it was given: 4 photos cannot show
whether an object keeps one id over many.

Two readings separate why a lead may shrink. The control `4*` gives both methods 4
photos with the depth and cameras that Déjà View predicts from all 20: few votes, good
geometry. `seen_elsewhere` is the share of the scored pixels whose true point another
given photo sees; only there can photos vote on each other.

`uv run python -m experiments.scripts.e178a_photo_count <command> <dev|val>`: `label`
writes geometry and labels to runs/e178a (GPU), `score` the scores, after checking that
20 photos repeat the stored results of v0.2, E152n and PanSt3R v2, `report` prints the
tables, `figure` draws the curves and the bedroom. `label` and `score` resume.

E178b adds *surface, 25 px a photo*: v0.2 drops things under 500 px over all given
photos, chosen at 20 photos, so with fewer it drops more of them. Here the limit is the
same share per given photo, and 20 photos must give v0.2's labels again.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch

from experiments.scripts import e152m_unified as m
from experiments.scripts import e152n_table1 as t1
from experiments.scripts import e158_surface as e158
from experiments.scripts.e101a_views import nested_ladder, slice_masks
from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e145a_surface_names import BEDROOM, STORED, scenes_in
from experiments.scripts.e158_surface import context, data_of, folder_of, of_photos
from experiments.scripts.e158_surface_figures import instance_colours, painted
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.panoptic_surface import Settings, panoptic_surface, timed
from src.segmentation.base import Segmentation

OUT = Path("runs/e178a")
FIGURE = Path("experiments/figures/e178a_photo_count.jpg")
LADDER = {str(len(s)): s for s in nested_ladder(20)[1:]}
CORE = LADDER["4"]
CONTROL = "4*"  # 4 photos on the geometry of 20
GIVEN = {**LADDER, CONTROL: CORE}
LIFTED, SURFACE, PANST3R = METHODS = ("lifted", "surface", "PanSt3R v2")
SCALED = "surface, 25 px a photo"
DV = "Déjà View"
KEYS = {"pq_th": "PQ things", "miou": "mIoU", "pq_agnostic": "PQ, any name"}
SLACK = 0.02  # of the depth, v0.2's own test of whether a photo sees a point
SAME = 1e-9
WORKERS = 5
SHOWN = (0, 6)  # the bedroom's presentation views that are scored
COLOURS = dict(zip(METHODS, ("#7f7f7f", "#d62728", "#1f77b4"), strict=True))


# --- labels ---------------------------------------------------------------------------


def label_path(method: str, given: str, scene: str) -> Path:
    """Where a method's labels of the given photos are."""
    if method == PANST3R and given == "20" and e158.panst3r_path(scene).is_file():
        return e158.panst3r_path(scene)
    folder = "panst3r" if method == PANST3R else method
    return OUT / folder / given / f"{scene}.npz"


def lift(
    linked: Segmentation, geometry: Geometry, valid: np.ndarray, path: Path
) -> str:
    """Write E152n's labels from the linked masks."""
    torch.set_num_threads(3)
    seg, seconds = timed(e158.absorbed, linked, geometry, valid)
    seg.save(path)
    return f"{path.stem} {path.parent.name} lifted {seconds:.1f} s"


def scaled(split: str) -> None:
    """E178b: v0.2 with its size limit per given photo, on `label`'s geometry."""
    cfg = Settings.load()
    each = cfg.labels.least // len(LADDER["20"])
    for scene, (given, photos) in product(scenes_in(split), LADDER.items()):
        path = label_path(SCALED, given, scene)
        if path.is_file():
            continue
        folder, data = folder_of(scene, split), data_of(scene)
        images = Views.load(folder / f"{STEM}.npz").images[photos]
        masks = slice_masks(Segmentation.load(folder / data.segments), photos)
        geometry = (
            e158.geometry_of(scene, split, DV)
            if given == "20"
            else Geometry.load(OUT / "geometry" / given / f"{scene}.npz")
        )
        linked = m.linked(masks, geometry, "A", {})
        linked.classes = data.names(linked.classes)
        limit = replace(cfg, labels=replace(cfg.labels, least=each * len(photos)))
        seg = panoptic_surface(images, geometry, linked, limit).segmentation
        if given == "20":
            old = Segmentation.load(label_path(SURFACE, given, scene))
            assert np.array_equal(seg.instance_ids, old.instance_ids), scene
        seg.save(path)
        print(scene, given, len(seg.classes), flush=True)


def label(split: str) -> None:
    """Both of our methods on every set of photos; the CPU's part in a pool."""
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        label_rooms(split, pool)


def label_rooms(split: str, pool: ProcessPoolExecutor) -> None:
    """Every room and set of photos without labels."""
    predict, cfg, waiting = t1.dejaview_predictor(), Settings.load(), []
    for scene, (given, photos) in product(scenes_in(split), GIVEN.items()):
        if all(label_path(x, given, scene).is_file() for x in (LIFTED, SURFACE)):
            continue
        waiting = e158.drained(waiting, WORKERS)
        folder, data = folder_of(scene, split), data_of(scene)
        views = of_photos(Views.load(folder / f"{STEM}.npz"), photos)
        masks = slice_masks(Segmentation.load(folder / data.segments), photos)
        valid = GroundTruth.load(folder / f"gt_{STEM}.npz").depth[photos] > 0
        if given in ("20", CONTROL):
            geometry = of_photos(e158.geometry_of(scene, split, DV), photos)
            seconds = {}
        else:
            geometry, spent = timed(predict, views)
            seconds = {"geometry": spent}
            geometry.save(OUT / "geometry" / given / f"{scene}.npz")
        linked, seconds["link"] = timed(m.linked, masks, geometry, "A", {})
        path = label_path(LIFTED, given, scene)
        waiting.append(pool.submit(lift, linked, geometry, valid, path))
        named = replace(linked, classes=data.names(linked.classes))
        got = panoptic_surface(views.images, geometry, named, cfg)
        got.segmentation.save(label_path(SURFACE, given, scene))
        seconds |= got.seconds
        e158.write(OUT / "seconds" / given / f"{scene}.json", seconds)
        print(scene, given, {k: round(s, 1) for k, s in seconds.items()}, flush=True)
    e158.drained(waiting, 0)


# --- scores ---------------------------------------------------------------------------


def seen_elsewhere(
    gt: GroundTruth, views: Views, scored: np.ndarray, given: np.ndarray
) -> float:
    """Share of the scored photos' true points that another given photo sees.

    A photo sees a point that lands in its image within `SLACK` of the depth there.
    """
    assert np.isin(scored, given).all(), (scored, given)
    _, height, width = gt.depth.shape
    cameras = Geometry(gt.depth, gt.depth, views.intrinsics, views.cam_to_world)
    points = of_photos(cameras, scored).world_points().astype(np.float64)
    seen, total = 0, 0
    for own, lifted in zip(scored, points, strict=True):
        p = lifted[gt.depth[own] > 0]
        found = np.zeros(len(p), bool)
        for v in given[given != own]:
            pose, k = views.cam_to_world[v].astype(np.float64), views.intrinsics[v]
            cam = (p - pose[:3, 3]) @ pose[:3, :3]
            z = cam[:, 2]
            ahead = np.where(z > 0, z, np.inf)
            x = np.floor(k[0, 0] * cam[:, 0] / ahead + k[0, 2])
            y = np.floor(k[1, 1] * cam[:, 1] / ahead + k[1, 2])
            inside = (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
            at = y[inside].astype(int), x[inside].astype(int)
            depth = gt.depth[v][at]
            near = (depth > 0) & (np.abs(z[inside] - depth) <= SLACK * depth)
            found[np.flatnonzero(inside)[near]] = True
        seen, total = seen + int(found.sum()), total + len(p)
    return seen / total


def repeats(scene: str, split: str, method: str, got: dict) -> bool:
    """Whether a stored result exists; if so 20 photos on all 20 must repeat it."""
    seg = Segmentation.load(label_path(method, "20", scene))
    row = {LIFTED: f"{e158.LIFTED}, {DV}", PANST3R: e158.PANST3R}
    if method == SURFACE:
        stored = Segmentation.load(STORED[split] / f"{scene}__{DV}__0.npz")
        same = np.array_equal(seg.instance_ids, stored.instance_ids)
        assert same and seg.classes == stored.classes, f"{scene}: not v0.2"
    else:
        if not e158.path_of(row[method], scene).is_file():
            return False
        old = json.loads(e158.path_of(row[method], scene).read_text())
        off = {k: (got[k], old[k]) for k in KEYS if not abs(got[k] - old[k]) <= SAME}
        assert not off, f"{scene} {method}: {off}"
    return True


def scored(scene: str, split: str) -> str:
    """Score one room's labels on the 4 photos, keeping what is scored already."""
    torch.set_num_threads(3)
    path = OUT / "scores" / f"{scene}.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    folder = folder_of(scene, split)
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    views, ctx = Views.load(folder / f"{STEM}.npz"), context(scene, split, CORE)
    truth = Segmentation(ctx["gt"].instance_ids, dict(gt.classes))
    perfect = {e158.label_scores(truth, ctx)[k] for k in KEYS}
    assert {x for x in perfect if np.isfinite(x)} == {1.0}, (scene, perfect)
    room = {
        "seen": {n: seen_elsewhere(gt, views, CORE, s) for n, s in LADDER.items()},
        "scores": old.get("scores", {}),
        "own": old.get("own", {}),
    }
    whole = {n: context(scene, split, s) for n, s in LADDER.items()}
    done = set(room["scores"])
    for method, (given, photos) in product((*METHODS, SCALED), GIVEN.items()):
        if method in done or (method in (PANST3R, SCALED) and given == CONTROL):
            continue
        seg = Segmentation.load(label_path(method, given, scene))
        assert len(seg.instance_ids) == len(photos), (scene, method, given)
        four = of_photos(seg, np.searchsorted(photos, CORE))
        got = e158.label_scores(four, ctx)
        room["scores"].setdefault(method, {})[given] = {k: got[k] for k in KEYS}
        own = e158.label_scores(seg, whole[str(len(photos))])
        room["own"].setdefault(method, {})[given] = {k: own[k] for k in KEYS}
    room["repeats"] = {
        x: repeats(scene, split, x, room["own"][x]["20"]) for x in METHODS
    }
    e158.write(path, room)
    return f"{scene} " + " ".join(
        f"{method} {room['scores'][method]['4']['pq_th']:.3f}" for method in METHODS
    )


def score(split: str) -> None:
    """Score every room that lacks a method's scores, in parallel."""
    paths = {s: OUT / "scores" / f"{s}.json" for s in scenes_in(split)}
    left = [
        s
        for s, path in paths.items()
        if not path.is_file() or SCALED not in json.loads(path.read_text())["scores"]
    ]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for line in pool.map(scored, left, [split] * len(left)):
            print(line, flush=True)


# --- tables ---------------------------------------------------------------------------


def read(name: str, split: str) -> list[dict]:
    """The rooms' scores of one dataset."""
    scenes = t1.scenes_of(t1.dataset(name), split)
    return [json.loads((OUT / "scores" / f"{s}.json").read_text()) for s in scenes]


def column(
    rooms: list[dict], method: str, given: str, key: str, on: str = "scores"
) -> np.ndarray:
    """One score per room on the 4 photos, or on its `own`; nan if nothing to count."""
    return np.array([r[on][method][given][key] for r in rooms], float)


def lead(
    rooms: list[dict], given: str, key: str, on: str = "scores", ours: str = SURFACE
) -> np.ndarray:
    """Surface, or another method, minus lifted per room."""
    return column(rooms, ours, given, key, on) - column(rooms, LIFTED, given, key, on)


def mean_error(x: np.ndarray) -> tuple[float, float]:
    """Mean and standard error over the rooms that have a value."""
    x = x[np.isfinite(x)]
    assert len(x) > 1, "a spread needs two rooms"
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def spread(x: np.ndarray) -> str:
    """`mean +- standard error (rooms above / below 0)`."""
    mean, error = mean_error(x)
    return f"{mean:+.3f} +- {error:.3f} ({(x > 0).sum()} / {(x < 0).sum()})"


def report(split: str) -> None:
    """Scores, leads and the prediction, per dataset."""
    for name in ("scannetpp", "hypersim"):
        rooms = read(name, split)
        print(f"\n=== {name} {split}: {len(rooms)} rooms, scored on photos {CORE}")
        seen = [f"{100 * np.mean([r['seen'][n] for r in rooms]):.0f}" for n in LADDER]
        print(f"pixels that another given photo sees (%) | {' | '.join(seen)}")
        same = {x: sum(r["repeats"][x] for r in rooms) for x in METHODS}
        print(f"rooms whose stored result 20 photos repeat | {same}")
        for (key, title), on in product(KEYS.items(), ("scores", "own")):
            where = "on the 4 photos" if on == "scores" else "on the photos given"
            print(f"\n{title}, {where} | {' | '.join(GIVEN)}")
            for method in (*METHODS, SCALED):
                cells = [
                    f"{np.nanmean(column(rooms, method, n, key, on)):.3f}"
                    if n in rooms[0]["scores"][method]
                    else "-"
                    for n in GIVEN
                ]
                print(f"{method} | {' | '.join(cells)}")
            leads = [spread(lead(rooms, n, key, on)) for n in GIVEN]
            print(f"lead | {' | '.join(leads)}")
            leads = [spread(lead(rooms, n, key, on, SCALED)) for n in LADDER]
            print(f"lead, 25 px a photo | {' | '.join(leads)}")
            grows = lead(rooms, "20", key, on) - lead(rooms, "4", key, on, SCALED)
            print(f"lead(20) - lead(4), 25 px a photo | {spread(grows)}")
            back = lead(rooms, "4", key, on, SCALED) - lead(rooms, "4", key, on)
            print(f"brought back at 4 by the limit | {spread(back)}")
            for a, b in (("20", "4"), (CONTROL, "4"), ("20", CONTROL)):
                grows = lead(rooms, a, key, on) - lead(rooms, b, key, on)
                print(f"lead({a}) - lead({b}) | {spread(grows)}")


# --- figure ---------------------------------------------------------------------------


def curves(axes: np.ndarray, split: str) -> None:
    """PQ things against the photos, and the lead, for both datasets."""
    x = [int(n) for n in LADDER]
    for row, (name, title) in zip(
        axes, (("scannetpp", "ScanNet++"), ("hypersim", "Hypersim")), strict=True
    ):
        rooms = read(name, split)
        for method in METHODS:
            y = [np.nanmean(column(rooms, method, n, "pq_th")) for n in LADDER]
            row[0].plot(x, y, "o-", color=COLOURS[method], label=method)
            if method != PANST3R:
                y = np.nanmean(column(rooms, method, CONTROL, "pq_th"))
                row[0].plot(4, y, "o", mfc="none", ms=11, color=COLOURS[method])
        y = [np.nanmean(column(rooms, SCALED, n, "pq_th")) for n in LADDER]
        row[0].plot(x, y, "^:", color=COLOURS[SURFACE], label=SCALED)
        row[0].set(
            title=f"{title} {split}, {len(rooms)} rooms", ylabel="PQ things, 4 photos"
        )
        row[0].set_ylim(bottom=0)
        for on, shift, style, text in (
            ("scores", 0, "ko-", "scored on the same 4 photos"),
            ("own", 0.25, "C1s--", "scored on all photos given"),
        ):
            pairs = [mean_error(lead(rooms, n, "pq_th", on)) for n in LADDER]
            mean, error = np.array(pairs).T
            where = np.array(x) + shift
            row[1].errorbar(where, mean, 2 * error, fmt=style, capsize=3, label=text)
        mean, error = mean_error(lead(rooms, CONTROL, "pq_th"))
        row[1].errorbar(4.6, mean, 2 * error, fmt="ko", mfc="none", ms=11, capsize=3)
        row[1].axhline(0, color="0.5", lw=0.8, ls="--")
        row[1].set(title="lead: surface minus lifted", ylabel="difference in PQ things")
        for ax in row:
            ax.set(xticks=x, xlabel="photos given")


def figure(split: str) -> None:
    """The split's curves and the bedroom's objects at 4 and 20 photos."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    fig = plt.figure(figsize=(14, 10.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.6, 1])
    axes = top.subplots(2, 2)
    curves(axes, split)
    for ax in axes[0]:
        ax.legend(frameon=False)
    top.suptitle(
        "Label scores against the number of photos the method is given\n"
        "(bars: two standard errors over rooms; open circles: 4 photos on the geometry "
        "predicted from 20)"
    )
    ctx, at = context(BEDROOM, "dev", CORE), np.searchsorted(CORE, SHOWN)
    names = ctx["data"].names(ctx["gt"].classes)
    panels = {"photo": ctx["image"] / 255}
    truth = Segmentation(ctx["gt"].instance_ids, names)
    panels["true objects"] = painted(
        truth.instance_ids, instance_colours(truth, ctx, names)
    )
    for given, method in product(("4", "20"), (LIFTED, SURFACE)):
        seg = Segmentation.load(label_path(method, given, BEDROOM))
        seg = of_photos(seg, np.searchsorted(LADDER[given], CORE))
        present = set(np.unique(seg.instance_ids).tolist())
        named = ctx["data"].names(seg.classes)
        named = {i: c for i, c in named.items() if i in present}
        panels[f"{method}, {given} photos"] = painted(
            seg.instance_ids, instance_colours(seg, ctx, named)
        )
    grid = bottom.subplots(len(SHOWN), len(panels))
    for column_, (title, image) in zip(grid.T, panels.items(), strict=True):
        column_[0].set_title(title)
        for ax, v in zip(column_, at, strict=True):
            ax.imshow(image[v])
            ax.set(xticks=[], yticks=[])
    bottom.suptitle(
        f"Bedroom ai_006_007 (dev), views {SHOWN[0]} and {SHOWN[1]}: an object has the "
        "colour of the true object it overlaps best, pale if none"
    )
    fig.savefig(FIGURE, dpi=110)


def main() -> None:
    """Run one command on one split."""
    command, split = sys.argv[1:]
    assert split in STORED, f"{split}: test is not read"
    {
        "label": label,
        "scaled": scaled,
        "score": score,
        "report": report,
        "figure": figure,
    }[command](split)


if __name__ == "__main__":
    main()
