"""E178a (issue #178): the label scores against the number of photos the method is given.

A room's 20 cached photos are cut to E101a's nested sets of 4, 7, 13 and 20. Every stage
sees only the given photos: Déjà View predicts their geometry, the cached SAM 3 masks
(made photo by photo) are linked on it, and two methods label the points:

- *lifted*: the linked masks, fragments under 500 px joined to what they touch (E152n);
- *surface*: v0.2's surface labels, where photos vote on each other's points;

with *PanSt3R v2* on the same photos beside them (`e144a_panst3r_predict --photos`, its
own environment). All are scored on the 4 photos that every set holds, by E158's
`label_scores` on the output and the truth cut to them. It compares labels per pixel, so
no predicted point enters a score. The *lead* is surface minus lifted, per room.

Two readings separate why a lead may shrink. The control `4*` gives both methods 4
photos with the depth and cameras that Déjà View predicts from all 20: few votes, good
geometry. `seen_elsewhere` is the share of the scored pixels whose true point another
given photo sees; only there can photos vote on each other.

`uv run python -m experiments.scripts.e178a_photo_count <command> <dev|val>`: `label`
writes geometry and labels to runs/e178a (GPU), `score` the scores, after checking that
20 photos repeat the stored results of v0.2, E152n and PanSt3R v2, `report` prints the
tables, `figure` draws the curves and the bedroom. `label` and `score` resume.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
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


def label(split: str) -> None:
    """Both of our methods on every set of photos, for every room without them."""
    predict, cfg = t1.dejaview_predictor(), Settings.load()
    for scene, (given, photos) in product(scenes_in(split), GIVEN.items()):
        if label_path(SURFACE, given, scene).is_file():
            continue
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
        lifted, seconds["absorb"] = timed(e158.absorbed, linked, geometry, valid)
        lifted.save(label_path(LIFTED, given, scene))
        linked.classes = data.names(linked.classes)
        got = panoptic_surface(views.images, geometry, linked, cfg)
        got.segmentation.save(label_path(SURFACE, given, scene))
        seconds |= got.seconds
        e158.write(OUT / "seconds" / given / f"{scene}.json", seconds)
        print(scene, given, {k: round(s, 1) for k, s in seconds.items()}, flush=True)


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


def repeats(scene: str, split: str, method: str) -> dict[str, float]:
    """The method's scores at 20 photos on all 20; they must be the stored ones."""
    seg = Segmentation.load(label_path(method, "20", scene))
    got = e158.label_scores(seg, context(scene, split))
    row = {LIFTED: f"{e158.LIFTED}, {DV}", PANST3R: e158.PANST3R}
    if method == SURFACE:
        stored = Segmentation.load(STORED[split] / f"{scene}__{DV}__0.npz")
        same = np.array_equal(seg.instance_ids, stored.instance_ids)
        assert same and seg.classes == stored.classes, f"{scene}: not v0.2"
    elif e158.path_of(row[method], scene).is_file():
        old = json.loads(e158.path_of(row[method], scene).read_text())
        off = {k: (got[k], old[k]) for k in KEYS if not abs(got[k] - old[k]) <= SAME}
        assert not off, f"{scene} {method}: {off}"
    return {k: got[k] for k in KEYS}


def scored(scene: str, split: str) -> str:
    """Score one room's labels on the 4 photos."""
    torch.set_num_threads(3)
    folder = folder_of(scene, split)
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    views, ctx = Views.load(folder / f"{STEM}.npz"), context(scene, split, CORE)
    truth = Segmentation(ctx["gt"].instance_ids, dict(gt.classes))
    perfect = {e158.label_scores(truth, ctx)[k] for k in KEYS}
    assert {x for x in perfect if np.isfinite(x)} == {1.0}, (scene, perfect)
    room = {
        "all 20": {method: repeats(scene, split, method) for method in METHODS},
        "seen": {n: seen_elsewhere(gt, views, CORE, s) for n, s in LADDER.items()},
        "scores": {},
    }
    for method, (given, photos) in product(METHODS, GIVEN.items()):
        if method == PANST3R and given == CONTROL:
            continue
        seg = Segmentation.load(label_path(method, given, scene))
        assert len(seg.instance_ids) == len(photos), (scene, method, given)
        four = of_photos(seg, np.searchsorted(photos, CORE))
        got = e158.label_scores(four, ctx)
        room["scores"].setdefault(method, {})[given] = {k: got[k] for k in KEYS}
    e158.write(OUT / "scores" / f"{scene}.json", room)
    return f"{scene} " + " ".join(
        f"{method} {room['scores'][method]['4']['pq_th']:.3f}" for method in METHODS
    )


def score(split: str) -> None:
    """Score every room without scores, in parallel."""
    left = [s for s in scenes_in(split) if not (OUT / "scores" / f"{s}.json").is_file()]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for line in pool.map(scored, left, [split] * len(left)):
            print(line, flush=True)


# --- tables ---------------------------------------------------------------------------


def read(name: str, split: str) -> list[dict]:
    """The rooms' scores of one dataset."""
    scenes = t1.scenes_of(t1.dataset(name), split)
    return [json.loads((OUT / "scores" / f"{s}.json").read_text()) for s in scenes]


def column(rooms: list[dict], method: str, given: str, key: str) -> np.ndarray:
    """One score per room, nan where the 4 photos hold nothing it could count."""
    return np.array([r["scores"][method][given][key] for r in rooms], float)


def lead(rooms: list[dict], given: str, key: str) -> np.ndarray:
    """Surface minus lifted per room."""
    return column(rooms, SURFACE, given, key) - column(rooms, LIFTED, given, key)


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
        for key, title in KEYS.items():
            print(f"\n{title} | {' | '.join(GIVEN)} | 20, on all 20")
            for method in METHODS:
                cells = [
                    f"{np.nanmean(column(rooms, method, n, key)):.3f}"
                    if n in rooms[0]["scores"][method]
                    else "-"
                    for n in GIVEN
                ]
                whole = np.nanmean([r["all 20"][method][key] for r in rooms])
                print(f"{method} | {' | '.join(cells)} | {whole:.3f}")
            leads = [spread(lead(rooms, n, key)) for n in GIVEN]
            print(f"lead | {' | '.join(leads)}")
            for a, b in (("20", "4"), (CONTROL, "4"), ("20", CONTROL)):
                grows = lead(rooms, a, key) - lead(rooms, b, key)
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
        row[0].set(title=f"{title} {split}, {len(rooms)} rooms", ylabel="PQ things")
        row[0].set_ylim(bottom=0)
        mean, error = np.array([mean_error(lead(rooms, n, "pq_th")) for n in LADDER]).T
        row[1].errorbar(x, mean, 2 * error, fmt="o-", color="k", capsize=3)
        mean, error = mean_error(lead(rooms, CONTROL, "pq_th"))
        row[1].errorbar(
            4.6, mean, 2 * error, fmt="o", mfc="none", ms=11, color="k", capsize=3
        )
        row[1].axhline(0, color="0.5", lw=0.8, ls="--")
        row[1].set(title="lead: surface minus lifted", ylabel="PQ things")
        for ax in row:
            ax.set(xticks=x, xlabel="photos given")


def figure(split: str) -> None:
    """The split's curves and the bedroom's objects at 4 and 20 photos."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    fig = plt.figure(figsize=(14, 12), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.35, 1])
    axes = top.subplots(2, 2)
    curves(axes, split)
    axes[0, 0].legend(frameon=False)
    top.suptitle(
        "Label scores on the same 4 photos against the photos the method is given\n"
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
    {"label": label, "score": score, "report": report, "figure": figure}[command](split)


if __name__ == "__main__":
    main()
