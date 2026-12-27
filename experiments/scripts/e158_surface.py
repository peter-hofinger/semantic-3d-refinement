"""E158: Tables 1 and 2 of docs/surface_labels.md, all label rows through `src.panoptic_surface`.

`uv run python -m experiments.scripts.e158_surface <command> <dev|val>`:

- `refine`: EB-ResDBA on both backbones (GPU).
- `lift`: SAM 3's masks linked on each geometry, E152n's labels from them, PanSt3R v2's
  labels and clouds (CPU).
- `label`: the surface labels and the filter on all four geometries (GPU), scored for
  the full cloud and for the filtered one, a dropped pixel being an unlabelled one.
- `table`: every row's cloud beside its labels, as Markdown.
- `gains`: paired differences per room.

Backbones, SAM 3's masks and PanSt3R v2 are read from the caches that
`e152n_table1 sweep` makes. A result is written per room and row, so every command
resumes.

A point *flies* if it is over 5 cm in front of the true surface a view sees there.
"""

import json
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import fields, replace
from functools import cache
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch

from experiments.scripts import e152m_unified as m
from experiments.scripts import e152n_table1 as t1
from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e152e_alignment import scene_of
from experiments.scripts.e152o_far_points import far
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    align_output,
    grid_normals,
    ground_truth_cloud,
    nearest_distances,
    pose_auc,
    surface_scores,
    threshold_scores,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.panoptic_surface import (
    PanopticSurface,
    Settings,
    panoptic_surface,
    pinholes,
    timed,
)
from src.segmentation.base import NO_INSTANCE, Segmentation

OUT = Path("runs/e158")
ARMS = {  # backbone in `e152n_table1`, and whether EB-ResDBA refines it
    "Déjà View": ("dv", False),
    "Déjà View + EB": ("dv", True),
    "LoopMap": ("loopmap768", False),
    "LoopMap + EB": ("loopmap768", True),
}
PANST3R, TRIMMED = "PanSt3R v2", "PanSt3R v2, far points cut"
LIFTED, OURS, FILTERED = "E152n", "ours", "ours, filtered"
LABELS = ("miou", "pq", "pq_th", "pq_st", "pq_agnostic", "ap_agnostic")
FLOORS = ("floor right", "floor empty")
FRONT = 0.05  # m, a flying point's lead
WORKERS = 5
Rows = dict[str, np.ndarray]
PerPhoto = TypeVar("PerPhoto", Views, GroundTruth, Geometry, Segmentation)


# --- what a room holds ----------------------------------------------------------------


@cache
def data_of(scene: str) -> t1.Data:
    """The dataset of a scene."""
    return t1.dataset("hypersim" if scene.startswith("ai_") else "scannetpp")


def folder_of(scene: str, split: str) -> Path:
    """Where a scene's views, truth and caches are."""
    return data_of(scene).folder(split, scene)


def refined_path(scene: str, name: str) -> Path:
    """EB-ResDBA's cached geometry."""
    return OUT / "refined" / f"{scene}__{name}.npz"


def geometry_of(scene: str, split: str, arm: str) -> Geometry:
    """An arm's cached geometry."""
    name, refined = ARMS[arm]
    path = data_of(scene).cache(name, folder_of(scene, split))
    return Geometry.load(refined_path(scene, name) if refined else path)


def of_photos(held: PerPhoto, photos: np.ndarray) -> PerPhoto:
    """What is held of some of the photos; every array has one entry per photo."""
    old = {f.name: getattr(held, f.name) for f in fields(held)}
    new = {k: x[photos] for k, x in old.items() if isinstance(x, np.ndarray)}
    if isinstance(held, Views):
        new["names"] = [held.names[i] for i in photos]
    return replace(held, **new)


def context(scene: str, split: str, photos: np.ndarray | None = None) -> dict:
    """The truth as E152n's `measured` reads it, of all photos or some."""
    data, folder = data_of(scene), folder_of(scene, split)
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    if photos is not None:
        views, gt = of_photos(views, photos), of_photos(gt, photos)
    extra = () if data.remap is not None else ({}, list(data.evaluated))
    sc = scene_of(gt, views, data.names(gt.classes), *extra)
    return {
        "sc": sc, "valid": sc.truth[2], "image": views.images, "data": data,
        "ply": False, "gt": gt, "views": views, "aligned": sc.points,
    }  # fmt: skip


def path_of(row: str, scene: str) -> Path:
    """Where one room's scores of a row are."""
    return OUT / "scores" / row / f"{scene}.json"


def panst3r_path(scene: str) -> Path:
    """PanSt3R v2's cached output; it was not run on Hypersim dev."""
    return data_of(scene).panst3r["5 panst3r"][0] / f"{scene}.npz"


def linked_path(scene: str, arm: str) -> Path:
    """Where the linked masks of a room and arm are."""
    return OUT / "linked" / f"{scene}__{arm}.npz"


def write(path: Path, row: dict) -> None:
    """Store one room's numbers with the commit that made them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"git": git_hash()} | row, indent=1))


# --- scores ---------------------------------------------------------------------------


def flies(points: np.ndarray, views: Views, depth: np.ndarray) -> np.ndarray:
    """Which points (N, 3) hang over `FRONT` before the true surface in a view.

    The true depth is the least of the 3 x 3 pixels around the projection, so that a
    point at a silhouette is not blamed for half a pixel.
    """
    closest = -torch.nn.functional.max_pool2d(
        -torch.from_numpy(depth)[:, None].float(), 3, 1, 1
    )[:, 0].numpy()
    height, width = depth.shape[1:]
    out = np.zeros(len(points), bool)
    rig = zip(views.intrinsics, views.cam_to_world, strict=True)
    for view, (k, pose) in enumerate(rig):
        cam = (points - pose[:3, 3]) @ pose[:3, :3]
        z = np.maximum(cam[:, 2], 1e-6)
        u = np.floor(k[0, 0] * cam[:, 0] / z + k[0, 2])
        v = np.floor(k[1, 1] * cam[:, 1] / z + k[1, 2])
        inside = (cam[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
        at = closest[view, v[inside].astype(int), u[inside].astype(int)]
        out[np.flatnonzero(inside)[cam[inside, 2] < at - FRONT]] = True
    return out


def flying(points: np.ndarray, views: Views, depth: np.ndarray) -> float:
    """The share of points that fly."""
    return float(flies(points, views, depth).mean())


def cloud_scores(
    ctx: dict, points: np.ndarray, normals: np.ndarray, keep: np.ndarray
) -> dict[str, float]:
    """Distances in cm, shares in % and the normals' median angle of the kept points.

    One Sim(3) from all pixels, kept or not, so that the filter cannot move the cloud.
    points, normals: (V, H, W, 3), nan where there is none.
    """
    views, gt = ctx["views"], ctx["gt"]
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    _, scale, align = align_output(cloud, points)
    move, shift = align[:3, :3].T, align[:3, 3]
    shown = keep & cloud.pixels & np.isfinite(points).all(-1)
    at = points[shown] @ move + shift
    there, back = (
        nearest_distances(cloud.points, at),
        nearest_distances(at, cloud.points),
    )
    full = np.full(points.shape, np.nan)
    full[cloud.pixels] = cloud.points
    true, turned = grid_normals(full), normals @ (move / scale)
    both = shown & np.isfinite(true).all(-1) & np.isfinite(turned).all(-1)
    cosine = np.abs((true[both] * turned[both]).sum(-1)).clip(0, 1)
    return {
        "chamfer": surface_scores(there, back)["chamfer_cm"],
        "f2": 100 * threshold_scores(there, back)["fscore_2cm"],
        "normal": float(np.degrees(np.median(np.arccos(cosine)))),
        "flying": 100 * flying(at, views, gt.depth),
        "kept": 100 * float(keep.mean()),
    }


def pose_scores(poses: np.ndarray, ctx: dict) -> dict[str, float]:
    """AUC@3 and AUC@30 of camera-to-world poses."""
    auc = pose_auc(poses, ctx["views"].cam_to_world)
    return {"auc3": auc["pose_auc_3"], "auc30": auc["pose_auc_30"]}


def label_scores(seg: Segmentation, ctx: dict) -> dict[str, float]:
    """E152n's label scores, and the shares of the true floor named so and unlabelled."""
    row, data, gt = t1.measured(seg, ctx), ctx["data"], ctx["gt"]
    names = data.names(seg.classes)
    true = [i for i, c in data.names(gt.classes).items() if c == "floor"]
    floor = np.isin(gt.instance_ids, true) & ctx["valid"]
    mine = [i for i, c in names.items() if c == "floor"]
    found = seg.instance_ids[floor]
    shares = (np.isin(found, mine), ~np.isin(found, list(names)))
    return {k: row[k] for k in LABELS} | {
        k: float(x.mean()) if floor.any() else float("nan")
        for k, x in zip(FLOORS, shares, strict=True)
    }


# --- stages ---------------------------------------------------------------------------


def refine(scenes: list[str], split: str) -> None:
    """EB-ResDBA on both backbones, the first pair twice so that no timing loads."""
    from src.refinement.calibrated_ba import refined_geometry  # noqa: PLC0415 - path set by t1

    todo = [
        (s, n) for s in scenes for n in ("dv", "loopmap768")
        if not refined_path(s, n).is_file()
    ]  # fmt: skip
    for turn, (scene, name) in enumerate(todo[:1] + todo):
        folder = folder_of(scene, split)
        images = Views.load(folder / f"{STEM}.npz").images
        depth, rig = pinholes(Geometry.load(data_of(scene).cache(name, folder)))
        out, seconds, peak = t1.timed(
            lambda i=images, d=depth, r=rig: refined_geometry(i, d, r)
        )
        if turn:
            out.save(refined_path(scene, name))
            log = {"seconds": seconds, "peak GB": peak}
            write(OUT / "seconds" / f"{scene}__{name}.json", log)
            print(scene, name, f"{seconds:.1f} s", flush=True)


def panst3r(scene: str, split: str) -> str:
    """PanSt3R v2's labels and cloud, with and without its farthest points."""
    torch.set_num_threads(3)
    ctx = context(scene, split)
    gt = ctx["gt"]
    sanity = label_scores(Segmentation(gt.instance_ids, dict(gt.classes)), ctx)
    assert {sanity[k] for k in LABELS if np.isfinite(sanity[k])} == {1.0}, sanity
    path = panst3r_path(scene)
    seg = Segmentation.load(path)
    with np.load(path) as f:
        points, poses = f["points"].astype(np.float64), f["cam_to_world"]
    labels, auc = label_scores(seg, ctx), pose_scores(poses, ctx)
    for row in (PANST3R, TRIMMED):
        if row == TRIMMED:
            points[far(points, ctx["valid"])] = np.nan
        everywhere = np.ones(points.shape[:3], bool)
        got = cloud_scores(ctx, points, grid_normals(points), everywhere)
        write(path_of(row, scene), got | auc | labels)
    return f"{scene} {PANST3R} {labels['miou']:.3f}"


def absorbed(
    linked: Segmentation, geometry: Geometry, valid: np.ndarray
) -> Segmentation:
    """E152n's labels: a small fragment joins the mask it touches most."""
    touching, pairs, px, _ = m.fragments(linked, geometry, valid, STUFF)
    return m.absorbed(touching, pairs, px < t1.LEAST)


def lifted(scene: str, split: str, arm: str) -> str:
    """Link SAM 3's masks on one geometry; E152n's labels from the links."""
    torch.set_num_threads(3)
    ctx, geometry = context(scene, split), geometry_of(scene, split, arm)
    masks = Segmentation.load(folder_of(scene, split) / ctx["data"].segments)
    linked, seconds = timed(m.linked, masks, geometry, "A", {})
    linked.save(linked_path(scene, arm))
    seg, more = timed(absorbed, linked, geometry, ctx["valid"])
    row = label_scores(seg, ctx) | {"link s": seconds, "absorb s": more}
    write(path_of(f"{LIFTED}, {arm}", scene), row)
    return f"{scene} {LIFTED}, {arm} {row['miou']:.3f}"


def judged(scene: str, split: str, arm: str, got: PanopticSurface) -> str:
    """Score the full and the filtered cloud of one surface in a worker."""
    torch.set_num_threads(3)
    ctx, seg = context(scene, split), got.segmentation
    _, rig = pinholes(geometry_of(scene, split, arm))
    auc = pose_scores(torch.linalg.inv(rig.world_to_cam).numpy(), ctx) | got.seconds
    everywhere = np.ones_like(got.keep)
    raw = cloud_scores(ctx, got.points, grid_normals(got.points), everywhere)
    write(path_of(f"{OURS}, {arm}", scene), raw | auc | label_scores(seg, ctx))
    ids = np.where(got.keep, seg.instance_ids, NO_INSTANCE)
    rest = Segmentation(ids.astype(np.int32), seg.classes, seg.scores)
    clean = cloud_scores(ctx, got.points, got.normals, got.keep)
    write(path_of(f"{FILTERED}, {arm}", scene), clean | auc | label_scores(rest, ctx))
    return f"{scene} {arm} { {k: round(v, 1) for k, v in got.seconds.items()} }"


def label(scenes: list[str], split: str) -> None:
    """The surface labels on every geometry: the GPU solves, workers score."""
    cfg, waiting = Settings.load(), []
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        for scene, arm in product(scenes, ARMS):
            if path_of(f"{FILTERED}, {arm}", scene).is_file():
                continue
            waiting = drained(waiting, WORKERS)
            data = data_of(scene)
            linked = Segmentation.load(linked_path(scene, arm))
            linked.classes = data.names(linked.classes)
            images = Views.load(folder_of(scene, split) / f"{STEM}.npz").images
            geometry = geometry_of(scene, split, arm)
            got = panoptic_surface(images, geometry, linked, cfg, filter_visible=True)
            torch.cuda.empty_cache()
            waiting.append(pool.submit(judged, scene, split, arm, got))
        drained(waiting, 0)


def drained(waiting: list[Future], most: int) -> list[Future]:
    """Wait until at most `most` jobs run; print and forget those that are done."""
    while sum(not f.done() for f in waiting) > most:
        wait([f for f in waiting if not f.done()], None, FIRST_COMPLETED)
    for f in waiting:
        if f.done():
            print(f.result(), flush=True)
    return [f for f in waiting if not f.done()]


def on_cpu(scenes: list[str], split: str) -> None:
    """Every missing baseline row, in a pool."""
    jobs: list[tuple[Callable[..., str], tuple]] = [
        (panst3r, (s, split)) for s in scenes
        if panst3r_path(s).is_file() and not path_of(TRIMMED, s).is_file()
    ] + [
        (lifted, (s, split, arm)) for s, arm in product(scenes, ARMS)
        if not path_of(f"{LIFTED}, {arm}", s).is_file()
    ]  # fmt: skip
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        drained([pool.submit(work, *args) for work, args in jobs], 0)


# --- tables ---------------------------------------------------------------------------


def read(row: str, scenes: list[str]) -> Rows:
    """A row's scores, one array over the rooms per score."""
    rows = [json.loads(path_of(row, s).read_text()) for s in scenes]
    return {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "git"}


def seconds_of(row: str, scenes: list[str]) -> float:
    """Median seconds a room from the images to the row's result, over all its stages."""
    data = data_of(scenes[0])
    kind, _, arm = row.rpartition(", ")
    if arm not in ARMS:
        folder = data.out / "score" / "val"
        rows = [json.loads((folder / f"{s}.json").read_text()) for s in scenes]
        return float(
            np.median([r["arms"]["5 panst3r"]["meta"]["seconds"] for r in rows])
        )
    name, refined = ARMS[arm]
    stages = (("backbone", name), ("sam3", data.prompts.stem))
    total = np.array([
        sum(t1.stage_read(data.out, k, n, s)["seconds"] for k, n in stages) for s in scenes
    ])  # fmt: skip
    if refined:
        logs = [OUT / "seconds" / f"{s}__{name}.json" for s in scenes]
        total += [json.loads(p.read_text())["seconds"] for p in logs]
    lifted_row = read(f"{LIFTED}, {arm}", scenes)
    total += lifted_row["link s"]
    if kind == LIFTED:
        return float(np.median(total + lifted_row["absorb s"]))
    got = read(row, scenes)
    return float(np.median(total + got["labels"] + (kind == FILTERED) * got["filter"]))


def table(scenes: list[str], title: str) -> None:
    """Every row's cloud beside the labels of the same points: means over the rooms.

    s is given on val, where every stage was timed.
    """
    keys = {
        "median": 2, "chamfer": 2, "f2": 1, "auc3": 3, "auc30": 3, "normal": 1, "flying": 1, "kept": 1,
    } | dict.fromkeys((*LABELS, *FLOORS), 3)  # fmt: skip
    print(f"\n**{title}**\n\n| | {' | '.join(keys)} | s |")
    print("|---" * (len(keys) + 2) + "|")
    arms = [f"{kind}, {a}" for a in ARMS for kind in (LIFTED, OURS, FILTERED)]
    for row in (PANST3R, TRIMMED, *arms):
        if not path_of(row, scenes[0]).is_file():
            continue
        got = read(row, scenes)
        if row.startswith(LIFTED):
            cloud = read(row.replace(LIFTED, OURS), scenes)
            got |= {k: x for k, x in cloud.items() if k not in got}
        got["median"] = np.full(len(scenes), np.median(got["chamfer"]))
        cost = f"{seconds_of(row, scenes):.0f}" if " val " in title else "-"
        cells = [f"{np.nanmean(got[k]):.{d}f}" for k, d in keys.items()]
        print(f"| {row} | {' | '.join(cells)} | {cost} |")


def gains(scenes: list[str], title: str) -> None:
    """Mean paired gain with its standard error, and the rooms won and lost."""
    pairs = [(f"{OURS}, {a}", x) for a in ARMS for x in (f"{LIFTED}, {a}", PANST3R)]
    pairs += [(f"{FILTERED}, {a}", f"{OURS}, {a}") for a in ARMS]
    pairs += [
        (f"{OURS}, {a}", f"{OURS}, {x}")
        for a, x in (("Déjà View + EB", "Déjà View"), ("LoopMap + EB", "LoopMap"), ("LoopMap", "Déjà View"))
    ]  # fmt: skip
    print(f"\n== {title}")
    for new, old in pairs:
        if not path_of(old, scenes[0]).is_file():
            continue
        a, b = read(new, scenes), read(old, scenes)
        both = ("chamfer", "f2", "normal", "flying") if "chamfer" in b else ()
        parts = []
        for k in (*both, "miou", "pq", "pq_th", "pq_agnostic", "floor right"):
            d = a[k] - b[k]
            d = d[np.isfinite(d)]
            error = d.std(ddof=1) / np.sqrt(len(d))
            won = f"{int((d > 0).sum())} up, {int((d < 0).sum())} down"
            parts.append(f"{k} {d.mean():+.3f} +- {error:.3f} ({won})")
        print(f"{new} - {old} | {' | '.join(parts)}")


def main() -> None:
    """Run one command on one split."""
    command, split = sys.argv[1:]
    for name in ("scannetpp", "hypersim"):
        scenes = t1.scenes_of(t1.dataset(name), split)
        title = f"{name} {split} ({len(scenes)})"
        if command in {"table", "gains"}:
            {"table": table, "gains": gains}[command](scenes, title)
        else:
            {"refine": refine, "lift": on_cpu, "label": label}[command](scenes, split)


if __name__ == "__main__":
    main()
