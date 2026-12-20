"""E144a: PanSt3R's multi-view panoptic labels against ours, on the same pixels.

Our labels (SAM 3 masks linked as E17, `merge_touching` and `absorb_parts` as E134a)
have only been compared with variants of themselves. PanSt3R (Zust et al., ICCV 2025)
is the published feed-forward method that predicts the same thing, one instance id
per pixel shared across views and a class from an open vocabulary; it trains on
ScanNet++ train, ASE, Infinigen, COCO and ADE20k, so Hypersim and ScanNet++'s
nvs_sem_val scenes are held out for it. Its predictions are cached by
`e144a_panst3r_predict.py` (its own environment) with SAM 3's prompt lists.

Both label sets are scored on Deja View's pixels by E134a's protocol (per-point mIoU,
PQ, PQ things, AP, the object-list reader). Arms, every one with the same pixels:

- ours, PanSt3R: each method's objects and classes.
- ... oracle names: the same objects, each named as its main true object (E134a), so
  the gap to it is naming and what remains to 1 is segmentation.
- ... probe (Hypersim only): the same objects named by E136a's linear probe on DINOv3
  features pooled over each object's pixels, fit on E136a's 152 train scenes with its
  lambda. Ours with SAM 3's class (dino+sam, E136a's best), PanSt3R's without (dino),
  since the probe never saw PanSt3R's classes; ours with dino too, like for like.

PanSt3R's own points are scored against the truth like `scene_eval` (one Sim(3) on
the GT pixels) next to Deja View's, as a side note.

`uv run python -m experiments.scripts.e144a_panst3r --out=<json> <folder> ...` (the
probe arms read `runs/e136a_features`).
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.scripts import e134a_naming, e136a_pooled
from experiments.scripts.e59a_pq_loss import EVALUATED as HYPERSIM_EVALUATED
from experiments.scripts.e130a_label_errors import (
    SEGMENTS as HYPERSIM_SEGMENTS,
)
from experiments.scripts.e130a_label_errors import STEM, STUFF, mains, outcomes
from experiments.scripts.e130c_scannetpp import SEGMENTS as SCANNETPP_SEGMENTS
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40, ruled
from experiments.scripts.e130f_merges import READ
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    NONE,
    LabeledCloud,
    align_output,
    ground_truth_cloud,
    label_metrics,
    surface_metrics,
)
from src.evaluation.reader import answers, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.segmentation.associate import gt_geometry
from src.segmentation.base import Segmentation
from src.segmentation.sam3 import load_prompts

CACHE = Path("runs/e144a_cache")
LAMBDA = 1e-2  # E136a's choice for every probe
Labels = tuple[np.ndarray, dict[int, str], dict[int, float]]


def probes() -> tuple[dict[str, e136a_pooled.Probe], list[str]]:
    """E136a's dino and dino+sam probes, fit on every cached scene outside dev, val, test."""
    held = load_config(Path("configs/hypersim.yaml")).scenes(["dev", "val", "test"])
    skip = {f"{s}_{c}" for s, c in held.items()}
    caches = [
        dict(np.load(p))
        for p in sorted(e136a_pooled.CACHE.glob("*.npz"))
        if p.stem not in skip
    ]
    vocab = sorted(set(load_prompts([e134a_naming.NYU40_PROMPTS]).values()))
    fitted = {
        arm: e136a_pooled.fit(*e136a_pooled.stacked(caches, arm, vocab), LAMBDA)
        for arm in ("dino", "dino+sam")
    }
    print(f"probes fit on {len(caches)} scenes", flush=True)
    return fitted, vocab


def pooled_dino(
    views: Views, ids: np.ndarray, dino: e136a_pooled.Dino
) -> tuple[list[int], np.ndarray]:
    """The objects of ids and each one's DINOv3 tokens averaged over its pixels."""
    found = sorted(int(o) for o in np.unique(ids) if o >= 0)
    sums, counts = 0.0, 0.0
    for v in range(len(views)):
        s, c = e136a_pooled.patch_pooled(dino(views.images[v]), ids[v], found)
        sums, counts = sums + s, counts + c
    assert (counts > 0).all(), "objects without pixels"
    return found, sums / counts[:, None]


def renamed(
    probe: e136a_pooled.Probe,
    x: np.ndarray,
    found: list[int],
    classes: dict[int, str],
    vocab: list[str] | None,
) -> dict[int, str]:
    """Each object's class by the probe, with its current class one-hot if vocab."""
    if vocab is not None:
        hot = np.array([[classes[o] == k for k in vocab] for o in found], float)
        x = np.concatenate([x, hot], 1)
    return dict(zip(found, e136a_pooled.predict(probe, x), strict=True))


def scored(labels: Labels, scene: dict, truth: tuple, group: dict[str, str]) -> dict:
    """One arm's label metrics, mIoU counts and reader, as `e134a_naming.scene`."""
    ids, classes, scores = labels
    at = ids[scene["cloud"].pixels].astype(np.int64)
    m = label_metrics(
        scene["cloud"], np.where(at >= 0, at, NONE), classes, scores, scene["evaluated"]
    )
    out: dict = {
        "metrics": {x: float(m[x]) for x in e134a_naming.METRICS},
        "iou_counts": m["iou_counts"],
        "renamed": 0,
        "objects": len(classes),
        "reader": {},
    }
    for rule in READ:
        mine, theirs = ruled((ids, classes), truth, group)[0][rule]
        real = objects(*theirs[:2], scene["points"], truth[2])
        out["reader"][rule] = {
            "scores": answers(real, objects(*mine, scene["points"], truth[2])),
            "outcomes": outcomes(mine, theirs),
        }
    return out


def geometry(points: np.ndarray, cloud: LabeledCloud) -> dict[str, float]:
    """Surface scores of per-pixel points after one Sim(3) on the GT pixels."""
    pred, _, _ = align_output(cloud, points.astype(np.float64))
    out = surface_metrics(pred, cloud, [])
    del out["surface_per_class"]
    return {k: float(v) for k, v in out.items()}


def scene_arms(
    folder: Path,
    fitted: tuple[dict[str, e136a_pooled.Probe], list[str]] | None,
    dino: e136a_pooled.Dino | None,
) -> tuple[dict[str, Labels], dict]:
    """Every arm's labels of one scene, and what scoring them needs."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    valid = gt.depth > 0
    hypersim = folder.parent.name == "hypersim"
    if hypersim:
        segments, evaluated, group = HYPERSIM_SEGMENTS, HYPERSIM_EVALUATED, {}

        def name(c: dict[int, str]) -> dict[int, str]:
            return dict(c)

    else:
        remap, things = vocabulary()
        segments, group = SCANNETPP_SEGMENTS, grouping(things, nyu40())
        evaluated = sorted(things | STUFF)

        def name(c: dict[int, str]) -> dict[int, str]:
            return benchmark(c, remap, things)

    _, ours = e134a_naming.labelled(folder, dv, segments)
    theirs = Segmentation.load(CACHE / f"{folder.name}.npz")
    assert theirs.instance_ids.shape == ours.instance_ids.shape, folder
    names = name(gt.classes)
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, names, views.intrinsics, views.cam_to_world
    )
    scene = {
        "cloud": cloud,
        "evaluated": evaluated,
        "points": gt_geometry(views, gt).world_points().astype(np.float64),
    }
    truth = (gt.instance_ids, names, valid)
    arms: dict[str, Labels] = {}
    for tag, seg in (("ours", ours), ("PanSt3R", theirs)):
        classes = name(seg.classes)
        arms[tag] = (seg.instance_ids, classes, seg.scores)
        main = mains(seg.instance_ids, gt.instance_ids, valid)
        oracle = {p: names.get(main.get(p, -1), c) for p, c in classes.items()}
        arms[f"{tag}, oracle names"] = (seg.instance_ids, oracle, seg.scores)
    if hypersim and fitted is not None and dino is not None:
        probe, vocab = fitted
        for tag, seg, arm in (
            ("ours", ours, "dino+sam"),
            ("ours", ours, "dino"),
            ("PanSt3R", theirs, "dino"),
        ):
            found, x = pooled_dino(views, seg.instance_ids, dino)
            hot = vocab if arm == "dino+sam" else None
            classes = renamed(probe[arm], x, found, seg.classes, hot)
            arms[f"{tag}, probe {arm}"] = (seg.instance_ids, classes, seg.scores)
    return arms, {
        "scene": scene,
        "truth": truth,
        "group": group,
        "views": views,
        "dv": dv,
        "dataset": "hypersim" if hypersim else "scannetpp",
    }


def scene_row(
    folder: Path,
    fitted: tuple[dict[str, e136a_pooled.Probe], list[str]] | None,
    dino: e136a_pooled.Dino | None,
) -> dict:
    """Every arm of one scene and both geometries."""
    arms, ctx = scene_arms(folder, fitted, dino)
    scene, cloud = ctx["scene"], ctx["scene"]["cloud"]
    with np.load(CACHE / f"{folder.name}.npz") as f:
        meta, points = json.loads(str(f["meta"])), f["points"]
    return {
        "dataset": ctx["dataset"],
        "arms": {
            k: scored(v, scene, ctx["truth"], ctx["group"]) for k, v in arms.items()
        },
        "geometry": {
            "Deja View": geometry(ctx["dv"].world_points(), cloud),
            "PanSt3R": geometry(points, cloud),
        },
        "panst3r": meta,
    }


def main() -> None:
    """Score every folder into the json, then print each dataset's summary."""
    out_arg = next(a for a in sys.argv[1:] if a.startswith("--out="))
    path = Path(out_arg.removeprefix("--out="))
    folders = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    hypersim = [f for f in folders if f.parent.name == "hypersim"]
    fitted = probes() if hypersim else None
    dino = e136a_pooled.Dino() if hypersim else None
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        row = log["scenes"][folder.name] = scene_row(folder, fitted, dino)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(log, indent=1))
        print(
            folder.name,
            {k: round(v["metrics"]["miou"], 3) for k, v in row["arms"].items()},
            flush=True,
        )
    for dataset in ("hypersim", "scannetpp"):
        rows = [s for s in log["scenes"].values() if s["dataset"] == dataset]
        if rows:
            print(f"{dataset} ({len(rows)} scenes)", flush=True)
            for k, v in e134a_naming.summary(rows).items():
                print(f"  {k:28s}", {x: round(y, 3) for x, y in v.items()}, flush=True)


if __name__ == "__main__":
    main()
