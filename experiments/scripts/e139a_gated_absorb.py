"""E139a: the E136a probe decides which small objects `absorb_parts` joins.

`absorb_parts` (E59d) joins a small object a to the bigger object b of another SAM 3
class it touches most. Some pairs are one true object under two names, others are two
objects, and no size, contact or class rule separates them (E130h). Here the pair is
joined only if E136a's *dino+sam* probe h gives both the same class:

    join(a, b)  iff  h(x_a, c_a) = h(x_b, c_b),

x_o the mean DINOv3 token over o's pixels in all views, c_o its SAM 3 class. A joined
object's mean is the pixel-weighted mean of its members' means, so the final objects
are named from the same cached vectors without a second pass over the images.

`... extract <folder> ...` caches each scene's `merge_touching` labels and their
vectors in runs/e139a_features; `... score --train=<f1,f2,...> [--workers=<n>]
[--out=<dir>] <folder> ...` fits the probe on E136a's train caches and scores the arms
(`uv run python -m experiments.scripts.e139a_gated_absorb`). Hypersim only.
"""

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.scripts import e134a_naming, e136a_pooled
from experiments.scripts.e59a_pq_loss import EVALUATED
from experiments.scripts.e130a_label_errors import SEGMENTS, STEM, STUFF, mains
from experiments.scripts.e130a_label_errors import mean as reader_mean
from experiments.scripts.e130h_absorb import kinds
from experiments.scripts.e136a_pooled import NONE, Dino, Probe, patch_pooled, predict
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import NONE as NO_LABEL
from src.evaluation.labeled import ground_truth_cloud, label_metrics
from src.evaluation.reader import answers, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import (
    absorbed_pairs,
    gt_geometry,
    joined,
    merge_touching,
)
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.linked import working_associator
from src.segmentation.sam3 import load_prompts

OUT = Path("runs/e139a_gated_absorb")
CACHE = Path("runs/e139a_features")
ARM = "dino+sam"  # E136a's best probe on dev
LAMBDA = 1e-2  # E136a's choice on held-out train scenes
METRICS = ("miou", "pq", "pq_th", "ap")
KINDS = ("piece", "object", "other")


def member_mean(
    vectors: np.ndarray, areas: np.ndarray, owner: list[int]
) -> tuple[list[int], np.ndarray]:
    """The joined objects and their pixel means, from their members' pixel means."""
    assert len(vectors) == len(areas) == len(owner), (vectors.shape, len(owner))
    assert (areas > 0).all(), "member without pixels"
    ids, row = np.unique(np.array(owner), return_inverse=True)
    sums = np.zeros((len(ids), vectors.shape[1]))
    np.add.at(sums, row, vectors.astype(np.float64) * areas[:, None])
    return ids.tolist(), sums / np.bincount(row, weights=areas)[:, None]


def agreeing(pairs: dict[int, int], names: dict[int, str]) -> list[tuple[int, int]]:
    """The gate: links (host, part) of the pairs part -> host with one name for both."""
    return [(b, a) for a, b in pairs.items() if names[a] == names[b]]


def extract(folder: Path, dino: Dino) -> None:
    """Cache one scene's `merge_touching` labels and their pooled DINOv3 vectors."""
    views = Views.load(folder / f"{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    linked = working_associator().associate(Segmentation.load(folder / SEGMENTS), dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    touching = merge_touching(linked, dv, side, e134a_naming.CONTACT)
    ids = sorted(touching.classes)
    sums, counts = 0.0, 0.0
    for v in range(len(views)):
        s, c = patch_pooled(dino(views.images[v]), touching.instance_ids[v], ids)
        sums, counts = sums + s, counts + c
    assert (counts > 0).all(), "objects without pixels"
    touching.save(CACHE / f"{folder.name}_touching.npz")
    np.savez_compressed(
        CACHE / f"{folder.name}.npz",
        objects=np.array(ids),
        dino=(sums / counts[:, None]).astype(np.float32),
        area=counts,
    )


def scene(folder: Path, probe: Probe, vocabulary: list[str]) -> dict:
    """Metrics and reader of every arm, and what the gate did with each pair."""
    start = time.perf_counter()
    torch.set_num_threads(2)
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    touching = Segmentation.load(CACHE / f"{folder.name}_touching.npz")
    with np.load(CACHE / f"{folder.name}.npz") as f:
        cache = dict(f)
    order = cache["objects"].tolist()
    assert order == sorted(touching.classes), "vectors of other labels"
    valid = gt.depth > 0
    truth = (gt.instance_ids, dict(gt.classes), valid)

    def vectors(seg: Segmentation) -> tuple[list[int], np.ndarray]:
        owner = e134a_naming.owners(touching.instance_ids, seg.instance_ids)
        return member_mean(cache["dino"], cache["area"], [owner[o] for o in order])

    def named(seg: Segmentation) -> dict[int, str]:
        ids, x = vectors(seg)
        rows = {"dino": x, "current": np.array([seg.classes[o] for o in ids])}
        got = predict(probe, e136a_pooled.inputs(rows, "dino", vocabulary))
        return dict(zip(ids, got, strict=True))

    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    hosts = set(touching.classes.values()) - STUFF
    full = absorbed_pairs(touching, dv, side, e134a_naming.ABSORB, hosts)
    pairs = {a: b for a, (b, _, _) in full.items()}
    main = mains(touching.instance_ids, gt.instance_ids, valid)
    by_probe = named(touching)
    by_truth = {
        o: gt.classes.get(main.get(o, NO_INSTANCE), NONE) for o in touching.classes
    }
    gated = agreeing(pairs, by_probe)
    known = agreeing(pairs, by_truth)
    pieces = [(b, a) for a, b in pairs.items() if main.get(a) == main.get(b)]
    assert set(pieces) <= set(known), "the gate on true classes refused a piece"

    current = joined(touching, [(b, a) for a, b in pairs.items()])
    with np.load(e136a_pooled.CACHE / f"{folder.name}.npz") as f:
        assert f["objects"].tolist() == sorted(current.classes), "not E136a's objects"
        drift = float(np.abs(vectors(current)[1] - f["dino"]).max())
    seg_gated, seg_true = joined(touching, gated), joined(touching, pieces)
    arms = {
        "off": (touching, touching.classes),
        "current": (current, current.classes),
        "probe": (current, named(current)),
        "off+probe": (touching, by_probe),
        "gated": (seg_gated, named(seg_gated)),
        "true gate": (seg_true, named(seg_true)),
    }
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, truth[1], views.intrinsics, views.cam_to_world
    )
    points = gt_geometry(views, gt).world_points().astype(np.float64)
    real = objects(*truth[:2], points, valid)
    out: dict = {"arms": {}, "drift": drift, "pairs": []}
    for k, (seg, classes) in arms.items():
        ids = seg.instance_ids[cloud.pixels].astype(np.int64)
        ids = np.where(ids >= 0, ids, NO_LABEL)
        m = label_metrics(cloud, ids, classes, seg.scores, EVALUATED)
        mine = objects(seg.instance_ids, classes, points, valid)
        out["arms"][k] = {
            "metrics": {x: float(m[x]) for x in METRICS},
            "iou_counts": m["iou_counts"],
            "reader": reader_mean(answers(real, mine)),
            "objects": len(classes),
        }
    what = kinds((touching.instance_ids, touching.classes), full, truth)
    for a, row in zip(sorted(full), what, strict=True):
        b = pairs[a]
        out["pairs"].append(
            row
            | {
                "part": a,
                "into": b,
                "probe": [by_probe[a], by_probe[b]],
                "true": [by_truth[a], by_truth[b]],
                "joined": (b, a) in gated,
                "pixels": int(cache["area"][order.index(a)]),
            }
        )
    out["seconds"] = time.perf_counter() - start
    return out


def summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per arm: pooled mIoU and the scene means of the other metrics and the reader."""
    return {
        k: {"miou_pooled": e134a_naming.pooled(rows, k)}
        | {
            x: float(np.mean([r["arms"][k]["metrics"][x] for r in rows]))
            for x in METRICS
        }
        | {
            x: float(np.mean([r["arms"][k][x] for r in rows]))
            for x in ("reader", "objects")
        }
        for k in rows[0]["arms"]
    }


def shares(pairs: list[dict]) -> dict[str, list[int]]:
    """Per kind, [pairs the gate joined, pairs], on labelled parts and on all."""
    return {
        f"{kind}{tag}": [sum(p["joined"] for p in these), len(these)]
        for kind in KINDS
        for tag, these in (
            ("", [p for p in pairs if p["kind"] == kind]),
            (
                ", labelled",
                [p for p in pairs if p["kind"] == kind and p["true"][0] != NONE],
            ),
        )
    }


def main() -> None:
    """Extract the caches, or fit the probe and score the arms."""
    command, rest = sys.argv[1], sys.argv[2:]
    flags = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    folders = [Path(a) for a in rest if not a.startswith("--")]
    if command == "extract":
        CACHE.mkdir(parents=True, exist_ok=True)
        dino = Dino()
        for folder in folders:
            start = time.perf_counter()
            extract(folder, dino)
            print(f"{folder.name}: {time.perf_counter() - start:.0f} s", flush=True)
        print(f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        return
    assert command == "score", command
    given = [Path(p) for p in flags["train"].split(",")]
    cached = [p for p in given if (e136a_pooled.CACHE / f"{p.name}.npz").exists()]
    vocabulary = sorted(set(load_prompts([e134a_naming.NYU40_PROMPTS]).values()))
    train = [e136a_pooled.load(p) for p in cached]
    probe = e136a_pooled.fit(*e136a_pooled.stacked(train, ARM, vocabulary), LAMBDA)
    print(f"probe: {len(cached)} of {len(given)} train scenes cached", flush=True)
    out = Path(flags.get("out", OUT))
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "train": len(cached), "scenes": {}}
    with ProcessPoolExecutor(
        int(flags.get("workers", 1)), multiprocessing.get_context("spawn")
    ) as pool:
        work = partial(scene, probe=probe, vocabulary=vocabulary)
        for folder, s in zip(folders, pool.map(work, folders), strict=True):
            log["scenes"][folder.name] = s
            print(
                f"{folder.name} {s['seconds']:.0f} s, drift {s['drift']:.1e}",
                {k: round(v["metrics"]["miou"], 3) for k, v in s["arms"].items()},
                flush=True,
            )
    (out / "e139a.json").write_text(json.dumps(log, indent=1))
    rows = list(log["scenes"].values())
    for k, v in summary(rows).items():
        print(f"  {k:9s}", {x: round(y, 3) for x, y in v.items()}, flush=True)
    print("gate joined:", shares([p for r in rows for p in r["pairs"]]), flush=True)


if __name__ == "__main__":
    main()
