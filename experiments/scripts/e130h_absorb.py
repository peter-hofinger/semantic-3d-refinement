"""E130h: `absorb_parts` off or stricter, read by the reader and by PQ on both datasets.

E130g found that `absorb_parts` (E59d) makes most merges of true objects on ScanNet++
and costs the reader, while E59d had chosen it on Hypersim by PQ. Dataset and metric
both differ, so each arm (absorb off, the current 0.5:0.1, stricter size ratios) is read
on both datasets with E130f's reader (strict and grouped + extras) and with E59a's
label metrics (PQ, PQ things, AP, mIoU; Kirillov et al. 2019). The labels are those of
E59c/d and E130c-g up to `merge_touching`; only the last step changes. Each object the
current arm absorbs is also recorded with its size ratio, contact share and whether its
main true object is its host's (a piece joined right) or another counted object (an
object lost). A folder under `data/processed/hypersim` is read as Hypersim (NYU40
prompts and classes), any other as ScanNet++ (top100 prompts, benchmark classes).

`uv run python -m experiments.scripts.e130h_absorb [--out=<dir>] <folder> ...`
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.scripts.e59a_pq_loss import EVALUATED as HYPERSIM_EVALUATED
from experiments.scripts.e130a_label_errors import (
    SEGMENTS as HYPERSIM_SEGMENTS,
)
from experiments.scripts.e130a_label_errors import (
    STEM,
    STUFF,
    Labels,
    Truth,
    mains,
    mean,
    outcomes,
)
from experiments.scripts.e130c_scannetpp import (
    SEGMENTS as SCANNETPP_SEGMENTS,
)
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40, ruled
from experiments.scripts.e130f_merges import READ
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import NONE, ground_truth_cloud, label_metrics
from src.evaluation.reader import answers, counted, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import (
    absorb_parts,
    absorbed_pairs,
    gt_geometry,
    merge_touching,
)
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

OUT = Path("runs/e130h_absorb")
CONTACT = 0.3  # merge_touching's contact share (E59c)
NEED = 0.5  # absorb_parts' contact share (E59d)
ARMS = {"off": None, "0.5:0.1": 0.1, "0.5:0.03": 0.03, "0.5:0.01": 0.01}
CURRENT = "0.5:0.1"
METRICS = ("pq", "pq_th", "ap", "miou")


def arms(
    linked: Segmentation, dv: Geometry
) -> tuple[dict[str, Segmentation], dict[int, tuple[int, float, float]], Segmentation]:
    """Each arm's labels, the current arm's absorbed objects and the labels before it."""
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    touching = merge_touching(linked, dv, side, CONTACT)
    hosts = set(linked.classes.values()) - STUFF
    out = {
        k: touching if r is None else absorb_parts(touching, dv, side, (NEED, r), hosts)
        for k, r in ARMS.items()
    }
    pairs = absorbed_pairs(touching, dv, side, (NEED, ARMS[CURRENT]), hosts)
    return out, pairs, touching


def kinds(
    before: Labels, pairs: dict[int, tuple[int, float, float]], truth: Truth
) -> list[dict]:
    """Each absorbed object: classes, share, ratio and what its main true object is."""
    ids, classes = before
    true, names, valid = truth
    main = mains(ids, true, valid)
    things = counted(true, names, valid)
    out = []
    for a, (b, share, ratio) in sorted(pairs.items()):
        g = main.get(a)
        kind = "piece" if g == main.get(b) else "object" if g in things else "other"
        out.append(
            {
                "own": classes[a],
                "host": classes[b],
                "share": share,
                "ratio": ratio,
                "kind": kind,
            }
        )
    return out


def scene(folder: Path) -> dict:
    """Reader, label metrics and outcomes per arm; the current arm's absorbed objects."""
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

    linked = working_associator().associate(Segmentation.load(folder / segments), dv)
    labelled, pairs, touching = arms(linked, dv)
    truth = (gt.instance_ids, name(gt.classes), valid)
    cloud_gt = ground_truth_cloud(
        gt.depth,
        gt.instance_ids,
        name(gt.classes),
        views.intrinsics,
        views.cam_to_world,
    )
    points = gt_geometry(views, gt).world_points().astype(np.float64)
    out: dict = {"dataset": "hypersim" if hypersim else "scannetpp", "arms": {}}
    for k, seg in labelled.items():
        labels = (seg.instance_ids, name(seg.classes))
        ids = seg.instance_ids[cloud_gt.pixels].astype(np.int64)
        m = label_metrics(
            cloud_gt, np.where(ids >= 0, ids, NONE), labels[1], seg.scores, evaluated
        )
        arm: dict = {"metrics": {x: float(m[x]) for x in METRICS}, "reader": {}}
        for rule in READ:
            mine, theirs = ruled(labels, truth, group)[0][rule]
            real = objects(*theirs[:2], points, valid)
            arm["reader"][rule] = {
                "scores": answers(real, objects(*mine, points, valid)),
                "outcomes": outcomes(mine, theirs),
            }
        out["arms"][k] = arm
    before = (touching.instance_ids, name(touching.classes))
    out["absorbed"] = kinds(before, pairs, truth)
    return out


def summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per arm: mean over scenes of each label metric and each rule's reader."""
    out = {}
    for k in ARMS:
        got = {
            x: float(np.mean([r["arms"][k]["metrics"][x] for r in rows]))
            for x in METRICS
        }
        for rule in READ:
            got[rule] = float(
                np.mean([mean(r["arms"][k]["reader"][rule]["scores"]) for r in rows])
            )
        out[k] = got
    return out


def run(folders: list[Path], out: Path) -> None:
    """Every scene into out/e130h.json; prints each dataset's arms and absorbed kinds."""
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "scenes": {}}
    for folder in folders:
        log["scenes"][folder.name] = scene(folder)
        s = log["scenes"][folder.name]
        print(
            folder.name,
            {k: round(v["metrics"]["pq"], 3) for k, v in s["arms"].items()},
            {
                k: round(mean(v["reader"][READ[0]]["scores"]), 1)
                for k, v in s["arms"].items()
            },
            flush=True,
        )
        (out / "e130h.json").write_text(json.dumps(log, indent=1))
    for dataset in ("scannetpp", "hypersim"):
        rows = [s for s in log["scenes"].values() if s["dataset"] == dataset]
        if not rows:
            continue
        print(f"{dataset} ({len(rows)} scenes)", flush=True)
        for k, v in summary(rows).items():
            print(f"  {k:9s}", {x: round(y, 3) for x, y in v.items()}, flush=True)
        absorbed = [a for r in rows for a in r["absorbed"]]
        for kind in ("piece", "object", "other"):
            these = [a for a in absorbed if a["kind"] == kind]
            ratio = np.median([a["ratio"] for a in these]) if these else float("nan")
            print(f"  absorbed {kind:6s} {len(these):4d}, median ratio {ratio:.4f}")


if __name__ == "__main__":
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--out="))
    scenes = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    run(scenes, Path(flags.get("out", OUT)))
