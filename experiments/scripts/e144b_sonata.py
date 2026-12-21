"""E144b: a 3D network's semantics on Deja View's fused cloud against our per-point labels.

Sonata (Wu et al., CVPR 2025; PTv3 backbone, self-supervised) with its published
ScanNet20 linear probe, the checkpoint fixed before any score is read, segments the
cloud of the 20 views' pixels twice: Deja View's points after E144a's Sim(3) onto the
truth (metres, z up as Sonata expects) and the GT points, so the gap between the two
is the domain gap from scans to our reconstruction. Colours are the views', normals
`grid_normals` of each cloud's own point maps turned towards their camera (0 where
undefined). Points are thinned to one per 1 cm cell before Sonata, whose own grid is
2 cm, and every pixel takes its cell's label.

Every arm of E144a is scored on the same pixels by semantic mIoU over the ScanNet20
classes but otherfurniture, a catch-all our prompt lists leave out: names map to
NYU40 (ScanNet++'s through ScanNet's label table), truth outside them is void and a
prediction outside them is wrong (`iou_counts`, the ScanNet protocol). Semantic only,
so no PQ or AP.

`uv run python -m experiments.scripts.e144b_sonata --out=<json> <folder> ...` runs
`e144b_sonata_predict.py` in Sonata's environment on the scenes not yet cached.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from experiments.scripts import e144a_panst3r
from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e130e_vocabulary import nyu40
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    align_output,
    class_index,
    class_ious,
    grid_normals,
    ground_truth_cloud,
    iou_counts,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

CACHE = Path("runs/e144b_cache")
SONATA = Path("data/third_party/sonata")
PREDICT = Path(__file__).with_name("e144b_sonata_predict.py")
CELL = 0.01  # m, half of Sonata's grid
SCANNET20 = (
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window",
    "bookshelf", "picture", "counter", "desk", "curtain", "refrigerator",
    "shower curtain", "toilet", "sink", "bathtub", "otherfurniture",
)  # fmt: skip
EVALUATED = [c for c in SCANNET20 if c != "otherfurniture"]
CLOUDS = ("Deja View", "GT")


def thinned(points: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """The first point of each occupied cell, and each point's index among them."""
    assert points.ndim == 2 and np.isfinite(points).all(), points.shape
    keys = np.floor(points / cell).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def oriented(
    normals: np.ndarray, points: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Normals (N, 3) flipped towards their camera centre, NaN ones set to 0."""
    assert normals.shape == points.shape == centers.shape, normals.shape
    side = np.sign(((centers - points) * normals).sum(1, keepdims=True))
    return np.nan_to_num(np.where(side < 0, -normals, normals))


def cloud_input(points: np.ndarray, pixels: np.ndarray, centers: np.ndarray) -> dict:
    """Sonata's coord and normal of per-pixel points, NaN where missing, thinned."""
    grid = np.full((*pixels.shape, 3), np.nan)
    grid[pixels] = points
    view = np.nonzero(pixels)[0]
    normal = oriented(grid_normals(grid)[pixels], points, centers[view])
    found = np.flatnonzero(np.isfinite(points).all(1))
    first, inverse = thinned(points[found], CELL)
    return {
        "coord": points[found][first].astype(np.float32),
        "normal": normal[found][first].astype(np.float32),
        "found": found,
        "first": first,
        "inverse": inverse,
    }


def prepared(folder: Path) -> list[Path]:
    """Write the scene's two Sonata inputs unless cached; their paths."""
    paths = [CACHE / f"{folder.name}_{c.split()[0].lower()}.npz" for c in CLOUDS]
    if all(p.exists() for p in paths):
        return paths
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    aligned, _, align = align_output(cloud, dv.world_points())
    dv_centers = dv.cam_to_world[:, :3, 3] @ align[:3, :3].T + align[:3, 3]
    colors = views.images[cloud.pixels]
    CACHE.mkdir(parents=True, exist_ok=True)
    for path, points, centers in zip(
        paths,
        (aligned, cloud.points),
        (dv_centers, views.cam_to_world[:, :3, 3]),
        strict=True,
    ):
        x = cloud_input(points, cloud.pixels, centers.astype(np.float64))
        x["color"] = colors[x["found"]][x["first"]]
        np.savez(path, **x)
    return paths


def predicted(paths: list[Path]) -> None:
    """Run Sonata on every input without a prediction."""
    todo = [p for p in paths if not p.with_suffix(".pred.npz").exists()]
    if todo:
        env = os.environ | {
            "PYTHONPATH": str(SONATA.resolve()),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        command = [str(SONATA / ".venv/bin/python"), str(PREDICT), *map(str, todo)]
        subprocess.run(command, env=env, check=True)  # noqa: S603  our own script


def sonata_labels(path: Path, n: int) -> tuple[np.ndarray, dict]:
    """ScanNet20 index per GT pixel of one cloud (-1 where it has no point), meta."""
    with np.load(path) as x, np.load(path.with_suffix(".pred.npz")) as y:
        out = np.full(n, -1, np.int64)
        out[x["found"]] = y["label"].astype(np.int64)[x["inverse"]]
        return out, json.loads(str(y["meta"]))


def to20(dataset: str) -> dict[str, str]:
    """Each name of the dataset's vocabulary that maps to a ScanNet20 class."""
    if dataset == "hypersim":
        return {c: c for c in SCANNET20}
    table = {
        raw: c.replace("refridgerator", "refrigerator") for raw, c in nyu40().items()
    }
    return {raw: c for raw, c in table.items() if c in SCANNET20} | {
        c: c for c in SCANNET20
    }


def semantic(
    ids: np.ndarray, classes: dict[int, str], names: dict[str, str]
) -> np.ndarray:
    """Each point's index in EVALUATED, len(EVALUATED) if its class maps to none."""
    mapped = {i: names[c] for i, c in classes.items() if c in names}
    return class_index(ids, mapped, EVALUATED)


def scene_row(folder: Path, fitted: tuple | None, dino: object | None) -> dict:
    """Semantic IoU counts of every E144a arm and both Sonata clouds on one scene."""
    arms, ctx = e144a_panst3r.scene_arms(folder, fitted, dino)
    cloud, names = ctx["scene"]["cloud"], to20(ctx["dataset"])
    truth = semantic(cloud.instance, cloud.classes, names)
    n = np.bincount(truth, minlength=len(EVALUATED) + 1)
    out: dict = {
        "dataset": ctx["dataset"],
        "truth": {c: int(n[i]) for i, c in enumerate(EVALUATED) if n[i]},
        "arms": {},
        "sonata": {},
    }
    preds = {k: semantic(v[0][cloud.pixels], v[1], names) for k, v in arms.items()}
    for c, path in zip(CLOUDS, prepared(folder), strict=True):
        labels, out["sonata"][c] = sonata_labels(path, len(truth))
        sonata = dict(enumerate(SCANNET20))
        preds[f"Sonata on {c}"] = semantic(labels, sonata, names)
    for k, pred in preds.items():
        counts = iou_counts(truth, pred, EVALUATED)
        out["arms"][k] = {
            "iou_counts": counts,
            "miou": float(np.mean(list(class_ious(counts).values()))),
        }
    return out


def summary(rows: list[dict]) -> dict[str, dict]:
    """Per arm: pooled and mean mIoU, scenes better than ours and the sign test's p.

    `miou_truth` pools only the classes with truth in the split (ScanNet's mean),
    leaving out the ones a method only predicts.
    """
    present = {c for r in rows for c in r["truth"]}
    out = {}
    for arm in rows[0]["arms"]:
        pooled: dict[str, list[int]] = {}
        for r in rows:
            for c, n in r["arms"][arm]["iou_counts"].items():
                p = pooled.setdefault(c, [0, 0])
                p[0], p[1] = p[0] + n["intersection"], p[1] + n["union"]
        mine = [r["arms"][arm]["miou"] for r in rows]
        ours = [r["arms"]["ours"]["miou"] for r in rows]
        wins = sum(a > b for a, b in zip(mine, ours, strict=True))
        losses = sum(a < b for a, b in zip(mine, ours, strict=True))
        out[arm] = {
            "miou_pooled": float(np.mean([i / u for i, u in pooled.values()])),
            "miou_truth": float(
                np.mean([i / u for c, (i, u) in pooled.items() if c in present])
            ),
            "miou": float(np.mean(mine)),
            "better": f"{wins}/{wins + losses}",
            "p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        }
    return out


def main() -> None:
    """Predict the missing scenes, score every folder into the json, print summaries."""
    out_arg = next(a for a in sys.argv[1:] if a.startswith("--out="))
    path = Path(out_arg.removeprefix("--out="))
    folders = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    predicted([p for f in folders for p in prepared(f)])
    hypersim = [f for f in folders if f.parent.name == "hypersim"]
    fitted = e144a_panst3r.probes() if hypersim else None
    dino = e144a_panst3r.e136a_pooled.Dino() if hypersim else None
    log: dict = {"git": git_hash(), "evaluated": EVALUATED, "scenes": {}}
    for folder in folders:
        row = log["scenes"][folder.name] = scene_row(folder, fitted, dino)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(log, indent=1))
        print(
            folder.name,
            {k: round(v["miou"], 3) for k, v in row["arms"].items()},
            flush=True,
        )
    for dataset in ("hypersim", "scannetpp"):
        rows = [s for s in log["scenes"].values() if s["dataset"] == dataset]
        if rows:
            print(f"{dataset} ({len(rows)} scenes)", flush=True)
            for k, v in summary(rows).items():
                print(
                    f"  {k:28s}",
                    {
                        x: round(y, 3) if isinstance(y, float) else y
                        for x, y in v.items()
                    },
                    flush=True,
                )


if __name__ == "__main__":
    main()
