"""E136d: the ScanNet++ naming probe with its loss weighted as pooled mIoU counts.

E136b's logistic regression weights object i by its pixels a_i, so a class counts as its
area; pooled mIoU is a mean over classes. Here

    w_i = a_i / A(y_i)^p,    A(c) = sum_{y_i = c} a_i,

p = 0 is E136b, p = 1 gives every class the same total weight, p = 1/2 lies between.
Objects, features, targets, solver and scenes stay E136b's; lambda is chosen by pooled
mIoU for every p.

Only names change, so E141a's table (scored points of each class under each object)
gives the exact mIoU counts of any naming. It is read off E136b's cached label maps, so
the train scenes can be scored too: in FOLDS folds each is named by a probe fit on the
others, and lambda for a fold is the best on the other folds.

`uv run python -m experiments.scripts.e136d_balanced_probe rung <folder> ...` fits and
scores on the same scenes; `... check --split=<dev|val> <folder> ...` compares the
tables with E136b's record; `... cv [--workers=<n>] <folder> ...` writes
runs/e136d_cv; `... score --train=<f1,f2,...> --split=<dev|val> [--workers=<n>]
<folder> ...` fits every arm with the lambda of the cross-validation and runs the full
scorer into runs/e136d_<split>.
"""

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.scripts import e134a_naming, e136a_pooled, e136b_scannetpp_probe
from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e136a_pooled import Probe
from experiments.scripts.e141a_probe_readouts import Table, parts
from src.analysis.scene_eval import git_hash
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import NO_INSTANCE, count_pairs
from src.segmentation.linked import TOP100
from src.segmentation.sam3 import load_prompts

FEATURES = ("dino", "dino+sam")
POWERS = (0.0, 0.5, 1.0)
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # fixed before the run
FOLDS = 5
RUNG_LAMBDA = 1e-4
CV = Path("runs/e136d_cv")
KEYS = ("objects", "dino", "current", "target", "labelled", "area")


def arm_name(feature: str, power: float) -> str:
    """An arm's name in the records, e.g. `dino+sam p1`."""
    return f"{feature} p{power:g}"


ARMS = {arm_name(f, p): (f, p) for f, p in product(FEATURES, POWERS)}


def weights(y: list[str], area: np.ndarray, power: float) -> np.ndarray:
    """a_i / A(y_i)^power, the loss weight of each object (module)."""
    assert area.shape == (len(y),), (area.shape, len(y))
    assert (area > 0).all(), "objects without pixels"
    assert 0 <= power <= 1, power
    _, of = np.unique(y, return_inverse=True)
    out = area / np.bincount(of, weights=area)[of] ** power
    assert np.isfinite(out).all(), "non-finite weights"
    return out


@lru_cache(maxsize=1)
def classes() -> tuple[str, ...]:
    """The evaluated benchmark classes, the columns of the tables."""
    return tuple(sorted(vocabulary()[1] | STUFF))


@lru_cache(maxsize=1)
def prompted() -> list[str]:
    """SAM 3's 100 classes, the one-hot of the +sam arms."""
    return sorted(set(load_prompts([TOP100]).values()))


@lru_cache(maxsize=256)
def cached(name: str) -> dict[str, np.ndarray]:
    """One scene's E136b cache without its label map."""
    with np.load(e136b_scannetpp_probe.CACHE / f"{name}.npz") as f:
        return {k: f[k] for k in KEYS}


def table(folder: Path) -> Table:
    """Scored points of each class under each object of E136b's label map."""
    with np.load(e136b_scannetpp_probe.CACHE / f"{folder.name}.npz") as f:
        ids, objects = f["ids"], f["objects"].tolist()
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    names, column = (
        benchmark(gt.classes, *vocabulary()),
        {c: i for i, c in enumerate(classes())},
    )
    row, valid = {o: i for i, o in enumerate(objects)}, gt.depth > 0
    under = np.zeros((len(objects), len(column)), np.int64)
    total = np.zeros(len(column), np.int64)
    pairs = count_pairs(
        ids[valid].astype(np.int64), gt.instance_ids[valid].astype(np.int64)
    )
    for o, g, n in zip(*(a.tolist() for a in pairs), strict=True):
        if names.get(g) in column:
            total[column[names[g]]] += n
            if o != NO_INSTANCE:
                under[row[o], column[names[g]]] += n
    return Table(under, total)


def counted(scene: Table, names: list[str]) -> dict[str, dict[str, int]]:
    """The scorer's `iou_counts` of one naming (raw or benchmark names)."""
    mapped = benchmark(dict(enumerate(names)), *vocabulary())
    column = {c: i for i, c in enumerate(classes())}
    chosen = [column.get(mapped[i], len(column)) for i in range(len(names))]
    inter, union = parts(scene, np.array(chosen, np.int64))
    return {
        c: {"intersection": int(i), "union": int(u)}
        for c, i, u in zip(classes(), inter, union, strict=True)
        if u
    }


def fitted(train: list[str], arm: str, lam: float) -> Probe:
    """One arm's probe on the named scenes."""
    feature, power = ARMS[arm]
    x, y, area = e136a_pooled.stacked([cached(n) for n in train], feature, prompted())
    return e136a_pooled.fit(x, y, weights(y, area, power), lam)


def named(probe: Probe, arm: str, scene: str) -> list[str]:
    """The probe's name for every object of one scene."""
    sam = prompted() if "+" in arm else None
    return e136a_pooled.predict(probe, e136a_pooled.inputs(cached(scene), "dino", sam))


def held_out(job: tuple[str, float, int], scenes: list[str]) -> dict[str, list[str]]:
    """The names of one fold's scenes by the probe fit on the other folds."""
    torch.set_num_threads(3)
    arm, lam, fold = job
    start = time.perf_counter()
    probe = fitted([s for i, s in enumerate(scenes) if i % FOLDS != fold], arm, lam)
    out = {s: named(probe, arm, s) for s in scenes[fold::FOLDS]}
    print(job, f"{time.perf_counter() - start:.0f} s", flush=True)
    return out


def as_rows(counts: list[dict[str, dict]]) -> list[dict]:
    """Per scene {arm: counts} in the form E134a's `pooled` reads."""
    return [
        {"arms": {k: {"iou_counts": c} for k, c in scene.items()}} for scene in counts
    ]


def best(rows: list[dict], arm: str) -> float:
    """The lambda whose held-out names give the arm the best pooled mIoU."""
    got = {k: e134a_naming.pooled(rows, f"{arm} {k}") for k in LAMBDAS}
    return max(got, key=got.__getitem__)


def nested(rows: list[dict], arm: str) -> list[float]:
    """Each scene's lambda, chosen on the scenes of the other folds."""
    per_fold = [
        best([r for i, r in enumerate(rows) if i % FOLDS != k], arm)
        for k in range(FOLDS)
    ]
    return [per_fold[i % FOLDS] for i in range(len(rows))]


def unnamed(rows: list[dict], names: list[list[str]]) -> int:
    """How many classes of the ground truth or of SAM 3's names no object gets."""
    present = {c for r in rows for c in r["arms"]["current"]["iou_counts"]}
    return len(present - {n for scene in names for n in scene})


def report(rows: list[dict], names: dict[str, list[list[str]]]) -> dict[str, dict]:
    """Pooled mIoU, its gain with interval and the classes never named, per arm."""
    base, out = e134a_naming.pooled(rows, "current"), {}
    for arm, given in names.items():
        value = e134a_naming.pooled(rows, arm)
        low, high = e136b_scannetpp_probe.interval(rows, arm)
        out[arm] = {
            "pooled": value,
            "gain": value - base,
            "interval": [low, high],
            "never_named": unnamed(rows, given),
        }
        print(f"  {arm:13s} {value:.3f} {value - base:+.3f} [{low:+.3f}, {high:+.3f}]"
              f", {out[arm]['never_named']} classes never named", flush=True)  # fmt: skip
    return out


def rung(folders: list[Path]) -> None:
    """Fit and score on the same scenes: the names must be right."""
    scenes = [f.name for f in folders]
    tables = [table(f) for f in folders]
    names = {
        k: [cached(s)[k].tolist() for s in scenes] for k in ("current", "labelled")
    }
    for arm in ARMS:
        probe = fitted(scenes, arm, RUNG_LAMBDA)
        names[arm] = [named(probe, arm, s) for s in scenes]
        pairs = [
            (n, t)
            for s, given in zip(scenes, names[arm], strict=True)
            for n, t in zip(given, cached(s)["target"].tolist(), strict=True)
            if t != e136a_pooled.NONE
        ]
        hit = sum(n == t for n, t in pairs)
        print(f"{arm}: {hit} of {len(pairs)} training objects named right", flush=True)
    rows = as_rows(
        [{k: counted(t, v[i]) for k, v in names.items()} for i, t in enumerate(tables)]
    )
    report(rows, names)


def check(folders: list[Path], split: str) -> None:
    """The tables give E136b's recorded counts for its arms in every scene."""
    path = Path(f"runs/e136b_{split}/e136b.json")
    before = json.loads(path.read_text(encoding="utf-8"))["scenes"]
    for f in folders:
        names = before[f.name]["names"] | {
            "current": cached(f.name)["current"].tolist()
        }
        scene = table(f)
        for arm, given in names.items():
            was = before[f.name]["arms"][arm]["iou_counts"]
            assert counted(scene, given) == was, (f.name, arm)
    print(f"{split}: {len(folders)} scenes repeat E136b's counts", flush=True)


def cross_validate(folders: list[Path], workers: int) -> None:
    """Every arm, lambda and fold on the train scenes, into runs/e136d_cv."""
    scenes = [f.name for f in folders]
    jobs = list(product(ARMS, LAMBDAS, range(FOLDS)))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, context) as pool:
        tables = list(pool.map(table, folders))
        results = list(pool.map(partial(held_out, scenes=scenes), jobs))
    given: dict[str, dict[str, list[str]]] = {}
    for (arm, lam, _), names in zip(jobs, results, strict=True):
        given.setdefault(f"{arm} {lam}", {}).update(names)
    counts = [
        {k: counted(t, v[s]) for k, v in given.items()}
        | {k: counted(t, cached(s)[k].tolist()) for k in ("current", "labelled")}
        for s, t in zip(scenes, tables, strict=True)
    ]
    rows = as_rows(counts)
    names = {
        k: [cached(s)[k].tolist() for s in scenes] for k in ("current", "labelled")
    }
    lambdas, grid = {}, {}
    for arm in ARMS:
        own = nested(rows, arm)
        for r, lam in zip(rows, own, strict=True):
            r["arms"][arm] = r["arms"][f"{arm} {lam}"]
        names[arm] = [given[f"{arm} {k}"][s] for s, k in zip(scenes, own, strict=True)]
        lambdas[arm] = best(rows, arm)
        grid[arm] = {k: e134a_naming.pooled(rows, f"{arm} {k}") for k in LAMBDAS}
        print(arm, {k: round(v, 3) for k, v in grid[arm].items()},
              f"per fold {own[:FOLDS]}, final {lambdas[arm]}", flush=True)  # fmt: skip
    log = {
        "git": git_hash(),
        "scenes": scenes,
        "grid": grid,
        "lambda": lambdas,
        "report": report(rows, names),
        "names": names,
        "counts": {k: [r["arms"][k]["iou_counts"] for r in rows] for k in names},
    }
    CV.mkdir(parents=True, exist_ok=True)
    (CV / "e136d.json").write_text(json.dumps(log), encoding="utf-8")


def score(folders: list[Path], flags: dict[str, str]) -> None:
    """Fit every arm on the train scenes and run the full scorer on the folders."""
    split, workers = flags["split"], int(flags.get("workers", 1))
    lambdas = json.loads((CV / "e136d.json").read_text(encoding="utf-8"))["lambda"]
    train = [Path(p).name for p in flags["train"].split(",")]
    before = json.loads(
        Path(f"runs/e136b_{split}/e136b.json").read_text(encoding="utf-8")
    )["scenes"]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, context) as pool:
        fits = [pool.submit(fitted, train, k, lambdas[k]) for k in ARMS]
        probes = {k: f.result() for k, f in zip(ARMS, fits, strict=True)}
        work = partial(e136b_scannetpp_probe.scored, probes=probes, prompted=prompted())
        log: dict = {"git": git_hash(), "lambda": lambdas, "scenes": {}}
        for f, s in zip(folders, pool.map(work, folders), strict=True):
            for arm in ("current", "oracle", "labelled"):
                was = before[f.name]["arms"][arm]["iou_counts"]
                assert s["arms"][arm]["iou_counts"] == was, (f.name, arm)
            log["scenes"][f.name] = s
            print(f.name, "scored", flush=True)
    rows = list(log["scenes"].values())
    names = {k: [r["names"][k] for r in rows] for k in ("labelled", *ARMS)}
    names["current"] = [cached(f.name)["current"].tolist() for f in folders]
    log["report"] = report(rows, names)
    log["summary"] = e134a_naming.summary(rows)
    for k in names:
        print(f"  {k:13s}",
              {x: round(y, 3) for x, y in log["summary"][k].items()})  # fmt: skip
    out = Path(f"runs/e136d_{split}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "e136d.json").write_text(json.dumps(log), encoding="utf-8")


def main() -> None:
    """Run a rung, the table check, the cross-validation or the scoring of a split."""
    command, rest = sys.argv[1], sys.argv[2:]
    flags = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    folders = [Path(a) for a in rest if not a.startswith("--")]
    if command == "rung":
        rung(folders)
    elif command == "check":
        check(folders, flags["split"])
    elif command == "cv":
        cross_validate(folders, int(flags.get("workers", 1)))
    else:
        assert command == "score", command
        score(folders, flags)


if __name__ == "__main__":
    main()
