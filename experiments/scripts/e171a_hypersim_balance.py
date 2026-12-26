"""E171a: the Hypersim naming probe with its loss weighted as pooled mIoU counts.

E136a's logistic regression weights object i by its pixels a_i, so a class counts as its
area; pooled mIoU is a mean over classes. Here, as E136d did on ScanNet++,

    w_i = a_i / A(y_i)^p,    A(c) = sum_{y_i = c} a_i,

p = 0 is area weights, p = 1 gives every class the same total weight, p = 1/2 lies
between. Objects, features (dino+sam), targets, solver and train rooms stay E136a's.

Only names change, so E141a's tables (scored points of each class under each object)
give the exact counts of any naming. In FOLDS folds each train room is named by a probe
fit on the others. Lambda is chosen by pooled mIoU for every p, for a fold on the other
folds' rooms; if an arm's best lambda ends the grid, the grid grows there by one step for
all arms. *In use* is the probe of `--names`: p = 0 with E136a's lambda.

`uv run python -m experiments.scripts.e171a_hypersim_balance tables [--workers=<n>]`
builds the train rooms' missing tables; `... check` runs the known answers; `... cv
[--workers=<n>]` writes runs/e171a_cv/e171a.json. After the result: `... grouped
[--workers=<n>]` repeats the comparison at fixed lambdas with rooms of one Hypersim
volume (ai_VVV) in one fold, since they can look alike; `... figure` draws the result.
"""

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch

from experiments.scripts import e134a_naming, e136a_pooled
from experiments.scripts.e59a_pq_loss import EVALUATED
from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e136a_pooled import Probe
from experiments.scripts.e136d_balanced_probe import weights
from experiments.scripts.e139a_gated_absorb import ARM, LAMBDA
from experiments.scripts.e141a_probe_readouts import (
    REFIT,
    TABLES,
    Table,
    coloured,
    indices,
    parts,
    tabulate,
)
from src.analysis.scene_eval import git_hash
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.segmentation.sam3 import load_prompts

DATA = Path("data/processed/hypersim")
OUT = Path("runs/e171a_cv")
FIGURE = Path("experiments/figures/e171a_hypersim_balance.jpg")
POWERS = (0.0, 0.5, 1.0)
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # E136d's, fixed before the run
FOLDS = 5
RESAMPLES = 2000
RUNG_LAMBDA = 1e-4
RUNG_SLACK = 0.01  # rung 2 may end this far below the oracle
BEDROOM = "ai_006_007_cam_00"
THREADS = 3

Cell = tuple[float, float]  # p, lambda


def rooms(*splits: str) -> list[str]:
    """The splits' rooms that have objects, by name."""
    given = load_config(Path("configs/hypersim.yaml")).scenes(list(splits))
    names = sorted(f"{s}_{c}" for s, c in given.items())
    return [n for n in names if (e136a_pooled.CACHE / f"{n}.npz").exists()]


@lru_cache(maxsize=1)
def prompted() -> list[str]:
    """SAM 3's classes, the one-hot of the probe's input."""
    return sorted(set(load_prompts([e134a_naming.NYU40_PROMPTS]).values()))


@lru_cache(maxsize=256)
def cached(room: str) -> dict[str, np.ndarray]:
    """One room's pooled vectors, names, targets and areas."""
    return e136a_pooled.load(DATA / room)


@lru_cache(maxsize=256)
def tabled(room: str) -> tuple[Table, dict[str, list[str]]]:
    """One room's table and its recorded namings; the objects must be the cache's."""
    with np.load(TABLES / f"{room}.npz") as f:
        table = Table(f["under"], f["total"])
        names = {k: f[k].tolist() for k in ("current", "oracle", "labelled")}
        objects = f["objects"].tolist()
    assert objects == cached(room)["objects"].tolist(), f"{room}: other objects"
    assert names["current"] == cached(room)["current"].tolist(), f"{room}: other names"
    return table, names


def counted(tables: list[Table], names: list[list[str]]) -> np.ndarray:
    """Intersection and union per room and class, (rooms, 2, classes)."""
    out = np.stack(
        [np.stack(parts(t, indices(n))) for t, n in zip(tables, names, strict=True)]
    )
    assert (out[:, 0] <= out[:, 1]).all(), "more hits than points"
    return out


def pooled(counts: np.ndarray) -> np.ndarray:
    """MIoU of (..., 2, classes) summed counts, over the classes with any point."""
    inter, union = counts[..., 0, :], counts[..., 1, :]
    present = union > 0
    assert present.any(-1).all(), "nothing to score"
    return (inter / np.where(present, union, 1)).sum(-1) / present.sum(-1)


def interval(arm: np.ndarray, base: np.ndarray) -> tuple[float, float]:
    """95% interval of the pooled mIoU gain of arm over base, rooms resampled."""
    assert arm.shape == base.shape, (arm.shape, base.shape)
    n = len(arm)
    drawn = np.random.default_rng(0).integers(0, n, (RESAMPLES, n))
    times = np.stack([np.bincount(d, minlength=n) for d in drawn])
    gains = pooled(np.tensordot(times, arm, 1)) - pooled(np.tensordot(times, base, 1))
    low, high = np.percentile(gains, (2.5, 97.5)).tolist()
    return low, high


def best(grid: dict[float, np.ndarray], some: np.ndarray) -> float:
    """The lambda with the best pooled mIoU on some of the rooms."""
    got = {lam: float(pooled(c[some].sum(0))) for lam, c in grid.items()}
    return max(got, key=got.__getitem__)


def nested(grid: dict[float, np.ndarray]) -> list[float]:
    """Each fold's lambda, chosen on the rooms of the other folds."""
    fold = np.arange(len(next(iter(grid.values())))) % FOLDS
    return [best(grid, fold != k) for k in range(FOLDS)]


def grown(lambdas: tuple[float, ...], chosen: list[float]) -> tuple[float, ...]:
    """The grid, one step of ten longer at each end that some arm chose."""
    low, high = min(lambdas), max(lambdas)
    more = [low / 10] * (low in chosen) + [high * 10] * (high in chosen)
    return tuple(sorted({*lambdas, *more}))


def fitted(train: list[str], power: float, lam: float) -> Probe:
    """The probe fit on the named rooms."""
    x, y, area = e136a_pooled.stacked([cached(r) for r in train], ARM, prompted())
    return e136a_pooled.fit(x, y, weights(y, area, power), lam)


def named(probe: Probe, room: str) -> list[str]:
    """The probe's name for every object of a room."""
    x = e136a_pooled.inputs(cached(room), "dino", prompted())
    return e136a_pooled.predict(probe, x)


def held_out(
    job: tuple[float, float, int], train: list[str], folds: list[int]
) -> dict[str, list[str]]:
    """The names of one fold's rooms by the probe fit on the other folds."""
    torch.set_num_threads(THREADS)
    power, lam, fold = job
    start = time.perf_counter()
    of = list(zip(train, folds, strict=True))
    probe = fitted([r for r, k in of if k != fold], power, lam)
    out = {r: named(probe, r) for r, k in of if k == fold}
    print(job, f"{time.perf_counter() - start:.0f} s", flush=True)
    return out


def tables(workers: int) -> None:
    """Build the train rooms' missing tables."""
    todo = [
        DATA / r
        for r in rooms("train", "train_extra")
        if not (TABLES / f"{r}.npz").exists()
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, context) as pool:
        for folder, seconds in zip(todo, pool.map(tabulate, todo), strict=True):
            print(folder.name, f"{seconds:.0f} s", flush=True)


def rung(some: list[str]) -> None:
    """Fit and score each p on the same rooms: names right, mIoU at the oracle's."""
    known = [tabled(r) for r in some]
    of = [t for t, _ in known]
    oracle = pooled(counted(of, [n["oracle"] for _, n in known]).sum(0))
    for power in POWERS:
        probe = fitted(some, power, RUNG_LAMBDA)
        given = [named(probe, r) for r in some]
        pairs = [
            (a, b)
            for r, names in zip(some, given, strict=True)
            for a, b in zip(names, cached(r)["target"].tolist(), strict=True)
            if b != e136a_pooled.NONE
        ]
        hit = sum(a == b for a, b in pairs)
        got = pooled(counted(of, given).sum(0))
        print(f"  {len(some)} rooms, p {power:g}: {hit} of {len(pairs)} named right, "
              f"pooled mIoU {got:.3f}, oracle {oracle:.3f}", flush=True)  # fmt: skip
        if len(some) == 1:
            assert hit == len(pairs), "a training object is named wrong"
        assert got >= oracle - RUNG_SLACK, "below the oracle"


def check() -> None:
    """The known answers: tables, both rungs, and E136a's probe on dev and val."""
    train = rooms("train", "train_extra")
    for r in train:
        tabled(r)
    print(f"{len(train)} train tables hold the caches' objects and names", flush=True)
    rung([BEDROOM])
    rung(rooms("dev"))
    probe = fitted(train, 0.0, LAMBDA)
    for split in ("dev", "val"):
        path = Path(f"runs/e136a_{split}/e136a.json")
        record = json.loads(path.read_text(encoding="utf-8"))["scenes"]
        was = e134a_naming.pooled(list(record.values()), ARM)
        some = rooms(split)
        assert set(some) == set(record), split
        of = [tabled(r)[0] for r in some]
        got = pooled(counted(of, [named(probe, r) for r in some]).sum(0))
        print(f"  in use on {split}: {got:.4f}, E136a {was:.4f}", flush=True)
        assert abs(got - was) <= REFIT, split


def cross_validate(workers: int) -> None:
    """Every p, lambda and fold on the train rooms; the arms and their gains."""
    train = rooms("train", "train_extra")
    known = [tabled(r) for r in train]
    of = [t for t, _ in known]
    names: dict[Cell, dict[str, list[str]]] = {}
    grids: dict[float, dict[float, np.ndarray]] = {p: {} for p in POWERS}
    folds_of = [i % FOLDS for i in range(len(train))]

    def run(lambdas: tuple[float, ...]) -> None:
        jobs = list(product(POWERS, lambdas, range(FOLDS)))
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, context) as pool:
            same = ([a] * len(jobs) for a in (train, folds_of))
            got = list(pool.map(held_out, jobs, *same))
        for (p, lam, _), part in zip(jobs, got, strict=True):
            names.setdefault((p, lam), {}).update(part)
        for p, lam in product(POWERS, lambdas):
            grids[p][lam] = counted(of, [names[p, lam][r] for r in train])

    run(LAMBDAS)
    everywhere = np.ones(len(train), bool)
    first = [best(grids[p], everywhere) for p in POWERS]
    more = tuple(k for k in grown(LAMBDAS, first) if k not in LAMBDAS)
    if more:
        print(f"best lambdas {first} end the grid, adding {more}", flush=True)
        run(more)

    given = {k: [n[k] for _, n in known] for k in ("current", "labelled")}
    given["in use"] = [names[0.0, LAMBDA][r] for r in train]
    final, folds = {}, {}
    for p in POWERS:
        arm, own = f"p{p:g}", nested(grids[p])
        given[arm] = [names[p, own[i % FOLDS]][r] for i, r in enumerate(train)]
        final[arm], folds[arm] = best(grids[p], everywhere), own
        cells = {
            k: round(float(pooled(c.sum(0))), 3) for k, c in sorted(grids[p].items())
        }
        print(arm, cells, f"per fold {own}, final {final[arm]}", flush=True)
    counts = {k: counted(of, v) for k, v in given.items()}
    report = {}
    present = {c for n in given["current"] for c in n if c in EVALUATED}
    present |= {
        EVALUATED[i] for i in np.flatnonzero(np.sum([t.total for t in of], 0)).tolist()
    }
    for k, c in counts.items():
        value = float(pooled(c.sum(0)))
        gains = {
            b: [value - float(pooled(counts[b].sum(0))), *interval(c, counts[b])]
            for b in ("current", "in use", "p0")
        }
        never = sorted(present - {n for room in given[k] for n in room})
        report[k] = {"pooled": value, "gains": gains, "never": never}
        shown = ", ".join(
            f"{b} {g:+.3f} [{lo:+.3f}, {hi:+.3f}]" for b, (g, lo, hi) in gains.items()
        )
        print(f"  {k:9s} {value:.3f}; over {shown}; never named {never}", flush=True)
    log = {
        "git": git_hash(),
        "rooms": train,
        "classes": EVALUATED,
        "lambda": final,
        "lambda_per_fold": folds,
        "grid": {
            f"p{p:g}": {k: float(pooled(c.sum(0))) for k, c in g.items()}
            for p, g in grids.items()
        },
        "report": report,
        "names": given,
        "counts": {k: c.tolist() for k, c in counts.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e171a.json").write_text(json.dumps(log), encoding="utf-8")


def by_volume(train: list[str]) -> list[int]:
    """Folds that split no volume, filled from the largest volume, emptiest fold first."""
    volumes = [r[: len("ai_001")] for r in train]
    size, fold = [0] * FOLDS, {}
    for v in sorted(set(volumes), key=lambda v: (-volumes.count(v), v)):
        fold[v] = size.index(min(size))
        size[fold[v]] += volumes.count(v)
    return [fold[v] for v in volumes]


def grouped(workers: int) -> None:
    """In use against p = 1/2 and 1 at their final lambdas, folds by room or volume."""
    log = json.loads((OUT / "e171a.json").read_text(encoding="utf-8"))
    train = log["rooms"]
    of = [tabled(r)[0] for r in train]
    arms = {"in use": (0.0, LAMBDA)}
    arms |= {f"p{p:g}": (p, log["lambda"][f"p{p:g}"]) for p in POWERS if p > 0}
    ways = {"room": [i % FOLDS for i in range(len(train))], "volume": by_volume(train)}
    jobs = [
        (w, (*cell, k)) for w, cell, k in product(ways, arms.values(), range(FOLDS))
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, context) as pool:
        got = list(
            pool.map(
                held_out,
                [j for _, j in jobs],
                [train] * len(jobs),
                [ways[w] for w, _ in jobs],
            )
        )
    names: dict[tuple[str, Cell], dict[str, list[str]]] = {}
    for (w, (p, lam, _)), part in zip(jobs, got, strict=True):
        names.setdefault((w, (p, lam)), {}).update(part)
    for w in ways:
        counts = {
            k: counted(of, [names[w, cell][r] for r in train])
            for k, cell in arms.items()
        }
        for k, c in counts.items():
            low, high = interval(c, counts["in use"])
            value = pooled(c.sum(0))
            gain = value - pooled(counts["in use"].sum(0))
            print(f"  folds by {w}, {k}: {value:.3f}, over in use {gain:+.3f} "
                  f"[{low:+.3f}, {high:+.3f}]", flush=True)  # fmt: skip


def per_class(counts: np.ndarray) -> np.ndarray:
    """IoU of each class over all rooms, nan where it has no point."""
    inter, union = counts.sum(0)
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def per_room(counts: np.ndarray) -> np.ndarray:
    """Each room's own mIoU, nan where a room has no scored point."""
    some = (counts[:, 1] > 0).any(-1)
    out = np.full(len(counts), np.nan)
    out[some] = pooled(counts[some])
    return out


def figure() -> None:
    """The rooms that gain and lose most, the arms' gains and the change per class."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    log = json.loads((OUT / "e171a.json").read_text(encoding="utf-8"))
    train, counts = log["rooms"], {k: np.array(v) for k, v in log["counts"].items()}
    arm = max(("p0.5", "p1"), key=lambda k: log["report"][k]["pooled"])
    change = per_room(counts[arm]) - per_room(counts["in use"])
    shown = {"most gained": int(np.nanargmax(change)),
             "most lost": int(np.nanargmin(change))}  # fmt: skip
    drawn, area = [], np.zeros(len(EVALUATED))
    for title, i in shown.items():
        with np.load(TABLES / f"{train[i]}.npz") as f:
            ids, objects = f["ids"], f["objects"].tolist()
        gt = GroundTruth.load(DATA / train[i] / f"gt_{STEM}.npz")
        given = {
            k: dict(zip(objects, log["names"][k][i], strict=True))
            for k in ("in use", arm)
        }
        moved = [o for o in objects if given["in use"][o] != given[arm][o]]
        v = int(np.isin(ids, moved).sum((1, 2)).argmax())
        maps = {k: (ids[v], n) for k, n in given.items()}
        maps["true"] = (gt.instance_ids[v], dict(gt.classes))
        for m, n in maps.values():
            for o, size in zip(*np.unique(m, return_counts=True), strict=True):
                if n.get(int(o)) in EVALUATED:
                    area[EVALUATED.index(n[int(o)])] += size
        image = Views.load(DATA / train[i] / f"{STEM}.npz").images[v]
        drawn.append((f"{title}: {train[i]}, view {v}, {change[i]:+.2f}", image, maps))
    palette = [*mpl.colormaps["tab20"].colors, *mpl.colormaps["tab20b"].colors]
    seen = [i for i in np.argsort(-area).tolist() if area[i] > 0]
    colours = {EVALUATED[i]: palette[k % len(palette)] for k, i in enumerate(seen)}

    fig = plt.figure(figsize=(19, 15.5))
    grid = fig.add_gridspec(4, 1, height_ratios=[4, 4, 0.9, 5], hspace=0.16)
    for row, (title, image, maps) in enumerate(drawn):
        axes = grid[row].subgridspec(1, 4, wspace=0.03).subplots()
        axes[0].imshow(image)
        axes[0].set_title(title, fontsize=10)
        text = {"in use": "probe in use (area weights)", arm: f"{arm}, held out",
                "true": "true names"}  # fmt: skip
        for ax, (k, (m, n)) in zip(axes[1:], maps.items(), strict=True):
            ax.imshow(coloured(m, n, colours))
            ax.set_title(text[k], fontsize=10)
        for ax in axes:
            ax.axis("off")
    key = fig.add_subplot(grid[2])
    key.axis("off")
    patches = [mpl.patches.Patch(color=c, label=k) for k, c in colours.items()]
    key.legend(handles=patches, ncol=11, loc="center", frameon=False)
    left, right = grid[3].subgridspec(1, 2, wspace=0.14, width_ratios=[1, 2]).subplots()
    for x, k in enumerate(("current", "p0", "p0.5", "p1")):
        gain, low, high = log["report"][k]["gains"]["in use"]
        left.bar(x, gain, 0.6, color="C3" if k == arm else "C7")
        left.plot([x, x], [low, high], color="k", lw=1.5)
        left.text(x + 0.05, max(high, 0) + 0.003, f"{gain:+.3f}", ha="left")
    left.axhline(0, color="k", lw=0.8)
    left.set_xticks(range(4), ["SAM 3's names", "p0", "p0.5", "p1"])
    left.set_ylabel("pooled mIoU, arm - probe in use")
    left.set_title(f"{len(train)} train rooms, cross-validated, line: 95 % over rooms")
    before, after = per_class(counts["in use"]), per_class(counts[arm])
    total = counts["labelled"][:, 1].sum(0)
    rooms_with = (np.array([tabled(r)[0].total for r in train]) > 0).sum(0)
    some = np.isfinite(before) & np.isfinite(after)
    share = 100 * total / total.sum()
    right.scatter(share[some], (after - before)[some], s=8 + 2 * rooms_with[some],
                  color="C3", alpha=0.6)  # fmt: skip
    for i in np.flatnonzero(some & (np.abs(after - before) > 0.08)).tolist():
        right.annotate(f"{EVALUATED[i]} ({rooms_with[i]} rooms)",
                       (share[i], after[i] - before[i]), fontsize=8,
                       xytext=(5, 4), textcoords="offset points")  # fmt: skip
    right.axhline(0, color="k", lw=0.8)
    right.set_xscale("log")
    right.set_xlabel("share of the scored points, %")
    right.set_ylabel(f"IoU of a class, {arm} - probe in use")
    right.set_title("Each class; dot size: rooms that contain it")
    fig.suptitle("E171a: same objects, only their names change. Colour: class; white: "
                 "none", y=0.91)  # fmt: skip
    fig.savefig(FIGURE, dpi=90, bbox_inches="tight", pil_kwargs={"quality": 88})
    print(FIGURE)


def main() -> None:
    """Build the tables, run the checks, cross-validate, regroup the folds or draw."""
    command, rest = sys.argv[1], sys.argv[2:]
    flags = dict(a[2:].split("=", 1) for a in rest)
    if command == "tables":
        tables(int(flags.get("workers", 4)))
    elif command == "check":
        check()
    elif command == "grouped":
        grouped(int(flags.get("workers", 1)))
    elif command == "figure":
        figure()
    else:
        assert command == "cv", command
        cross_validate(int(flags.get("workers", 1)))


if __name__ == "__main__":
    main()
