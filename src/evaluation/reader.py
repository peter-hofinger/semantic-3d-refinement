"""A simulated reader of a labelled reconstruction: counts, sizes and distances.

A 3D-aware language model would read three numbers off a labelled point cloud: how many
objects of a class, how large one is, how far two are apart (the numeric questions of
VSI-Bench, Yang et al. 2025, "Thinking in Space"). No model is asked: the answers are
computed from the labelled points and scored by VSI-Bench's mean relative accuracy,

    MRA(g, r) = mean over theta in {0.50, 0.55, ..., 0.95} of [|g - r| / r < 1 - theta].

An object is an instance of a named class with at least `LEAST` pixels over all views;
a class that occurs once names an object for size and distance, and a question about an
absent class scores 0. Classes absent from the room are never asked about, so an
invented object costs only through the count of a class the room has.

Size and distance are measured on points, robust to a few flying ones; `box_size` and
`box_gap` measure them as a reader of a box list would (E130i), with the same questions.

Written by Peter Hofinger for E102ai; moved here unchanged so the breakdown of label
errors and later work score against one fixed reader.
"""

from collections.abc import Callable
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from src.loaders.ground_truth import STUFF_BASE

LEAST = 500  # pixels over all views below which nothing counts as an object
VAGUE = frozenset(
    {
        "otherstructure",
        "otherfurniture",
        "otherprop",
        "unknown",
        "wall",
        "floor",
        "ceiling",
    }
)
LEVELS = np.arange(0.5, 0.96, 0.05)
QUESTIONS = ("count", "size", "distance")
NEAR = 0.2  # m; pairs closer than this are touching, not asked about


def accuracy(guess: float, real: float) -> float:
    """VSI-Bench's mean relative accuracy of one number."""
    assert real > 0, real  # noqa: S101
    return float(np.mean(abs(guess - real) / real < 1 - LEVELS))


def counted(ids: np.ndarray, classes: dict, valid: np.ndarray) -> set[int]:
    """Ids the reader counts as objects: named class, enough valid pixels."""
    assert ids.shape == valid.shape, (ids.shape, valid.shape)  # noqa: S101
    kept = ids[valid]
    found, n = np.unique(kept[kept >= 0], return_counts=True)
    return {
        int(i)
        for i, k in zip(found, n, strict=True)
        if k >= LEAST and i < STUFF_BASE and classes[int(i)] not in VAGUE
    }


def objects(
    ids: np.ndarray, classes: dict, points: np.ndarray, valid: np.ndarray
) -> dict[str, list[np.ndarray]]:
    """Point sets per class, largest object first."""
    assert points.shape == (*ids.shape, 3), (points.shape, ids.shape)  # noqa: S101
    kept, cloud = ids[valid], points[valid]
    out: dict = {}
    for i in sorted(counted(ids, classes, valid)):
        out.setdefault(classes[i], []).append(cloud[kept == i])
    return {c: sorted(v, key=len, reverse=True) for c, v in out.items()}


def size(cloud: np.ndarray) -> float:
    """Longest principal extent between the 2nd and 98th percentile."""
    cloud = cloud - cloud.mean(0)
    across = (
        cloud
        @ np.linalg.svd(cloud[:: max(1, len(cloud) // 5000)], full_matrices=False)[2].T
    )
    return float((np.percentile(across, 98, 0) - np.percentile(across, 2, 0)).max())


def apart(a: np.ndarray, b: np.ndarray) -> float:
    """Distance of the closest points, robust to a few flying ones."""
    d = cKDTree(b[:: max(1, len(b) // 5000)]).query(a[:: max(1, len(a) // 5000)])[0]
    return float(np.percentile(d, 1))


def box_size(cloud: np.ndarray) -> float:
    """Longest side of the axis-aligned box of all points."""
    return float(np.ptp(cloud, 0).max())


def box_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between the axis-aligned boxes of all points, 0 if they overlap."""
    step = np.maximum(0.0, np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)))
    return float(np.linalg.norm(step))


Measure = Callable[[np.ndarray], float]
Gap = Callable[[np.ndarray, np.ndarray], float]


def answers(
    real: dict, guess: dict, measure: Measure = size, gap: Gap = apart
) -> dict[str, list[float]]:
    """Scores of every question of one scene, sizes and distances by the given rules."""
    once = sorted(c for c, v in real.items() if len(v) == 1)
    out: dict = {
        "count": [
            accuracy(float(len(guess.get(c, []))), float(len(v)))
            for c, v in real.items()
        ]
    }
    out["size"] = [
        accuracy(measure(guess[c][0]), measure(real[c][0])) if c in guess else 0.0
        for c in once
    ]
    out["distance"] = []
    for a, b in combinations(once, 2):
        truth = gap(real[a][0], real[b][0])
        if truth > NEAR:
            out["distance"].append(
                accuracy(gap(guess[a][0], guess[b][0]), truth)
                if a in guess and b in guess
                else 0.0
            )
    return out


def summary(scenes: list[dict[str, list[float]]]) -> dict[str, float]:
    """Per question the mean over scenes of the scene mean, in percent, and their mean.

    A scene without questions of a kind is left out of that kind's mean, as in E102ai.
    """
    out = {
        q: 100 * float(np.mean([np.mean(s[q]) for s in scenes if s[q]]))
        for q in QUESTIONS
    }
    out["mean"] = float(np.mean([out[q] for q in QUESTIONS]))
    assert all(0 <= v <= 100 for v in out.values()), out  # noqa: S101, PLR2004
    return out
