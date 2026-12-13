"""E102ai, second part: distances between objects without the flying points, and metric scale.

`uv run python -m experiments.scripts.e102ai_distances`
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ai_vlm_limits import STEM
from src.evaluation.labeled import umeyama
from src.evaluation.reader import accuracy, apart, objects, size
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import gt_geometry

from resdba.edge_snap import log_range  # isort: skip

rows: dict = {}
errors = []
for folder in sorted(Path("data/processed").glob("hypersim*/*_cam_*")):
    if not (folder / f"sam3image-nyu40-t0.3_{STEM}.npz").is_file():
        continue
    views, gt = (
        Views.load(folder / f"{STEM}.npz"),
        GroundTruth.load(folder / f"gt_{STEM}.npz"),
    )
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    ok = gt.depth > 0
    real = gt_geometry(views, gt).world_points().astype(np.float64)
    raw = dv.world_points().astype(np.float64)
    s, r, t = umeyama(raw[ok], real[ok])
    moved = s * raw @ r.T + t
    flat = (log_range(torch.from_numpy(dv.depth).log()) <= 0.05).numpy()
    inverse = np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float64)
    metric = (dv.intrinsics[:, 0, 0] / dv.depth.shape[2])[:, None, None] / np.maximum(
        inverse, 1e-3
    )
    scale = float(np.median(metric / dv.depth))
    errors.append(abs(scale / float(s) - 1))
    sets = {
        "Déjà View": (moved, ok),
        "Déjà View, flat pixels only": (moved, ok & flat),
        "Déjà View, flat pixels, DepthPro's scale": (raw * scale, ok & flat),
        "true, flat pixels only": (
            real,
            ok
            & (
                log_range(torch.from_numpy(np.where(ok, gt.depth, 1.0)).float().log())
                <= 0.05
            ).numpy(),
        ),
    }
    a = objects(gt.instance_ids, gt.classes, real, ok)
    once = sorted(c for c, v in a.items() if len(v) == 1)
    for name, (cloud, keep) in sets.items():
        b = objects(gt.instance_ids, gt.classes, cloud, keep)
        pairs = [
            (x, y, d)
            for x, y in combinations(once, 2)
            if (d := apart(a[x][0], a[y][0])) > 0.2
        ]
        got = [
            accuracy(apart(b[x][0], b[y][0]), d) if x in b and y in b else 0.0
            for x, y, d in pairs
        ]
        sizes = [
            accuracy(size(b[x][0]), size(a[x][0])) if x in b else 0.0 for x in once
        ]
        rows.setdefault(name, []).append(
            (np.mean(got) if got else np.nan, np.mean(sizes) if sizes else np.nan)
        )
    print(
        folder.name,
        {
            k: [round(100 * float(x)) for x in np.nan_to_num(v[-1])]
            for k, v in rows.items()
        },
        "scale off by",
        round(100 * errors[-1], 1),
        "%",
        flush=True,
    )
for k, v in rows.items():
    d, z = np.nanmean(v, axis=0)
    print(f"dist {k:45s} distance {100 * d:.1f} size {100 * z:.1f}", flush=True)
print(
    "dist scale error median %",
    round(100 * float(np.median(errors)), 1),
    "max",
    round(100 * max(errors), 1),
)
