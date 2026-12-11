"""E102af: measure the errors that ResDBA's energy assumes, against the ground truth.

Matches: the whitened error ``s = e^T L e`` of every match whose true target is visible
(chi-squared with 2 degrees of freedom if RoMa's precision were right), its correlation
across the image, and the correlation of the log-depth two views read off one pixel.
Backbone: the log-depth error after one similarity per scene, how much of it is one
scale per view, and its variogram ``E (eps_u - eps_v)^2`` by distance.

`uv run python -m experiments.scripts.e102af_calibrate`
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.evaluation.labeled import umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import lift, pixel_grid, project  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_calibrate.json")
LAGS = (2, 4, 8, 16, 32, 64, 128)
CUT = 3.0  # whitened errors are clipped here, so that outliers do not set correlations


def mad(x: Tensor) -> float:
    """Robust standard deviation about the median."""
    return 1.4826 * float((x - x.median()).abs().median())


def matches_of(folder: Path, name: str, views: Views, truth: Tensor) -> dict:
    """Error statistics of one scene's matches."""
    saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
    m = Matches(**{f: t.cuda() for f, t in saved.items()})
    count, height, width = truth.shape
    k = torch.from_numpy(views.intrinsics).cuda().double()
    k[:, :2, 2] -= 0.5
    to_world = torch.from_numpy(views.cam_to_world).cuda().double()
    to_cam = torch.linalg.inv(to_world)
    d = truth.double()
    stats: dict[str, list] = {}

    def note(key: str, value: Tensor) -> None:
        stats.setdefault(key, []).append(value.cpu())

    implied: dict[int, list] = {}
    codes = m.view_i * count + m.view_j
    for code in codes.unique().tolist():
        i, j = divmod(code, count)
        rows = (codes == code).nonzero()[:, 0]
        u, v = m.uv_i[rows].unbind(-1)
        z = d[i, v, u]
        ok = z > 0
        rows, u, v, z = rows[ok], u[ok], v[ok], z[ok]
        relative = to_cam[j] @ to_world[i]
        ray = lift(
            k[i].expand(len(z), 3, 3),
            torch.ones_like(z),
            torch.stack((u, v), -1).double(),
        )
        turned = (z[:, None] * ray) @ relative[:3, :3].T
        point = turned + relative[:3, 3]
        at = project(k[j], point)
        col, row = at.round().long().unbind(-1)
        ok = (
            (point[:, 2] > 0) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
        )
        there = torch.zeros_like(z)
        there[ok] = d[j, row[ok], col[ok]]
        seen = (
            ok
            & (there > 0)
            & ((there / point[:, 2].clamp_min(1e-3)).log().abs() < 0.02)
        )
        note("hidden", (~seen).double())
        rows, u, v = rows[seen], u[seen], v[seen]
        point, turned, at = point[seen], turned[seen], at[seen]
        if len(rows) < 1000:
            continue
        e = m.uv_j[rows].double() - at
        p00, p01, p11 = m.precision[rows].double().unbind(-1)
        s = p00 * e[:, 0] ** 2 + 2 * p01 * e[:, 0] * e[:, 1] + p11 * e[:, 1] ** 2
        note("pixels", e.norm(dim=-1))
        note("s", s)
        u00 = p00.sqrt()
        white = torch.stack(
            (
                u00 * e[:, 0] + p01 / u00 * e[:, 1],
                (p11 - p01**2 / p00).sqrt() * e[:, 1],
            ),
            -1,
        )
        white = white.clamp(-CUT, CUT)
        field = torch.full(
            (height, width, 2), torch.nan, dtype=torch.double, device="cuda"
        )
        field[v, u] = white
        power = white.square().sum(-1).mean()
        for lag in LAGS:
            both = (field[:, lag:] * field[:, :-lag]).sum(-1)
            note(f"lag {lag}", (both[both.isfinite()].mean() / power)[None])
        # The log-depth this match reads off its pixel, where a 1 % change moves it 0.2 px.
        zj = point[:, 2:]
        focal = k[j, [0, 1], [0, 1]]
        slope = focal * (turned[:, :2] - point[:, :2] / zj * turned[:, 2:]) / zj
        strong = slope.norm(dim=-1) > 20
        read = ((slope * e).sum(-1) / slope.square().sum(-1).clamp_min(1e-9)).clamp(
            -0.1, 0.1
        )
        implied.setdefault(i, []).append(
            torch.full(
                (height * width,), torch.nan, dtype=torch.double, device="cuda"
            ).index_put_(((v * width + u)[strong],), read[strong])
        )
    for reads in implied.values():
        stack = torch.stack(reads)
        for a in range(len(stack) - 1):
            both = stack[a].isfinite() & stack[a + 1].isfinite()
            if both.sum() > 1000:
                x, y = stack[a][both], stack[a + 1][both]
                note(
                    "pairs",
                    ((x * y).mean() / (x.square().mean() * y.square().mean()).sqrt())[
                        None
                    ],
                )
                note("read", x)
    joined = {key: torch.cat(value) for key, value in stats.items()}
    s, px = joined["s"], joined["pixels"]
    sample = torch.randperm(len(s))[:200000]
    return {
        "matches": len(codes),
        "hidden or wrong": float(joined["hidden"].mean()),
        "median px": float(px[sample].median()),
        "share over 3 px": float((px > 3).double().mean()),
        "median s (1.386)": float(s[sample].median()),
        "share s > 9 (0.011)": float((s > CUT**2).double().mean()),
        "correlation by lag": {
            lag: float(joined[f"lag {lag}"].nanmean()) for lag in LAGS
        },
        "correlation between pairs": float(joined["pairs"].nanmean()),
        "log-depth a match reads, std": mad(joined["read"][:1000000]),
    }


def backbone_of(folder: Path, name: str, views: Views, truth: Tensor) -> dict:
    """Error statistics of one backbone's log-depth."""
    depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
    valid = truth > 0
    _, height, width = truth.shape
    uv = pixel_grid(height, width, depth)
    k = torch.from_numpy(views.intrinsics).cuda().float()
    k[:, :2, 2] -= 0.5
    real, guess = [], []
    to_world = torch.from_numpy(views.cam_to_world).cuda()
    back = torch.linalg.inv(rig.world_to_cam.double()).float()
    for v in range(len(truth)):
        for out, d, kv, pose in (
            (real, truth, k, to_world),
            (guess, depth, rig.k, back),
        ):
            p = lift(kv[v].expand(height, width, 3, 3), d[v], uv)
            out.append((p @ pose[v, :3, :3].T + pose[v, :3, 3])[valid[v]])
    scale, _, _ = umeyama(
        torch.cat(guess).double().cpu().numpy(), torch.cat(real).double().cpu().numpy()
    )
    error = (
        (scale * depth / truth.clamp_min(1e-6))
        .log()
        .masked_fill(~valid, torch.nan)
        .clamp(-0.5, 0.5)
    )
    flat = error[valid]
    medians = error.flatten(1).nanmedian(1).values[:, None, None]
    centred = error - medians
    # An inverse-depth-affine error per view: eps linear in log-depth.
    log_d = depth.log().masked_fill(~valid, torch.nan)
    tilt = []
    for e, x in zip(centred, log_d, strict=True):
        ok = e.isfinite()
        a = torch.stack((torch.ones_like(x[ok]), x[ok] - x[ok].median()), -1)
        w = torch.ones(len(a), device="cuda")
        for _ in range(10):
            c = torch.linalg.lstsq(a * w[:, None], e[ok] * w).solution
            w = 1 / (1 + ((e[ok] - a @ c) / 0.02) ** 2).sqrt()
        tilt.append(e[ok] - a @ c)
    edge = truth.clamp_min(1e-6).log()
    variogram = {}
    for lag in LAGS:
        gap = centred[:, :, lag:] - centred[:, :, :-lag]
        flatness = (edge[:, :, lag:] - edge[:, :, :-lag]).abs() < 0.05 * max(1, lag / 8)
        gap = gap[gap.isfinite() & flatness]
        variogram[lag] = (1.4826 * float(gap.abs().median())) ** 2
    total, within, affine = mad(flat), mad(centred[valid]), mad(torch.cat(tilt))
    return {
        "std": total,
        "std of view scales": float(medians.std()),
        "std within a view": within,
        "std within, after affine": affine,
        "share one scale per view": 1 - within**2 / total**2,
        "root variogram by lag": {lag: value**0.5 for lag, value in variogram.items()},
    }


def main() -> None:
    """Measure every scene and print the mean per backbone."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            truth = torch.from_numpy(
                GroundTruth.load(folder / f"gt_{STEM}.npz").depth
            ).cuda()
            with torch.no_grad():
                rows.append(
                    {
                        "scene": scene,
                        "backbone": backbone_of(folder, name, views, truth),
                        "matches": matches_of(folder, name, views, truth),
                    }
                )
            torch.cuda.empty_cache()
        log[name] = rows
        for group in ("backbone", "matches"):
            for key, first in rows[0][group].items():
                if isinstance(first, dict):
                    text = {
                        k: round(float(np.median([r[group][key][k] for r in rows])), 4)
                        for k in first
                    }
                else:
                    values = [r[group][key] for r in rows]
                    text = f"median {np.median(values):.4f}, range {min(values):.4f} to {max(values):.4f}"
                print(f"{name:12s} {key:32s} {text}", flush=True)
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
