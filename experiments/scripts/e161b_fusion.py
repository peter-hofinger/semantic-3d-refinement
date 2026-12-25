"""E161b: LoopMap's cameras and interiors with MDA's depth at edges, untrained.

LoopMap (depth L) blurs edges into ramps, and a bar thinner than its blur into nothing. MDA
(depth M, `e161_mda`) puts an edge pixel on one side but whole surfaces a little too near
or far. Three fusions keep LoopMap's cameras and every pixel:

- `SNAP_DAV2`: EB-ResDBA's edge snap (`resdba.edge_snap`) without the bundle adjustment. A
  ramp pixel moves onto the tangent plane of the clean LoopMap neighbour whose depth in the
  prior is most like its own; the prior is Depth Anything V2 Large, as shipped.
- `SNAP_MDA`: the same with M as the prior. Neither can restore a bar that L lost, since
  every donor is a pixel of L.
- `SPLICE`: in a band around the edges of L and M the depth is MDA's own, moved by a bias

      log D = log M + b,   b_s = (G_s * w (log L - log M) + e b_4s) / (G_s * w + e),

  with G_s a Gaussian and w = 1 outside the band except where the residual to b is over
  three medians (second round). Far from any interior, where G_s * w vanishes, the wider
  fit b_4s takes over, and behind the widest the view's median.
- `REFINED`: the splice, but a pixel goes back to L where the other views speak more for
  L: `e161_mda_select.seen` counts the views whose LoopMap depth agrees with a point and
  takes off those that look through it. MDA's own mode can hang between two surfaces.

`uv run python -m experiments.scripts.e161b_fusion <command> [scene ...]`, dev only:
`tune` sweeps the splice on the bedroom, `fuse` stores the geometries and seconds, `label`
runs surface labels v0.2 and all scores, `near` scores the band around true edges,
`ablate` puts the snaps before the vote of `REFINED`, `table` prints the means. Files are
E161's, under runs/e161_mda.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from multiprocessing import get_context

import numpy as np
import torch

from experiments.scripts import e161_mda as x  # isort: skip - puts resdba on the path
from resdba.config import ResDBAConfig
from resdba.edge_snap import log_range, snap_edges
from resdba.priors import fit_to_depth, load_depth_anything, relative_inverse_depth
from torch import Tensor
from torch.nn.functional import conv2d, max_pool2d

from experiments.scripts.e161_mda_select import seen
from src.evaluation.labeled import align_output, nearest
from src.geometry import Geometry
from src.refinement.cameras import Cameras, lift

BEDROOM = "ai_006_007_cam_00"
SNAP_DAV2, SNAP_MDA, SPLICE = "LoopMap snapped by DAV2", "LoopMap snapped by MDA", "LoopMap spliced with MDA"  # fmt: skip
REFINED = "LoopMap spliced where views agree"
ORACLE = "LoopMap with true edges"
FUSIONS = (SNAP_DAV2, SNAP_MDA, SPLICE, REFINED)
ROWS = ("LoopMap", "LoopMap, filtered", *FUSIONS)
OUTLIER, TINY = 3.0, 1e-3  # medians; weight of the coarser fit
COARSER = 16, 4, 1  # widths of G over sigma, coarse to fine
REACH = 2  # pixels a true edge grows by: its 3 x 3 window reaches one, so 3 px in all
CLOSE = 0.02  # m, a true point is found
SNAP = ResDBAConfig()


@dataclass(frozen=True)
class Splice:
    """The splice's settings."""

    tau: float = SNAP.snap_tau  # 3 x 3 log-depth range of an edge, the snap's
    grow: int = 1  # pixels the band reaches beyond an edge
    sigma: float = 2.0  # pixels of G
    nearest: bool = False  # the component nearest to L in place of the mode


def grown(mask: Tensor, by: int) -> Tensor:
    """A mask (V, H, W) dilated by a square of half-width `by`."""
    return max_pool2d(mask[:, None].float(), 2 * by + 1, 1, by)[:, 0] > 0


def blurred(maps: Tensor, sigma: float) -> Tensor:
    """Gaussian sum of (V, H, W), nothing beyond the image; the kernel sums to one."""
    half = int(3 * sigma)
    line = torch.arange(-half, half + 1, device=maps.device, dtype=maps.dtype)
    kernel = torch.exp(-0.5 * (line / sigma) ** 2)
    kernel = kernel / kernel.sum()
    rows = conv2d(maps[:, None], kernel[None, None, None], padding=(0, half))
    return conv2d(rows, kernel[None, None, :, None], padding=(half, 0))[:, 0]


def bias(gap: Tensor, inside: Tensor, sigma: float) -> Tensor:
    """The smooth b (V, H, W) of log-depth gaps, fitted on the pixels `inside`."""

    def middle(maps: Tensor) -> Tensor:
        """Each view's median inside, or everywhere if it has no such pixel."""
        rows = [m[i] if i.any() else m for m, i in zip(maps, inside, strict=True)]
        return torch.stack([r.median() for r in rows])[:, None, None]

    def fitted(weight: Tensor) -> Tensor:
        """From the view's median through ever finer blurs."""
        fit = middle(gap)
        for wide in COARSER:
            total = blurred(weight, wide * sigma)
            fit = (blurred(weight * gap, wide * sigma) + TINY * fit) / (total + TINY)
        return fit

    error = (gap - fitted(inside.to(gap))).abs()
    return fitted((inside & (error <= OUTLIER * middle(error))).to(gap))


def splice(
    depth: Tensor, mode: Tensor, every: Tensor, cfg: Splice
) -> tuple[Tensor, Tensor]:
    """The fused depth (V, H, W) and its band; every: MDA's components (K, V, H, W)."""
    assert depth.shape == mode.shape == every.shape[1:], (depth.shape, every.shape)
    assert (depth > 0).all() and (mode > 0).all() and (every > 0).all(), "bad depth"
    log_l, log_m = depth.log(), mode.log()
    edge = (log_range(log_l) > cfg.tau) | (log_range(log_m) > cfg.tau)
    band = grown(edge, cfg.grow)
    b = bias(log_l - log_m, ~band, cfg.sigma)
    pick = log_m
    if cfg.nearest:
        logs = every.log()
        pick = logs.gather(0, (logs + b - log_l).abs().argmin(0)[None])[0]
    out = torch.where(band, (pick + b).exp(), depth)
    assert torch.isfinite(out).all() and (out > 0).all(), "bad fused depth"
    return out, band


def vouched(fused: Tensor, depth: Tensor, rig: Cameras) -> Tensor:
    """The fused depth (V, H, W) where the other views back it as much as `depth`'s."""
    assert fused.shape == depth.shape, (fused.shape, depth.shape)
    out = []
    for i, both in enumerate(torch.stack((fused, depth), 1)):
        one = Cameras(*(a[i : i + 1].expand(2, -1, -1) for a in rig))
        said = seen(lift(both, one), i, depth, rig)
        out.append(torch.where(said[0] >= said[1], both[0], both[1]))
    return torch.stack(out)


def on_gpu(given: Geometry) -> Cameras:
    """A geometry's cameras in double precision on the GPU."""
    return Cameras(*(a.cuda().double() for a in x.pinholes(given)[1]))


def inputs(scene: str) -> tuple[Geometry, Tensor, Tensor, Tensor]:
    """LoopMap's geometry, its depth, MDA's mode and MDA's components on the GPU."""
    given = x.geometry_of(scene, "LoopMap")
    with np.load(x.OUT / "mixture" / f"{scene}.npz") as f:
        every = torch.from_numpy(f["depth"]).cuda().double()
    mode = torch.from_numpy(x.geometry_of(scene, x.MDA).depth).cuda().double()
    return given, torch.from_numpy(given.depth).cuda().double(), mode, every


def dav2(scene: str, depth: Tensor) -> Tensor:
    """Depth Anything V2 fitted to LoopMap's depth, as EB-ResDBA prepares it."""
    images = torch.from_numpy(x.views_of(scene).images).cuda().float() / 255
    net = load_depth_anything(torch.device("cuda"))
    return fit_to_depth(relative_inverse_depth(images, net), depth)


def fuse(scenes: list[str]) -> None:
    """Store the fusions and what each costs on top of both backbones."""
    for turn, scene in enumerate(scenes[:1] + scenes):
        given, depth, mode, every = inputs(scene)
        rig = on_gpu(given)
        prior, forward, _ = x.e.t1.timed(lambda s=scene, d=depth: dav2(s, d))

        def snapped(p: Tensor, d: Tensor = depth) -> Tensor:
            return snap_edges(d, p, radius=SNAP.snap_radius, tau=SNAP.snap_tau)

        for arm, run in (
            (SNAP_DAV2, lambda p=prior: snapped(p)),
            (SNAP_MDA, lambda m=mode: snapped(m)),
            (SPLICE, lambda d=depth, m=mode, k=every: splice(d, m, k, Splice())[0]),
            (REFINED, lambda d=depth, m=mode, k=every, r=rig: vouched(
                splice(d, m, k, Splice())[0], d, r)),
        ):  # fmt: skip
            out, seconds, _ = x.e.t1.timed(run)
            if not turn:  # the first room twice, so that no timing holds a warm-up
                continue
            row = {
                "seconds": seconds, "prior seconds": forward if arm == SNAP_DAV2 else 0.0,
                "changed": 100 * float((out != depth).float().mean()),
            }  # fmt: skip
            replace(given, depth=out.float().cpu().numpy()).save(
                x.geometry_path(scene, arm)
            )
            x.e.write(x.OUT / "seconds" / f"{scene}__{arm}.json", row)
            print(scene, arm, {k: round(v, 3) for k, v in row.items()}, flush=True)


# --- the band around true edges -------------------------------------------------------


def true_band(true: np.ndarray) -> np.ndarray:
    """Pixels (V, H, W) within 3 px of a jump of the true depth; its holes are ignored.

    A jump is a 3 x 3 window whose depths span over `JUMP` of the least and 4 `FRONT`.
    """
    d = torch.from_numpy(true).double()[:, None]
    high = max_pool2d(d, 3, 1, 1)[:, 0]
    low = -max_pool2d(-d.where(d > 0, torch.inf), 3, 1, 1)[:, 0]
    jump = high - low > torch.clamp_min(x.JUMP * low, 4 * x.e.FRONT)
    return grown(jump, REACH).numpy()


def near_scores(
    ctx: dict, points: np.ndarray, keep: np.ndarray, *, everywhere: bool = False
) -> dict:
    """In %: points of the band that fly, and true points of it with one within 2 cm.

    The Sim(3) is that of the full cloud. everywhere: also the share of the band.
    """
    truth, gt = ctx["sc"].cloud, ctx["gt"].depth
    at = align_output(truth, points)[0]
    band, kept = true_band(gt)[truth.pixels], keep[truth.pixels]
    found = nearest(at[kept], truth.points[band])[0] < CLOSE
    out = {
        "edge flying": 100 * x.e.flying(at[band & kept], ctx["views"], gt),
        "edge found": 100 * float(found.mean()),
    }
    return out | ({"band": 100 * float(band.mean())} if everywhere else {})


def near(scenes: list[str], rows: tuple[str, ...] = ROWS) -> None:
    """Store the band's scores of every row that has none."""
    for scene, row in product(scenes, rows):
        arm = row.removesuffix(", filtered")
        if (x.OUT / "near" / row / f"{scene}.json").is_file():
            continue
        with np.load(x.OUT / "clouds" / f"{scene}__{arm}" / "cloud.npz") as f:
            points, keep = f["points"], f["keep"]
        shown = keep if arm != row else np.ones_like(keep)
        got = near_scores(x.e.context(scene, "dev"), points, shown, everywhere=True)
        depth = x.geometry_of(scene, arm).depth.astype(np.float64)
        gt = x.e.GroundTruth.load(x.e.folder_of(scene, "dev") / f"gt_{x.e.STEM}.npz")
        if arm == row:
            got["between"] = x.between(depth, gt.depth)["between"]
        x.e.write(x.OUT / "near" / row / f"{scene}.json", got)
        print(scene, row, {k: round(v, 2) for k, v in got.items()}, flush=True)


def oracle(scene: str, depth: Tensor) -> Tensor:
    """The splice with the true depth as M: what perfect edges give in LoopMap's cameras.

    A hole of the truth keeps LoopMap's depth.
    """
    gt = x.e.GroundTruth.load(x.e.folder_of(scene, "dev") / f"gt_{x.e.STEM}.npz")
    true = torch.from_numpy(gt.depth).to(depth)
    known = true > 0
    scale = torch.stack([
        (d[k] / t[k]).median() for d, t, k in zip(depth, true, known, strict=True)
    ])[:, None, None]  # fmt: skip
    true = torch.where(known, true * scale, depth)
    return splice(depth, true, true[None], Splice())[0]


def tried(scene: str, geometry: Geometry) -> dict[str, float]:
    """Geometry scores of one candidate, everywhere and at the true edges."""
    torch.set_num_threads(3)
    ctx = x.e.context(scene, "dev")
    points = lift(*x.pinholes(geometry)).numpy()
    full = np.ones(points.shape[:3], bool)
    got = x.e.cloud_scores(ctx, points, x.grid_normals(points), full)
    got |= near_scores(ctx, points, full)
    return got | x.between(geometry.depth.astype(np.float64), ctx["gt"].depth)


def tune(scene: str) -> None:
    """Print the splice's sweep on one room, against LoopMap, its two snaps, the oracle."""
    given, depth, mode, every = inputs(scene)
    arms = {"LoopMap": depth, ORACLE: oracle(scene, depth)}
    for name, prior in ((SNAP_DAV2, dav2(scene, depth)), (SNAP_MDA, mode)):
        arms[name] = snap_edges(
            depth, prior, radius=SNAP.snap_radius, tau=SNAP.snap_tau
        )
    tries = [
        Splice(grow=g, sigma=r) for g, r in ((1, 2.0), (1, 4.0), (1, 8.0), (2, 2.0))
    ]
    for cfg in (*tries, replace(Splice(), nearest=True)):
        arms[str(cfg)] = splice(depth, mode, every, cfg)[0]
    with ProcessPoolExecutor(x.WORKERS, mp_context=get_context("spawn")) as pool:
        jobs = {
            n: pool.submit(tried, scene, replace(given, depth=d.float().cpu().numpy()))
            for n, d in arms.items()
        }
        for name, job in jobs.items():
            row = {k: round(v, 2) for k, v in job.result().items()}
            print(name, row, flush=True)


def ablate(scenes: list[str]) -> None:
    """Print geometry when the vote of `REFINED` judges the two snaps in MDA's place."""
    with ProcessPoolExecutor(x.WORKERS, mp_context=get_context("spawn")) as pool:
        jobs = {}
        for scene, arm in product(scenes, (SNAP_DAV2, SNAP_MDA)):
            given, other = (x.geometry_of(scene, a) for a in ("LoopMap", arm))
            depth, fused = (
                torch.from_numpy(g.depth).cuda().double() for g in (given, other)
            )
            out = vouched(fused, depth, on_gpu(given)).float().cpu().numpy()
            jobs[scene, arm] = pool.submit(tried, scene, replace(given, depth=out))
        rows = {at: job.result() for at, job in jobs.items()}
    for arm in (SNAP_DAV2, SNAP_MDA):
        got = [rows[s, arm] for s in scenes]
        mean = {k: round(float(np.mean([r[k] for r in got])), 2) for k in got[0]}
        print(f"{arm}, where views agree, {len(scenes)} rooms:", mean)


COLUMNS = {
    "chamfer": 2, "f2": 1, "normal": 1, "flying": 2, "edge flying": 1, "edge found": 1,
    "between": 1, "miou": 3, "pq": 3, "pq_th": 3, "pq_agnostic": 3, "floor right": 3,
    "pq_th surface": 3, "kept": 1,
}  # fmt: skip


def rows_of(row: str, scenes: list[str]) -> list[dict]:
    """Every score of a row, one dict per room."""
    paths = [(x.score_path(row, s), x.OUT / "near" / row / f"{s}.json") for s in scenes]
    return [json.loads(a.read_text()) | json.loads(b.read_text()) for a, b in paths]


def table(scenes: list[str]) -> None:
    """Print the means of every row, and per room what a fusion changes."""
    print(f"| {len(scenes)} rooms | {' | '.join(COLUMNS)} |")
    print("|---" * (len(COLUMNS) + 1) + "|")
    base = rows_of("LoopMap", scenes)
    for row in ROWS:
        got = rows_of(row, scenes)
        cells = [
            f"{np.mean([r.get(k, np.nan) for r in got]):.{d}f}"
            for k, d in COLUMNS.items()
        ]
        print(f"| {row} | {' | '.join(cells)} |")
    for row, k in product(FUSIONS, ("chamfer", "flying", "edge flying", "pq_th", "pq_agnostic")):  # fmt: skip
        gap = [a[k] - b[k] for a, b in zip(rows_of(row, scenes), base, strict=True)]
        print(row, k, "minus LoopMap:", np.round(gap, 3))


def main() -> None:
    """Run one command; without scenes, on the ScanNet++ dev rooms."""
    command, *rest = sys.argv[1:]
    scenes = rest or x.scenes_of("scannetpp")
    assert set(scenes) <= {*x.scenes_of("scannetpp"), BEDROOM}, "dev only"
    if command == "tune":
        tune(BEDROOM)
    elif command == "label":
        x.label(scenes, list(FUSIONS))
    else:
        {"fuse": fuse, "near": near, "ablate": ablate, "table": table}[command](scenes)


if __name__ == "__main__":
    main()
