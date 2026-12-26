"""E161c: put LoopMap's blurred edge pixels back on one of its own surfaces.

LoopMap finds thin bars but wraps them in a ramp of one to three pixels that hang between
the bar and the wall (E161b). No other network is asked. The surfaces in the window of a
ramp pixel i are split at their widest gap in log depth into a near and a far side, and
the pixel goes to the side whose pixels are on average most like it,

    max over sides S of  log mean_{j in S} a_ij  +  w m(d_S),
    a_ij = exp(-|I_i - I_j|^2 / (2 s_c^2) - |i - j|^2 / (2 s_r^2)),

taking the depth d_S of the j with the largest a_ij, never a mean of depths (after the
weighted mode of Min, Lu, Do, "Depth Video Enhancement Based on Weighted Mode Filtering",
TIP 2012, which sums: then a wall outvotes a bar before it by its number of pixels).

A pixel of which `COMPANY` neighbours share its depth lies on a surface: it may offer its
depth even inside a ramp, so that a bar two pixels wide has a say, and it never moves.
`strict` takes this from pixels that hang between two surfaces; it scored worse.

m is what the other views say: the mean over those that the point projects into of +1 if
a depth of the 3 x 3 pixels there agrees within `SLACK`, -1 if all nine lie behind it, 0
if it is hidden. On the bedroom every w > 0 took thin things away, so w = 0 is set.

A ramp is steep in log depth and bent in inverse depth. A plane, however tilted, has no
bend, since its inverse depth is linear in the pixel; what is no ramp stays bit for bit.

`uv run python -m experiments.scripts.e161c_self_snap <command> [scene ...]`, dev only:
`tune` on the bedroom, `run` stores the geometries of `SELF` and of its rival `RIVAL`,
`label` runs surface labels v0.2 and all scores, `ablate` leaves out one part at a time,
`table` prints the means. Files are E161's, under runs/e161_mda.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from multiprocessing import get_context

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import max_pool2d, pad

from experiments.scripts import e161b_fusion as b
from src.geometry import Geometry
from src.refinement.cameras import Cameras

SELF, RIVAL = "LoopMap self-snapped", f"{b.SNAP_DAV2} where views agree"
ORACLE = "the right side every time"
ROWS = ("LoopMap", "LoopMap, filtered", RIVAL, SELF)
SLACK, COMPANY = 0.02, 3  # share of depth that agrees; neighbours that make a surface
CHUNK = 1 << 17  # pixels decided at once


@dataclass(frozen=True)
class Snap:
    """The energy's settings."""

    tau: float = 0.05  # 3 x 3 log-depth range of a ramp, as in EB-ResDBA's snap
    bend: float = 0.025  # second difference of inverse depth over itself
    radius: int = 4  # pixels, half the window
    colour: float = 0.1  # s_c, of RGB in 0..1
    reach: float = 3.0  # s_r, pixels
    views: float = 0.0  # w
    strict: bool = False  # what hangs between two surfaces is none, see `hangs`
    passes: int = 2  # a second one lets go of ramps wider than the first could leave


def ramps(depth: Tensor, cfg: Snap) -> Tensor:
    """Pixels (V, H, W) where the depth is steep and, within 2 px, bent."""
    rho = 1 / depth
    across = pad((rho[:, :, 2:] + rho[:, :, :-2] - 2 * rho[:, :, 1:-1]).abs(), (1, 1))
    down = pad((rho[:, 2:] + rho[:, :-2] - 2 * rho[:, 1:-1]).abs(), (0, 0, 1, 1))
    bent = torch.maximum(across, down) > cfg.bend * rho
    return (b.log_range(depth.log()) > cfg.tau) & b.grown(bent, 2)


def on_surface(log: Tensor) -> Tensor:
    """Pixels (V, H, W) of which `COMPANY` neighbours have the same depth."""
    around = pad(log[:, None], (1, 1, 1, 1), value=torch.inf)[:, 0]
    height, width = log.shape[1:]
    count = torch.zeros_like(log)
    for v, u in product(range(3), range(3)):
        if (v, u) != (1, 1):
            count += (around[:, v : v + height, u : u + width] - log).abs() < SLACK
    return count >= COMPANY


def hangs(log: Tensor, ramp: Tensor, cfg: Snap) -> Tensor:
    """Ramp pixels (V, H, W) with a nearer and a farther surface off the ramp around."""
    size = 2 * cfg.radius + 1
    far = max_pool2d(log.where(~ramp, -torch.inf)[:, None], size, 1, cfg.radius)
    near = -max_pool2d((-log).where(~ramp, -torch.inf)[:, None], size, 1, cfg.radius)
    return ramp & (far[:, 0] - log > cfg.tau) & (log - near[:, 0] > cfg.tau)


def vote(points: Tensor, view: Tensor, depth: Tensor, rig: Cameras) -> Tensor:
    """Return m (C, N) of candidate points (C, N, 3), seen from the pixel's own `view` (N,)."""
    total, count = (torch.zeros_like(points[..., 0]) for _ in range(2))
    height, width = depth.shape[1:]
    steps = torch.arange(-1, 2, device=depth.device)
    for j in range(len(depth)):
        cam = points @ rig.world_to_cam[j, :3, :3].T + rig.world_to_cam[j, :3, 3]
        z = cam[..., 2]
        pixel = (cam @ rig.k[j, :2].T) / z.clamp_min(1e-6)[..., None]
        u, v = pixel.round().long().unbind(-1)
        inside = (z > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
        inside &= view != j
        rows = (v[..., None, None] + steps[:, None]).clamp(0, height - 1)
        cols = (u[..., None, None] + steps).clamp(0, width - 1)
        there = depth[j].view(-1)[rows * width + cols].flatten(-2)
        agree = ((z[..., None] - there).abs() < SLACK * there).any(-1)
        through = z < (1 - SLACK) * there.amin(-1)
        total += inside * (agree.to(z) - through.to(z))
        count += inside
    return total / count.clamp_min(1)


def offers(
    at: Tensor, log: Tensor, good: Tensor, image: Tensor, cfg: Snap
) -> tuple[Tensor, Tensor]:
    """Log depth and affinity (2, N) of the near and the far surface at pixels (N, 3).

    good: the pixels that lie on a surface. A side without any has affinity 0.
    """
    height, width = log.shape[1:]
    steps = torch.arange(-cfg.radius, cfg.radius + 1, device=log.device)
    dv, du = (s.reshape(-1) for s in torch.meshgrid(steps, steps, indexing="ij"))
    i, v, u = (a[:, None] for a in at.unbind(1))
    rows, cols = v + dv, u + du
    there = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)
    rows, cols = rows.clamp(0, height - 1), cols.clamp(0, width - 1)
    there &= good[i, rows, cols]
    tone = (image[i, rows, cols] - image[i, v, u]).square().sum(-1)
    cost = tone / (2 * cfg.colour**2) + (dv**2 + du**2) / (2 * cfg.reach**2)
    like = torch.exp(-cost) * there
    around = log[i, rows, cols].where(there, torch.inf)
    ordered = around.sort(1).values
    gaps = ordered.diff(dim=1).where(ordered[:, 1:].isfinite(), 0)
    widest, where = gaps.max(1, keepdim=True)
    border = ordered.gather(1, where).where(widest > cfg.tau, torch.inf)
    depths, total = [], []
    for side in (around <= border, around > border):
        best = (like * side + 1e-30 * (side & there)).argmax(1, keepdim=True)
        depths.append(around.gather(1, best)[:, 0])
        total.append((like * side).sum(1) / (side & there).sum(1).clamp_min(1))
    return torch.stack(depths), torch.stack(total)


@torch.no_grad()
def self_snap(
    depth: Tensor, rig: Cameras, images: Tensor, cfg: Snap, true: Tensor | None = None
) -> Tensor:
    """The depth (V, H, W) with its ramps on surfaces; images (V, H, W, 3) in [0, 1].

    true: a depth in the same scale; with it the side nearest to it wins, an oracle.
    """
    assert images.shape == (*depth.shape, 3), (images.shape, depth.shape)
    assert (depth > 0).all() and depth.isfinite().all(), "bad depth"
    rotation, centre = rig.rotation_centre()
    turned = rotation @ torch.linalg.inv(rig.k)
    for _ in range(cfg.passes):
        log, ramp = depth.log(), ramps(depth, cfg)
        firm = on_surface(log)
        if cfg.strict:
            firm &= ~hangs(log, ramp, cfg)
        out = depth.clone()
        for at in (ramp & ~firm).nonzero().split(CHUNK):
            view, v, u = at.unbind(1)
            sides, like = offers(at, log, ~ramp | firm, images, cfg)
            own = depth[view, v, u]
            some = like > 0
            candidates = sides.exp().where(some, own)
            pixel = torch.stack((u, v, torch.ones_like(u)), -1).to(depth)
            ray = (turned[view] @ pixel[..., None])[..., 0]
            points = centre[view] + candidates[..., None] * ray
            score = like.log()
            if cfg.views:
                score = score + cfg.views * vote(points, view, depth, rig)
            if true is not None:
                score = -(candidates / true[view, v, u]).log().abs()
            best = score.where(some, -torch.inf).argmax(0, keepdim=True)
            out[view, v, u] = candidates.gather(0, best)[0]
        depth = out
    assert (depth > 0).all() and depth.isfinite().all(), "bad snapped depth"
    return depth


# --- rooms ----------------------------------------------------------------------------


def inputs(scene: str) -> tuple[Geometry, Tensor, Cameras, Tensor]:
    """LoopMap's geometry, its depth and cameras, and the photographs, on the GPU."""
    given = b.x.geometry_of(scene, "LoopMap")
    rig = Cameras(*(a.float() for a in b.on_gpu(given)))
    images = torch.from_numpy(b.x.views_of(scene).images).cuda().float() / 255
    return given, torch.from_numpy(given.depth).cuda(), rig, images


def thin(true: np.ndarray) -> np.ndarray:
    """Pixels (V, H, W) of things under 7 px wide before something else.

    Those that a grey closing of the true depth fills by over a jump of `b.true_band`.
    """
    d = torch.from_numpy(true).double()[:, None]
    grown = max_pool2d(d, 7, 1, 3)
    closed = -max_pool2d(-grown, 7, 1, 3)
    step = torch.clamp_min(b.x.JUMP * d, 4 * b.x.e.FRONT)
    return ((d > 0) & (closed - d > step))[:, 0].numpy()


def own_scores(depth: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """In %: pixels whose depth is within 3 % of their own true one, no camera involved.

    One median scale per view; at the true edges, and on `thin` things alone.
    """
    known = true > 0
    ratio = np.where(known, true / depth, np.nan)
    scale = np.nanmedian(ratio, (1, 2), keepdims=True)
    right = np.abs(np.log(np.where(known, ratio / scale, 1.0))) < 0.03
    return {
        "edge right": 100 * float(right[b.true_band(true) & known].mean()),
        "thin right": 100 * float(right[thin(true)].mean()),
    }


def kept(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    """In %: thin things of the depth before, ramps aside, that are still where they were."""
    solid = on_surface(torch.from_numpy(before).log()).numpy()
    there = thin(before.astype(np.float64)) & solid
    return {
        "thin kept": 100 * float((np.abs(after / before - 1) < SLACK)[there].mean())
    }


def judged(scene: str, geometry: Geometry) -> dict[str, float]:
    """`b.tried`, `own_scores` and `kept` of one candidate."""
    before = b.x.geometry_of(scene, "LoopMap").depth
    gt = b.x.e.context(scene, "dev")["gt"].depth
    out = b.tried(scene, geometry) | kept(before, geometry.depth)
    return out | own_scores(geometry.depth.astype(np.float64), gt)


SHOWN = ("chamfer", "f2", "normal", "flying", "edge flying", "edge found", "between", "edge right", "thin right", "thin kept")  # fmt: skip


def scaled_truth(scene: str, depth: Tensor) -> Tensor:
    """The true depth in LoopMap's scale, one median per view; its holes keep LoopMap's."""
    true = torch.from_numpy(b.x.e.context(scene, "dev")["gt"].depth).to(depth)
    known = true > 0
    scale = torch.stack([
        (d[k] / t[k]).median() for d, t, k in zip(depth, true, known, strict=True)
    ])[:, None, None]  # fmt: skip
    return torch.where(known, true * scale, depth)


def compare(scenes: list[str], arms: dict[str, Snap]) -> None:
    """Print the geometry of LoopMap, every setting and the oracle, means over rooms."""
    names = ["LoopMap", *arms, ORACLE]
    with ProcessPoolExecutor(b.x.WORKERS, mp_context=get_context("spawn")) as pool:
        jobs = {}
        for scene in scenes:
            given, depth, rig, images = inputs(scene)
            for name in names:
                out = depth
                if name in arms:
                    out = self_snap(depth, rig, images, arms[name])
                elif name == ORACLE:
                    true = scaled_truth(scene, depth)
                    out = self_snap(depth, rig, images, Snap(), true)
                made = replace(given, depth=out.cpu().numpy())
                jobs[name, scene] = pool.submit(judged, scene, made)
        print("|", " | ".join(("", *SHOWN)), "|", flush=True)
        for name in names:
            got = [jobs[name, s].result() for s in scenes]
            cells = (f"{np.mean([r[k] for r in got]):.2f}" for k in SHOWN)
            print("|", name, "|", " | ".join(cells), "|", flush=True)


def run(scenes: list[str]) -> None:
    """Store `SELF` and `RIVAL`, and the seconds of the former."""
    for turn, scene in enumerate(scenes[:1] + scenes):
        given, depth, rig, images = inputs(scene)
        out, seconds, peak = b.x.e.t1.timed(
            lambda d=depth, r=rig, i=images: self_snap(d, r, i, Snap())
        )
        if not turn:  # the first room twice, so that no timing holds a warm-up
            continue
        row = {
            "seconds": seconds, "peak GB": peak,
            "changed": 100 * float((out != depth).float().mean()),
        }  # fmt: skip
        b.x.e.write(b.x.OUT / "seconds" / f"{scene}__{SELF}.json", row)
        replace(given, depth=out.cpu().numpy()).save(b.x.geometry_path(scene, SELF))
        snapped = torch.from_numpy(b.x.geometry_of(scene, b.SNAP_DAV2).depth).cuda()
        voted = b.vouched(snapped.double(), depth.double(), b.on_gpu(given))
        replace(given, depth=voted.float().cpu().numpy()).save(
            b.x.geometry_path(scene, RIVAL)
        )
        print(scene, {k: round(v, 3) for k, v in row.items()}, flush=True)


def table(scenes: list[str]) -> None:
    """Print the means of every row, and what `SELF` changes per room."""
    print(f"| {len(scenes)} rooms | {' | '.join(b.COLUMNS)} |")
    print("|---" * (len(b.COLUMNS) + 1) + "|")
    for row in ROWS:
        got = b.rows_of(row, scenes)
        cells = (
            f"{np.mean([r.get(k, np.nan) for r in got]):.{d}f}"
            for k, d in b.COLUMNS.items()
        )
        print(f"| {row} | {' | '.join(cells)} |")
    mine, base = b.rows_of(SELF, scenes), b.rows_of("LoopMap", scenes)
    for k in ("chamfer", "flying", "edge flying", "miou", "pq_th", "pq_agnostic", "pq_th surface"):  # fmt: skip
        gap = [m[k] - o[k] for m, o in zip(mine, base, strict=True)]
        print(k, "minus LoopMap:", np.round(gap, 3))


def main() -> None:
    """Run one command; without scenes, on the ScanNet++ dev rooms."""
    command, *rest = sys.argv[1:]
    scenes = rest or b.x.scenes_of("scannetpp")
    assert set(scenes) <= {*b.x.scenes_of("scannetpp"), b.BEDROOM}, "dev only"
    one = Snap()
    if command == "tune":
        compare([b.BEDROOM], {str(change): replace(one, **change) for change in SWEEP})
    elif command == "ablate":
        compare(scenes, {
            "as set": one, "no colour": replace(one, colour=1e3),
            "with views": replace(one, views=0.5), "one pass": replace(one, passes=1),
            "strict": replace(one, strict=True),
        })  # fmt: skip
    elif command == "label":
        b.x.label(scenes, [RIVAL, SELF])
        b.near(scenes, ROWS)
    else:
        {"run": run, "table": table}[command](scenes)


SWEEP = (
    {"passes": 1}, {"radius": 3}, {"radius": 5}, {"colour": 0.05}, {"colour": 0.2},
    {"reach": 1.5}, {"views": 0.25}, {"views": 2.0}, {"tau": 0.03}, {},
)  # fmt: skip


if __name__ == "__main__":
    main()
