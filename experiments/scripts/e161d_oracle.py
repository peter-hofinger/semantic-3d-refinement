"""E161d, stage 0: the most that snapping a whole band around LoopMap's edges can give.

E161c moved ramp pixels only and nearly reached its oracle. Here every pixel within r of a
ramp may move, also those of an outline a pixel or two too fat. Its window of
(2 (r + `BEYOND`) + 1)^2 pixels is split at the widest gap in log depth into a near and a
far surface, each of which offers the depth of its closest pixel that lies on no ramp.
The truth then chooses, in LoopMap's scale (one median per view):

- *two*: the near or the far depth, whatever a two-label solver could find;
- *three*: those or the pixel's own depth;
- *any*: any such depth in the window, the ceiling of every local snap;
- *true*: the true depth itself inside the band, the ceiling of touching no more than it.

A pixel without two sides keeps its depth. The truth chooses by depth error, which need
not minimise flying points; `true` bounds what that could hide.

`uv run python -m experiments.scripts.e161d_oracle [scene ...]`, dev only.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch
from torch import Tensor

from experiments.scripts import e161c_self_snap as m

BEYOND = 2  # pixels the window reaches past the band, to find both sides of a ramp
KINDS = ("two", "three", "any", "true")
BY_DISTANCE = 1e3  # a colour scale so wide that only distance counts


def candidates(log: Tensor, at: Tensor, good: Tensor, radius: int) -> Tensor:
    """Log depths (K, N) of the good pixels around pixels (N, 3); inf where none."""
    steps = torch.arange(-radius, radius + 1, device=log.device)
    dv, du = (s.reshape(-1) for s in torch.meshgrid(steps, steps, indexing="ij"))
    i, v, u = (a[:, None] for a in at.unbind(1))
    rows, cols = v + dv, u + du
    height, width = log.shape[1:]
    there = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)
    rows, cols = rows.clamp(0, height - 1), cols.clamp(0, width - 1)
    there &= good[i, rows, cols]
    return log[i, rows, cols].where(there, torch.inf).T


@torch.no_grad()
def best(depth: Tensor, true: Tensor, reach: int, kind: str) -> tuple[Tensor, Tensor]:
    """The depth (V, H, W) with its band chosen by the truth, and the band."""
    assert kind in KINDS, kind
    assert depth.shape == true.shape, (depth.shape, true.shape)
    cfg = m.Snap(radius=reach + BEYOND, colour=BY_DISTANCE)
    log, want, ramp = depth.log(), true.log(), m.ramps(depth, cfg)
    band = m.b.grown(ramp, reach)
    if kind == "true":
        return true.where(band, depth), band
    out, blank = log.clone(), torch.zeros(*depth.shape, 3).to(depth)
    for at in band.nonzero().split(m.CHUNK // 2):
        view, v, u = at.unbind(1)
        own, goal = log[view, v, u][None], want[view, v, u]
        sides, like = m.offers(at, log, ~ramp, blank, cfg)
        both = (like > 0).all(0)
        if kind == "any":
            sides = candidates(log, at, ~ramp, cfg.radius)
        if kind != "two":
            sides = torch.cat((own, sides))
        pick = (sides - goal).abs().argmin(0, keepdim=True)
        out[view, v, u] = sides.gather(0, pick)[0].where(both, own[0])
    out = out.exp().where(out != log, depth)
    assert (out > 0).all() and out.isfinite().all(), "bad oracle depth"
    return out, band


def main() -> None:
    """Print the scores of every oracle, the bedroom first, then the dev means."""
    dev = m.b.x.scenes_of("scannetpp")
    scenes = sys.argv[1:] or [m.b.BEDROOM, *dev]
    assert set(scenes) <= {*dev, m.b.BEDROOM}, "dev only"
    names = ["LoopMap", "ramps only (E161c)"]
    names += [f"{kind}, r = {reach}" for reach in (3, 4) for kind in KINDS]
    with ProcessPoolExecutor(m.b.x.WORKERS, mp_context=get_context("spawn")) as pool:
        jobs, share = {}, {}
        for scene in scenes:
            given, depth, rig, images = m.inputs(scene)
            true = m.scaled_truth(scene, depth)
            made = [depth, m.self_snap(depth, rig, images, m.Snap(), true)]
            for reach in (3, 4):
                for kind in KINDS:
                    out, band = best(depth, true, reach, kind)
                    made.append(out)
                    share[reach, scene] = 100 * float(band.float().mean())
            for name, out in zip(names, made, strict=True):
                asked = replace(given, depth=out.cpu().numpy())
                jobs[name, scene] = pool.submit(m.judged, scene, asked)
        for group in ([m.b.BEDROOM], dev):
            rooms = [s for s in group if s in scenes]
            if not rooms:
                continue
            for reach in (3, 4):
                size = np.mean([share[reach, s] for s in rooms])
                print(f"band r = {reach}: {size:.1f} % of the pixels")
            print("|", " | ".join((f"{len(rooms)} rooms", *m.SHOWN)), "|")
            for name in names:
                got = [jobs[name, s].result() for s in rooms]
                cells = (f"{np.mean([r[k] for r in got]):.2f}" for k in m.SHOWN)
                print("|", name, "|", " | ".join(cells), "|", flush=True)


if __name__ == "__main__":
    main()
