"""E161: choose among MDA's depth hypotheses by other views and by neighbours, untrained.

MDA gives a pixel K = 4 depths and returns the mode of their mixture. Where that picks the
wrong side of an edge, or a depth between both, another hypothesis may be right. Each
candidate d_k (the four and the mode) gets

    s_k = log p(d_k) + w (m_k + c_k),

    m_k = mean over the views j that its point projects into of
          +1 if j's depth agrees within `SLACK`, -1 if j looks through it, 0 if it is hidden,
    c_k = the share of the 7 x 7 window, weighted by likeness of colour, whose depth agrees,

and the best one replaces the pixel's depth, `PASSES` times over, all pixels at once. No
depth is ever averaged. The cameras are LoopMap's, since MDA's own disagree by more than an
edge is wide and EB-ResDBA does not repair them at ScanNet++'s field of view; `views` drops c, `colour` drops m, `both` keeps them.

`uv run python -m experiments.scripts.e161_mda_select <tune|run>`: `tune` sweeps w on the
bedroom ai_006_007 only, `run` applies `WEIGHT` to the ScanNet++ dev rooms.
"""

import sys
from dataclasses import replace

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import unfold

from experiments.scripts import e161_mda as x
from src.panoptic_surface import pinholes
from src.refinement.cameras import Cameras, lift

SLACK, PASSES, SIDE, TONE = (
    0.02,
    3,
    7,
    0.1,
)  # share of depth; -; pixels; of colour in 0..1
WEIGHT = 3.0
SWEEP = 0.0, 1.0, 3.0, 10.0, 100.0
KINDS = {"views": (1.0, 0.0), "colour": (0.0, 1.0), "both": (1.0, 1.0)}
BEDROOM = "ai_006_007_cam_00"


def density(at: Tensor, depth: Tensor, conf: Tensor, logw: Tensor) -> Tensor:
    """MDA's log mixture density at depths (C, ...), components (K, ...), in log depth."""
    gap = torch.log(at[:, None] + 0.1) - torch.log(depth + 0.1)
    precision = conf / 0.2
    each = logw + 0.5 * torch.log(precision / (2 * torch.pi)) - 0.5 * precision * gap**2
    return each.logsumexp(1)


def seen(points: Tensor, view: int, depth: Tensor, rig: Cameras) -> Tensor:
    """What the other views say of points (C, H, W, 3) of `view`: the mean of +1, 0, -1."""
    total, count = (torch.zeros_like(points[..., 0]) for _ in range(2))
    height, width = depth.shape[1:]
    for j in range(len(depth)):
        if j == view:
            continue
        cam = points @ rig.world_to_cam[j, :3, :3].T + rig.world_to_cam[j, :3, 3]
        z = cam[..., 2]
        pixel = cam @ rig.k[j].T
        u, v = (pixel[..., :2] / z.clamp_min(1e-6)[..., None]).round().long().unbind(-1)
        inside = (z > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
        there = depth[j, v.clamp(0, height - 1), u.clamp(0, width - 1)]
        agree = (z - there).abs() < SLACK * there
        through = z < (1 - SLACK) * there
        total += inside * (agree.to(z) - through.to(z))
        count += inside
    return total / count.clamp_min(1)


def company(some: Tensor, depth: Tensor, image: Tensor) -> Tensor:
    """Share of the like-coloured window whose depth agrees with candidates (C, H, W)."""
    shape, pad = depth.shape, SIDE // 2
    around = unfold(depth[None, None], SIDE, padding=pad)[0]
    tones = unfold(image[None], SIDE, padding=pad)[0].view(3, SIDE**2, -1)
    weight = torch.exp(-(tones - image.flatten(1)[:, None]).square().sum(0) / TONE**2)
    weight = weight * (around > 0)
    weight[SIDE**2 // 2] = 0
    flat = some.flatten(1)[:, None]
    share = (weight * ((around - flat).abs() < SLACK * flat)).sum(1)
    return (share / weight.sum(0).clamp_min(1e-9)).view(len(some), *shape)


@torch.no_grad()
def selected(
    every: Tensor,
    logp: Tensor,
    rig: Cameras,
    images: Tensor,
    terms: tuple,
    weight: float,
) -> Tensor:
    """Depth (V, H, W) chosen among candidates (C, V, H, W), the first being the start.

    images: (V, 3, H, W) in [0, 1]; terms: the weights of the views and of the window.
    """
    assert every.shape == logp.shape, (every.shape, logp.shape)
    assert (every > 0).all(), "a depth is not positive"
    depth = every[0]
    for _ in range(PASSES):
        picks = []
        for i in range(len(depth)):
            score = logp[:, i].clone()
            if terms[0]:
                one = Cameras(*(a[i : i + 1].expand(len(every), -1, -1) for a in rig))
                score += weight * terms[0] * seen(lift(every[:, i], one), i, depth, rig)
            if terms[1]:
                score += weight * terms[1] * company(every[:, i], depth[i], images[i])
            picks.append(every[:, i].gather(0, score.argmax(0)[None])[0])
        depth = torch.stack(picks)
    return depth


def choose(scene: str, kind: str, weight: float) -> x.Geometry:
    """A room's depth by one kind of evidence, in LoopMap's cameras."""
    start, raw = x.geometry_of(scene, x.HOSTED), x.geometry_of(scene, x.MDA)
    scale = torch.from_numpy(np.median(start.depth / raw.depth, (1, 2))).cuda().float()
    with np.load(x.OUT / "mixture" / f"{scene}.npz") as f:
        depth, conf, logw = (
            torch.from_numpy(f[k]).cuda() for k in ("depth", "conf", "logw")
        )
    own = torch.cat((torch.from_numpy(raw.depth).cuda()[None], depth))
    logp = torch.stack([density(d[None], depth, conf, logw)[0] for d in own])
    rig = Cameras(*(a.cuda().float() for a in pinholes(start)[1]))
    images = torch.from_numpy(x.views_of(scene).images).cuda().permute(0, 3, 1, 2) / 255
    got = selected(own * scale[:, None, None], logp, rig, images, KINDS[kind], weight)
    return replace(start, depth=got.cpu().numpy())


def tune() -> None:
    """Print the bedroom's edge pixels in the air for every kind and weight."""
    gt = x.e.GroundTruth.load(x.e.folder_of(BEDROOM, "dev") / f"gt_{x.e.STEM}.npz")
    for kind in KINDS:
        got = [
            x.between(choose(BEDROOM, kind, w).depth.astype(np.float64), gt.depth)
            for w in SWEEP
        ]
        print(
            kind, {w: round(g["between"], 2) for w, g in zip(SWEEP, got, strict=True)}
        )


def run() -> None:
    """Store every kind's geometry of the bedroom and the ScanNet++ dev rooms."""
    for scene in (BEDROOM, *x.scenes_of("scannetpp")):
        for kind in KINDS:
            got, seconds, peak = x.e.t1.timed(
                lambda s=scene, k=kind: choose(s, k, WEIGHT)
            )
            got.save(x.geometry_path(scene, f"MDA by {kind}"))
            row = {"seconds": seconds, "peak GB": peak}
            x.e.write(x.OUT / "seconds" / f"{scene}__MDA by {kind}.json", row)
        print(scene, row, flush=True)


if __name__ == "__main__":
    {"tune": tune, "run": run}[sys.argv[1]]()
