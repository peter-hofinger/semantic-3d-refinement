"""E102ae: photometric bundle adjustment, the ablation of RoMa v2.

The joint energy of `e102ae_joint_map` with the match error replaced by the feature
difference of reprojected pixels, ``r = (F_j(pi(T_ji X_u)) - F_i(u)) / sigma``, over the
same view pairs and the pixels both see. F is colour, or colour standardized over a
7 x 7 window so that shading and exposure cancel, blurred coarse to fine. The image
gradient takes the place of the match precision's square root; anchor, smoothness, Schur
complement and Gauss-Newton stay (direct alignment as in Engel et al., DSO, 2018).

`uv run python -m experiments.scripts.e102ae_photometric check | sweep`
"""

import json
import sys
from dataclasses import dataclass, replace
from typing import ClassVar

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_joint_map import Joint, minimize
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102ae_rethink import (
    CFG,
    OUT,
    Case,
    joint,
    load_cases,
    report,
    timed,
)

from resdba.cameras import (  # isort: skip - on the path after the imports above
    Cameras,
    covisibility,
    invert_se3,
    lift,
    project,
    sample_bilinear,
    normalize_pixels,
    se3_exp,
)
from resdba.dense_gn import Smoothness


def blurred(maps: Tensor, sigma: float) -> Tensor:
    """Gaussian blur of (V, C, H, W)."""
    if sigma == 0:
        return maps
    reach = int(3 * sigma)
    x = torch.arange(-reach, reach + 1, device=maps.device).float()
    kernel = (-x.square() / (2 * sigma**2)).exp()
    kernel = (kernel / kernel.sum()).expand(maps.shape[1], 1, -1)
    for shape, pad in (
        ((1, -1), (reach, reach, 0, 0)),
        ((-1, 1), (0, 0, reach, reach)),
    ):
        weight = kernel.reshape(len(kernel), 1, *shape)
        maps = F.conv2d(F.pad(maps, pad, mode="replicate"), weight, groups=len(kernel))
    return maps


def features(images: Tensor, kind: str, sigma: float) -> Tensor:
    """(V, C, H, W) maps to compare: blurred colour, or that standardized locally."""
    maps = blurred(images.permute(0, 3, 1, 2), sigma)
    if kind == "colour":
        return maps
    mean = F.avg_pool2d(maps, 7, 1, 3, count_include_pad=False)
    power = F.avg_pool2d(maps.square(), 7, 1, 3, count_include_pad=False)
    spread = (power - mean.square()).clamp_min(0).mean(1, keepdim=True)
    return (maps - mean) / (spread + 0.02**2).sqrt()


@dataclass(frozen=True)
class Photo(Joint):
    """The joint energy with photometric residuals; `target` holds F_i(u) / sigma."""

    PER_MATCH: ClassVar = ("pair", "pixel", "ray", "focal", "target", "centre")
    centre: Tensor  # (M, 2) principal point of the target view
    maps: Tensor  # (V H W, 3 C): F, dF/du and dF/dv, over sigma

    @classmethod
    def build_photo(
        cls,
        images: Tensor,
        cameras: Cameras,
        depth: Tensor,
        pairs: list,
        kind: str,
        blur: float,
        sigma: float,
        stride: int = 2,
    ) -> "Photo":
        """Pair the pixels of view i that view j sees at consistent depth."""
        views, height, width = depth.shape
        k, pose = cameras.k.float(), cameras.world_to_cam.float()
        found = features(images, kind, blur) / sigma
        right = F.pad((found[..., 2:] - found[..., :-2]) / 2, (1, 1))
        down = F.pad((found[..., 2:, :] - found[..., :-2, :]) / 2, (0, 0, 1, 1))
        maps = torch.cat((found, right, down), 1).permute(0, 2, 3, 1)
        maps = maps.reshape(views * height * width, -1)
        v, u = torch.meshgrid(
            *(torch.arange(0, n, stride, device=depth.device) for n in (height, width)),
            indexing="ij",
        )
        uv = torch.stack((u, v), -1).reshape(-1, 2)
        flat = uv[:, 1] * width + uv[:, 0]
        rays = [
            lift(k_i, torch.ones(len(uv), device=k.device), uv.float()) for k_i in k
        ]
        parts = []
        relative = pose[None] @ invert_se3(pose)[:, None]
        for i, j in [p for a, b in pairs for p in ((a, b), (b, a))]:
            point = depth[i].flatten()[flat, None] * rays[i]
            point = point @ relative[i, j, :3, :3].T + relative[i, j, :3, 3]
            at = normalize_pixels(project(k[j], point), height, width)
            there = sample_bilinear(depth[j : j + 1], at)[0]
            gap = (point[:, 2].clamp_min(1e-3).log() - there.log()).abs()
            keep = (point[:, 2] > 0) & (at.abs() <= 1).all(-1) & (gap < CFG.covis_depth)
            n, pixel = int(keep.sum()), i * height * width + flat[keep]
            parts.append(
                (
                    torch.full((n,), i * views + j, device=k.device),
                    pixel,
                    rays[i][keep],
                    k[j, [0, 1], [0, 1]].expand(n, 2),
                    maps[pixel, : found.shape[1]],
                    k[j, :2, 2].expand(n, 2),
                )
            )
        smooth = Smoothness.from_images(images, CFG.sigma_image, CFG.sigma_smooth)
        fields = dict(
            zip(
                cls.PER_MATCH,
                (torch.cat(p) for p in zip(*parts, strict=True)),
                strict=True,
            )
        )
        return cls(
            cfg=CFG,
            whitener=depth.new_zeros(0),
            start=depth.log(),
            smooth=Smoothness(smooth.across.float(), smooth.down.float()),
            maps=maps,
            **fields,
        )

    def error(self, relative: Tensor, depth: Tensor) -> tuple[Tensor, ...]:
        """Residuals (M, C), points, turned sources and image Jacobians (M, C, 2)."""
        views, height, width = self.start.shape
        seen, point, turned = self.moved(relative, depth)
        u, v = (seen + self.centre).unbind(-1)
        u, v = u.clamp(0, width - 1.001), v.clamp(0, height - 1.001)
        col, row = u.floor().long(), v.floor().long()
        corner = (self.pair % views) * height * width + row * width + col
        a, b = (u - col)[:, None], (v - row)[:, None]
        sampled = (1 - b) * (
            (1 - a) * self.maps[corner] + a * self.maps[corner + 1]
        ) + b * (
            (1 - a) * self.maps[corner + width] + a * self.maps[corner + width + 1]
        )
        value, across, down = sampled.chunk(3, 1)
        return value - self.target, point, turned, torch.stack((across, down), -1)


@torch.no_grad()
def solve_photo(
    images: Tensor,
    cameras: Cameras,
    depth: Tensor,
    pairs: list,
    *,
    kind: str = "standardized",
    sigma: float = 0.5,
    blurs: tuple[float, ...] = (4, 2, 1, 0),
    iters: int = 5,
    move: bool = True,
) -> tuple[Cameras, Tensor, list[float]]:
    """Coarse-to-fine photometric solve, the anchor staying at the input depth."""
    pose, delta, costs = cameras.world_to_cam.double(), torch.zeros_like(depth), []
    for blur in blurs:
        problem = Photo.build_photo(images, cameras, depth, pairs, kind, blur, sigma)
        pose, delta, cost = minimize(
            problem, pose, delta, iters, 30, move=move, tol=1e-4
        )
        costs += cost
    return replace(cameras, world_to_cam=pose), (problem.start + delta).exp(), costs


def check() -> None:
    """Recover poses and depth of a rendered textured surface from a known corruption."""
    torch.manual_seed(0)
    views, height, width, cuda = 6, 190, 254, "cuda"
    k = torch.tensor([[220.0, 0, 126.5], [0, 220.0, 94.5], [0, 0, 1]], device=cuda)
    k = k.expand(views, 3, 3).clone()
    twist = torch.zeros(views, 6, device=cuda).double()
    twist[:, 3] = torch.linspace(0, 0.8, views)
    twist[:, 1] = torch.linspace(0, 0.15, views)
    twist[1::2, 4] = 0.15
    pose = se3_exp(twist)
    v, u = torch.meshgrid(
        *(torch.arange(n, device=cuda) for n in (height, width)), indexing="ij"
    )
    rays = lift(
        k[0], torch.ones(height, width, device=cuda), torch.stack((u, v), -1).float()
    )
    rays = rays.double()
    waves = torch.rand(24, 2, device=cuda).double() * 40 - 20
    phase, tint = (
        torch.rand(24, device=cuda).double() * 6,
        torch.rand(24, 3, device=cuda).double(),
    )
    images, depths = [], []
    for view in pose:
        turn, centre = view[:3, :3].T, -view[:3, :3].T @ view[:3, 3]
        world = rays @ turn.T
        t = torch.full((height, width), 3.0, device=cuda).double()
        for _ in range(200):
            p = centre + t[..., None] * world
            surface = (
                3 + 0.25 * torch.sin(2 * p[..., 0]) + 0.2 * torch.cos(3 * p[..., 1])
            )
            t = (surface - centre[2]) / world[..., 2]
        p = centre + t[..., None] * world
        wave = torch.sin(p[..., :2] @ waves.T + phase)
        images.append((0.5 + (wave @ tint) / 24).clamp(0, 1))
        depths.append(t)
    images, depths = torch.stack(images).float(), torch.stack(depths).float()
    noise = blurred(torch.randn(views, 1, height, width, device=cuda), 8)[:, 0]
    noisy = depths * (0.03 * noise / noise.std()).exp()
    shaken = pose.clone()
    shaken[1:] = (
        se3_exp(0.004 * torch.randn(views - 1, 6, device=cuda).double()) @ pose[1:]
    )
    pairs = [(i, j) for i in range(views) for j in range(i + 1, views)]

    def worst(guess: Tensor, depth: Tensor) -> str:
        turned = (guess[:, :3, :3] @ pose[:, :3, :3].mT).double()
        angle = ((turned.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1).acos()
        gap = (depth.double() / depths).log()
        gap = (gap - gap.median()).abs()
        return f"depth off by {100 * float(gap.median()):.2f} %, rotation {float(angle.mean()) * 57.3:.3f} deg"

    print("corrupted      ", worst(shaken, noisy))
    for kind, sigma in (
        ("colour", 0.05),
        ("colour", 0.005),
        ("standardized", 0.5),
        ("standardized", 0.05),
    ):
        cams, depth, costs = solve_photo(
            images,
            Cameras(k, shaken.float()),
            noisy,
            pairs,
            kind=kind,
            sigma=sigma,
            iters=15,
        )
        print(
            f"{kind} {sigma}",
            worst(cams.world_to_cam, depth),
            f"E {costs[0]:.3g} -> {costs[-1]:.3g}",
        )


def pairs_of(case: Case, neighbours: int = 8) -> list:
    """The case's view pairs by covisibility."""
    return ranked_pairs(
        covisibility(case.depth, case.cameras, CFG.covis_depth).cpu(), neighbours
    )


def sweep(cases: list[Case], log: dict) -> None:
    """Features, noise scale and start, against the matches."""
    variants = [
        {"kind": "colour", "sigma": s} for s in (0.005, 0.01, 0.02, 0.05, 0.1)
    ] + [{"kind": "standardized", "sigma": s} for s in (0.05, 0.1, 0.25, 0.5)]
    for kw in (
        *variants,
        {"kind": "standardized", "sigma": 0.1, "move": False},
        {"kind": "colour", "sigma": 0.02, "move": False},
    ):
        rows = []
        for c in cases:
            out, seconds = timed(
                solve_photo, c.images, c.cameras, c.depth, pairs_of(c), **kw
            )
            rows.append((c.split, c.chamfer(*out[:2]), seconds))
        report(f"photo {kw}", rows, log)
    for kw in (
        {"kind": "standardized", "sigma": 0.5},
        {"kind": "colour", "sigma": 0.05},
    ):
        rows = []
        for c in cases:
            cams, depth = joint(c, c.cameras, c.depth)
            out, seconds = timed(
                solve_photo, c.images, cams, depth, pairs_of(c), blurs=(1, 0), **kw
            )
            rows.append((c.split, c.chamfer(*out[:2]), seconds))
        report(f"matches, then photo {kw}", rows, log)


def looser(cases: list[Case], log: dict) -> None:
    """The sweep's best feature at the weights beyond its edge, alone and after matches."""
    for sigma in (1.0, 2.0, 4.0):
        for start in ("backbone", "matches"):
            rows = []
            for c in cases:
                cams, depth = (
                    (c.cameras, c.depth)
                    if start == "backbone"
                    else joint(c, c.cameras, c.depth)
                )
                blurs = (4, 2, 1, 0) if start == "backbone" else (1, 0)
                out, seconds = timed(
                    solve_photo,
                    c.images,
                    cams,
                    depth,
                    pairs_of(c),
                    sigma=sigma,
                    blurs=blurs,
                )
                rows.append((c.split, c.chamfer(*out[:2]), seconds))
            report(f"photo standardized {sigma} from {start}", rows, log)


def where(cases: list[Case], log: dict) -> None:
    """Mean robust photometric cost per pixel pair at the truth and at each estimate."""
    for kind, sigma in (("standardized", 0.5), ("colour", 0.05)):
        for c in cases[:3]:
            inputs = c.cache.inp
            k = torch.from_numpy(inputs.views.intrinsics).cuda().float()
            k[:, :2, 2] -= 0.5
            k[:, 2, :2] = 0
            pose = torch.linalg.inv(
                torch.from_numpy(inputs.views.cam_to_world).double()
            ).float()
            pose[:, 3] = torch.tensor([0.0, 0, 0, 1])
            truth = torch.from_numpy(inputs.gt.depth).cuda()
            states = {
                "truth": (
                    Cameras(k, pose.cuda()),
                    truth.masked_fill(truth <= 0, 100.0),
                ),
                "backbone": (c.cameras, c.depth),
                "matches": joint(c, c.cameras, c.depth),
            }
            pairs, row = pairs_of(c), {}
            states["photometric"] = solve_photo(
                c.images, c.cameras, c.depth, pairs, kind=kind, sigma=sigma
            )[:2]
            for name, (cams, depth) in states.items():
                problem = Photo.build_photo(
                    c.images, cams, depth.float(), pairs, kind, 1, sigma
                )
                delta = torch.zeros_like(problem.start)
                costs = problem.energy(cams.world_to_cam.double(), delta) / len(
                    problem.pair
                )
                row[name] = (round(costs, 4), len(problem.pair))
            log[f"{kind} {c.cache.name}"] = row
            print(kind, c.cache.name[:10], row, flush=True)


def main() -> None:
    """Run one part."""
    if sys.argv[1] == "check":
        check()
        return
    log: dict = {}
    with torch.no_grad():
        {"sweep": sweep, "looser": looser, "where": where}[sys.argv[1]](
            load_cases(), log
        )
    (OUT / f"photo_{sys.argv[1]}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
