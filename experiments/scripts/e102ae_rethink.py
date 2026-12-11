"""E102ae: ablate ResDBA's order, edge snap and match budget on cached dev inputs.

`uv run python -m experiments.scripts.e102ae_rethink <part>`; every part prints the mean
Chamfer distance (cm) of Déjà View and LoopMap dev, per scene in brackets, and writes
`runs/e102ae_rethink/<part>.json`.
"""

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV, RUN_S_LM
from experiments.scripts.e102u_boil_snap import SceneCache, eval_cached, load_split
from experiments.scripts.e102x_verify_resdba import grid_matches_to_resdba
from src.analysis.scene_eval import schur_scene
from src.refinement.cameras import Cameras as RepoCameras

from resdba.cameras import Cameras  # isort: skip - on the path after e102ae_joint_map
from resdba.dense_gn import dense_gauss_newton  # isort: skip
from resdba.edge_snap import central_slopes, log_range, snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip
from resdba.schur_ba import sparse_bundle_adjust  # isort: skip

OUT = Path("runs/e102ae_rethink")
CFG = JointConfig()
CHUNK = 1 << 14
FIELDS = ("view_i", "view_j", "uv_i", "uv_j", "precision")


@dataclass(frozen=True)
class Case:
    """One scene of one backbone: inputs, cached matches and DepthPro's depth."""

    split: str
    cache: SceneCache
    images: Tensor  # (V, H, W, 3) in [0, 1]
    depth: Tensor  # (V, H, W)
    cameras: Cameras
    stored: Matches  # on the CPU: six scenes of matches do not fit beside a solve

    @property
    def matches(self) -> Matches:
        """The matches on the GPU."""
        return Matches(*(getattr(self.stored, f).cuda() for f in FIELDS))

    @property
    def prior(self) -> Tensor:
        """DepthPro's depth map."""
        return self.cache.prior

    def chamfer(self, cameras: Cameras, depth: Tensor) -> float:
        """Aligned Chamfer distance in cm."""
        rig = RepoCameras(cameras.k.float(), cameras.world_to_cam.float())
        cache = replace(self.cache, cams=rig, d0=depth.float())
        return float(eval_cached(depth.float(), cache)[0]["chamfer_cm"])


def load_cases() -> list[Case]:
    """Load the six dev cases."""
    device = torch.device("cuda")
    cases = []
    for split, run_dir in (("DV", RUN_S_DV), ("LM", RUN_S_LM)):
        config = open_run(run_dir)[0]["config"]
        for cache in load_split(run_dir, device):
            shared = schur_scene(config, cache.name, cache.inp)
            assert shared is not None
            scene = cache.inp.scene
            rig = RepoCameras.from_centres(scene.k, scene.rotation, scene.center)
            images = torch.from_numpy(cache.inp.views.images).to(device).float() / 255
            size = scene.depth.shape[1:]
            cases.append(
                Case(
                    split,
                    cache,
                    images,
                    scene.depth.to(device).float(),
                    Cameras(
                        scene.k.to(device).float(), rig.world_to_cam.to(device).float()
                    ),
                    grid_matches_to_resdba(shared.matches, *size, torch.device("cpu")),
                )
            )
    return cases


def donors(
    depth: Tensor,
    ramp: Tensor,
    cost: Callable[[int, Tensor, Tensor, Tensor], Tensor],
    radius: int = 7,
) -> Tensor:
    """Move each ramp pixel onto the plane of the clean donor of least `cost`.

    `cost(view, pixels, donor, plane)` scores (N, W) donors, `plane` being the inverse
    depth each donor's tangent plane has at the pixel.
    """
    width, height = depth.shape[2], depth.shape[1]
    rho = 1 / depth
    slope_u, slope_v = central_slopes(rho)
    offsets = torch.arange(-radius, radius + 1, device=depth.device)
    off_v, off_u = (
        t.flatten() for t in torch.meshgrid(offsets, offsets, indexing="ij")
    )
    out = depth.clone()
    for view in range(len(depth)):
        r, su, sv, hot = (t[view].flatten() for t in (rho, slope_u, slope_v, ramp))
        for pixels in hot.nonzero()[:, 0].split(CHUNK):
            v, u = pixels // width, pixels % width
            du = (u[:, None] + off_u).clamp(0, width - 1)
            dv = (v[:, None] + off_v).clamp(0, height - 1)
            donor = dv * width + du
            window = r[donor]
            low, high = window.amin(1, keepdim=True), window.amax(1, keepdim=True)
            plane = (
                r[donor] + su[donor] * (u[:, None] - du) + sv[donor] * (v[:, None] - dv)
            )
            plane = plane.maximum(low).minimum(high)
            score = cost(view, pixels, donor, plane).masked_fill(hot[donor], torch.inf)
            best = score.argmin(1, keepdim=True)
            found = score.gather(1, best)[:, 0].isfinite()
            out[view].view(-1)[pixels[found]] = 1 / plane.gather(1, best)[found, 0]
    return out


def ramp_of(depth: Tensor, tau: float = 0.05) -> Tensor:
    """Pixels whose 3 x 3 log-depth range exceeds `tau`."""
    return log_range(depth.log()) > tau


def view_support(cameras: Cameras, depth: Tensor, ramp: Tensor) -> Tensor:
    """Median log-depth other views' clean pixels give each pixel, NaN where none."""
    views, height, width = depth.shape
    v, u = torch.meshgrid(
        torch.arange(height, device=depth.device),
        torch.arange(width, device=depth.device),
        indexing="ij",
    )
    uv = torch.stack((u, v, torch.ones_like(u)), -1).float()
    pose, k = cameras.world_to_cam.float(), cameras.k.float()
    out = torch.full_like(depth, torch.nan)
    for i in range(views):
        stack = []
        for j in range(views):
            if i == j:
                continue
            world = (depth[j][..., None] * (uv @ torch.linalg.inv(k[j]).T))[~ramp[j]]
            world = (world - pose[j, :3, 3]) @ pose[j, :3, :3]
            local = world @ pose[i, :3, :3].T + pose[i, :3, 3]
            z = local[:, 2]
            pix = (local @ k[i].T)[:, :2] / z[:, None].clamp_min(1e-3)
            col, row = (pix + 0.5).floor().long().unbind(-1)
            ok = (z > 0.05) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
            buffer = torch.full((height * width,), torch.inf, device=depth.device)
            buffer.scatter_reduce_(0, (row * width + col)[ok], z[ok], "amin")
            stack.append(buffer)
        seen = torch.stack(stack)
        out[i] = (
            seen.masked_fill(seen.isinf(), torch.nan)
            .nanmedian(0)
            .values.view(height, width)
            .log()
        )
    return out


def colour_cost(images: Tensor, sigma: float) -> Callable:
    """Squared colour distance in units of the smoothness term's sigma."""

    def cost(view: int, pixels: Tensor, donor: Tensor, _: Tensor) -> Tensor:
        flat = images[view].reshape(-1, 3)
        return (flat[donor] - flat[pixels, None]).square().sum(-1) / (2 * sigma**2)

    return cost


def spread_cost(depth: Tensor) -> Callable:
    """Squared pixel distance to the donor, over a 4 px scale."""
    width = depth.shape[2]

    def cost(_: int, pixels: Tensor, donor: Tensor, __: Tensor) -> Tensor:
        du = donor % width - pixels[:, None] % width
        dv = donor // width - pixels[:, None] // width
        return (du.square() + dv.square()).float() / 32

    return cost


def map_cost(target: Tensor, sigma: float, cutoff: float = 3.0) -> Callable:
    """Cauchy cost of the candidate's log-depth against a (V, H, W) map, 0 at NaN."""

    def cost(view: int, pixels: Tensor, _: Tensor, plane: Tensor) -> Tensor:
        goal = target[view].flatten()[pixels, None]
        s = ((-plane.log() - goal) / sigma).square()
        return (cutoff**2 / 2 * torch.log1p(s / cutoff**2)).nan_to_num(0.0)

    return cost


def total(*costs: Callable) -> Callable:
    """Sum of donor costs."""
    return lambda *args: sum(c(*args) for c in costs)


def match_depth(case: Case, cameras: Cameras, depth: Tensor) -> Tensor:
    """Per-pixel log-depth the matches alone triangulate, spread over 2 x 2, else NaN."""
    free = replace(CFG, sigma_anchor=10.0, sigma_smooth=10.0, sigma_view=1e-9)
    _, solved, _ = solve(
        case.images, cameras, depth, case.matches, free, iters=4, cg=5, move=False
    )
    _, height, width = depth.shape
    m = case.matches
    seen = torch.zeros(depth.numel(), dtype=torch.bool, device=depth.device)
    seen[(m.view_i * height + m.uv_i[:, 1]) * width + m.uv_i[:, 0]] = True
    sparse = solved.log().masked_fill(~seen.view_as(depth), torch.nan)
    coarse = sparse[:, ::2, ::2]
    return F.interpolate(coarse[:, None], scale_factor=2, mode="nearest")[
        :, 0, :height, :width
    ]


def report(name: str, rows: list[tuple[str, float, float]], log: dict) -> None:
    """Print and store the mean per backbone; rows are (split, chamfer, seconds)."""
    text = []
    for split in ("DV", "LM"):
        cham = [r[1] for r in rows if r[0] == split]
        secs = [r[2] for r in rows if r[0] == split]
        text.append(
            f"{split} {np.mean(cham):.3f} ["
            + " ".join(f"{c:.2f}" for c in cham)
            + f"] {np.mean(secs):5.2f} s"
        )
    log[name] = rows
    print(f"{name:46s} | " + " | ".join(text), flush=True)


def timed(fn: Callable, *args: object, **kw: object) -> tuple:
    """Return fn's result and its seconds on the GPU."""
    torch.cuda.synchronize()
    begin = time.perf_counter()
    out = fn(*args, **kw)
    torch.cuda.synchronize()
    return out, time.perf_counter() - begin


def stage1(case: Case, cameras: Cameras, depth: Tensor) -> tuple[Cameras, Tensor]:
    """ResDBA's Stage 1: new poses, the depth unchanged."""
    out = sparse_bundle_adjust(cameras, depth, case.matches, CFG)
    return replace(cameras, world_to_cam=out.world_to_cam.float()), depth


def stage2(case: Case, cameras: Cameras, depth: Tensor) -> tuple[Cameras, Tensor]:
    """ResDBA's Stage 2."""
    out = dense_gauss_newton(case.images, cameras, depth, case.matches, CFG)
    return cameras, out.depth.float()


def stage3(case: Case, cameras: Cameras, depth: Tensor) -> tuple[Cameras, Tensor]:
    """ResDBA's Stage 3."""
    return cameras, snap_edges(
        depth, case.prior, radius=CFG.snap_radius, tau=CFG.snap_tau
    )


def joint(case: Case, cameras: Cameras, depth: Tensor) -> tuple[Cameras, Tensor]:
    """Solve cameras and depth together."""
    return solve(case.images, cameras, depth, case.matches, CFG)[:2]


STAGES = {"1": stage1, "2": stage2, "3": stage3, "J": joint}


def part_joint(cases: list[Case], log: dict) -> None:
    """H1: the joint loop against Stage 1 + 2."""
    for name, kw in {
        **({} if "fast" in sys.argv else {"stages 1+2": None}),
        "joint": {},
        "joint tol 1e-3": {"tol": 1e-3},
        "joint 4 iters, cg 20": {"iters": 4, "cg": 20},
        "joint, cameras fixed": {"move": False},
    }.items():
        rows = []
        for c in cases:
            if kw is None:
                out, seconds = timed(
                    lambda c=c: stage2(c, *stage1(c, c.cameras, c.depth))
                )
            else:
                out, seconds = timed(
                    solve, c.images, c.cameras, c.depth, c.matches, CFG, **kw
                )
            rows.append((c.split, c.chamfer(*out[:2]), seconds))
            if kw is not None:
                print(f"   {c.cache.name[:10]} E {[f'{e:.4g}' for e in out[2]]}")
        report(name, rows, log)


def part_order(cases: list[Case], log: dict) -> None:
    """H2: every stage order, sharing prefixes."""
    memo: dict = {}
    orders = [
        "12",
        "13",
        "123",
        "312",
        "132",
        "3123",
        "1323",
        "1232",
        "12323",
        "21",
        "213",
        "3",
        "J",
        "J3",
        "3J",
        "3J3",
        "J3J",
        "J3J3",
    ]
    for order in orders:
        rows = []
        for n, c in enumerate(cases):
            state, seconds = (c.cameras, c.depth), 0.0
            for end in range(1, len(order) + 1):
                key = (n, order[:end])
                if key not in memo:
                    memo[key] = timed(STAGES[order[end - 1]], c, *state)
                state, spent = memo[key]
                seconds += spent
            rows.append((c.split, c.chamfer(*state), seconds))
        report(f"order {order}", rows, log)


def part_snap(cases: list[Case], log: dict) -> None:
    """H3: what picks the side of an edge, on the joint solution."""
    solved = [joint(c, c.cameras, c.depth) for c in cases]
    sigma = CFG.sigma_image
    rules: dict[str, Callable] = {
        "no snap": lambda c, k, d: d,
        "DepthPro": lambda c, k, d: stage3(c, k, d)[1],
        "DepthPro side, own ramp": lambda c, k, d: donors(
            d, ramp_of(d), prior_cost(c.prior)
        ),
        "own depth": lambda c, k, d: donors(d, ramp_of(d), map_cost(d.log(), 0.05)),
        "nearest": lambda c, k, d: donors(d, ramp_of(d), spread_cost(d)),
        "colour": lambda c, k, d: donors(d, ramp_of(d), colour_cost(c.images, sigma)),
        "colour + nearest": lambda c, k, d: donors(
            d, ramp_of(d), total(colour_cost(c.images, sigma), spread_cost(d))
        ),
        "views": lambda c, k, d: donors(
            d,
            ramp_of(d),
            total(map_cost(view_support(k, d, ramp_of(d)), 0.02), spread_cost(d)),
        ),
        "matches": lambda c, k, d: donors(
            d, ramp_of(d), total(map_cost(match_depth(c, k, d), 0.02), spread_cost(d))
        ),
        "matches + colour": lambda c, k, d: donors(
            d,
            ramp_of(d),
            total(map_cost(match_depth(c, k, d), 0.02), colour_cost(c.images, sigma)),
        ),
        "views + colour": lambda c, k, d: donors(
            d,
            ramp_of(d),
            total(
                map_cost(view_support(k, d, ramp_of(d)), 0.02),
                colour_cost(c.images, sigma),
            ),
        ),
        "views + matches + colour": lambda c, k, d: donors(
            d,
            ramp_of(d),
            total(
                map_cost(view_support(k, d, ramp_of(d)), 0.02),
                map_cost(match_depth(c, k, d), 0.02),
                colour_cost(c.images, sigma),
            ),
        ),
    }
    for tau in (0.03, 0.05):
        rules[f"ramp {tau}, 1 px wider, colour"] = lambda c, k, d, t=tau: donors(
            d, widened(ramp_of(d, t)), colour_cost(c.images, sigma)
        )
    for name, rule in rules.items():
        rows = []
        for c, (cams, depth) in zip(cases, solved, strict=True):
            out, seconds = timed(rule, c, cams, depth)
            rows.append((c.split, c.chamfer(cams, out), seconds))
        report(name, rows, log)


def evidence_snap(
    case: Case,
    cameras: Cameras,
    depth: Tensor,
    tau: float = 0.05,
    sigma: float = 0.02,
    mask: str = "conflict",
    rounds: int = 1,
) -> Tensor:
    """Snap by matches and colour where depth is steep or the matches contradict it."""
    goal = match_depth(case, cameras, depth)
    rule = total(map_cost(goal, sigma), colour_cost(case.images, CFG.sigma_image))
    for _ in range(rounds):
        steep = ramp_of(depth, tau)
        conflict = ((goal - depth.log()).abs() > tau).nan_to_num(0.0).bool()
        ramp = {
            "conflict": steep | conflict,
            "near": steep | (conflict & widened(widened(steep))),
            "wide": steep | (widened(steep) & (goal - depth.log()).abs().gt(tau / 2)),
            "prior": steep | ramp_of(case.prior, tau),
            "steep": steep,
        }[mask]
        depth = donors(depth, ramp, rule)
    return depth


def part_mask(cases: list[Case], log: dict) -> None:
    """H3, second half: which pixels may move, given matches and colour as evidence."""
    solved = [joint(c, c.cameras, c.depth) for c in cases]
    for kw in (
        {"mask": "conflict"},
        {"mask": "near"},
        {"mask": "wide"},
        {"mask": "prior"},
        {"mask": "steep", "tau": 0.03},
        {"mask": "conflict", "tau": 0.03},
        {"mask": "steep", "rounds": 2},
        {"mask": "conflict", "rounds": 2},
        {"mask": "steep", "sigma": 0.04},
        {"mask": "steep", "sigma": 0.01},
    ):
        rows = []
        for c, (cams, depth) in zip(cases, solved, strict=True):
            out, seconds = timed(evidence_snap, c, cams, depth, **kw)
            rows.append((c.split, c.chamfer(cams, out), seconds))
        report(str(kw), rows, log)


def prior_cost(prior: Tensor) -> Callable:
    """Log-depth gap between pixel and donor in a monocular prior."""

    def cost(view: int, pixels: Tensor, donor: Tensor, _: Tensor) -> Tensor:
        flat = prior[view].flatten().log()
        return (flat[donor] - flat[pixels, None]).abs()

    return cost


def widened(mask: Tensor) -> Tensor:
    """Dilate a (V, H, W) mask by one pixel."""
    return F.max_pool2d(mask[:, None].float(), 3, 1, 1)[:, 0].bool()


def thinned(case: Case, neighbours: int, stride: int = 2) -> Matches:
    """Keep the pairs among every view's `neighbours` best-matched, at `stride`."""
    m, views = case.matches, len(case.depth)
    count = torch.zeros(views * views, device=m.view_i.device)
    count.index_add_(
        0, m.view_i * views + m.view_j, torch.ones(len(m.view_i), device=count.device)
    )
    count = count.view(views, views)
    best = torch.zeros_like(count, dtype=torch.bool)
    best.scatter_(1, (count + count.T).topk(neighbours, 1).indices, value=True)
    best = best | best.T
    keep = best[m.view_i, m.view_j] & (m.uv_i % stride == 0).all(-1)
    print(
        f"   {case.cache.name[:10]} {int(best.triu(1).sum())} pairs, {int(keep.sum())} matches"
    )
    return Matches(*(getattr(m, f)[keep] for f in FIELDS))


def part_budget(cases: list[Case], log: dict) -> None:
    """H4, cached part: fewer pairs or matches under the joint solver."""
    for neighbours, stride in (
        (19, 2),
        (8, 2),
        (6, 2),
        (4, 2),
        (3, 2),
        (2, 2),
        (19, 4),
        (19, 8),
        (4, 4),
    ):
        rows = []
        for c in cases:
            fewer = replace(c, stored=thinned(c, neighbours, stride))
            out, seconds = timed(joint, fewer, c.cameras, c.depth)
            rows.append((c.split, c.chamfer(*out), seconds))
        report(f"{neighbours} neighbours, stride {stride}", rows, log)


def part_terms(cases: list[Case], log: dict) -> None:
    """Every term and constant of the joint energy, one change at a time."""
    changes: dict[str, dict] = {
        "joint": {},
        "isotropic precision": {},
        "no robust cost": {"c_reproj": 1e3},
        "no anchor": {"sigma_anchor": 10.0},
        "no smoothness": {"sigma_smooth": 10.0},
        "uniform smoothness": {"sigma_image": 10.0},
        "anchor 0.02": {"sigma_anchor": 0.02},
        "anchor 0.08": {"sigma_anchor": 0.08},
        "smoothness 0.0025": {"sigma_smooth": 0.0025},
        "smoothness 0.01": {"sigma_smooth": 0.01},
        "matches x 1/4": {"data_weight": 0.25},
        "matches x 1/16": {"data_weight": 1 / 16},
        "matches x 4": {"data_weight": 4.0},
        "view scale free": {"sigma_view": 1.0},
        "view scale free, anchor 0.02": {"sigma_view": 1.0, "sigma_anchor": 0.02},
        "view scale free, anchor 0.01": {"sigma_view": 1.0, "sigma_anchor": 0.01},
    }
    for name, change in changes.items():
        rows = []
        for c in cases:
            m = c.matches
            if name == "isotropic precision":
                one = torch.tensor([1.0, 0.0, 1.0], device="cuda").to(m.precision)
                m = replace(m, precision=one.expand_as(m.precision).clone())
            out, seconds = timed(
                solve, c.images, c.cameras, c.depth, m, replace(CFG, **change)
            )
            rows.append((c.split, c.chamfer(*out[:2]), seconds))
        report(name, rows, log)


def part_fast(cases: list[Case], log: dict) -> None:
    """H4: one-pass RoMa matches at each size and number of neighbours."""
    for size in (320, 512, 640):
        for neighbours in (19, 8, 4):
            rows = []
            for c in cases:
                saved = torch.load(
                    OUT / "matches" / f"{c.split}_{c.cache.name}_{size}.pt"
                )
                m = Matches(**saved["matches"])
                both = saved["fractions"].maximum(saved["fractions"].T)
                both.fill_diagonal_(0)
                best = torch.zeros_like(both, dtype=torch.bool)
                best.scatter_(1, both.topk(neighbours, 1).indices, value=True)
                best |= best.T.clone()
                keep = best[m.view_i, m.view_j]
                fewer = Matches(*(getattr(m, f)[keep] for f in FIELDS))
                share = len(
                    {tuple(p) for p in saved["pairs"] if best[p[0], p[1]]}
                ) / len(saved["pairs"])
                out, seconds = timed(
                    joint, replace(c, stored=fewer), c.cameras, c.depth
                )
                rows.append(
                    (c.split, c.chamfer(*out), seconds + share * saved["seconds"])
                )
            report(f"RoMa {size} px, {neighbours} neighbours", rows, log)


PARTS = {
    "joint": part_joint,
    "order": part_order,
    "snap": part_snap,
    "budget": part_budget,
    "mask": part_mask,
    "terms": part_terms,
    "fast": part_fast,
}


def main() -> None:
    """Run the parts named on the command line."""
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    for part in [a for a in sys.argv[1:] if a in PARTS]:
        log: dict = {}
        with torch.no_grad():
            PARTS[part](cases, log)
        (OUT / f"{part}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
