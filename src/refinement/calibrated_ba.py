"""ResDBA with anchors estimated from the matches by empirical Bayes (E158a, E158d).

ResDBA (github.com/peter-hofinger/resdba, v0.2) pulls every camera and depth map back to
the backbone's with one fixed strength. That strength suits a backbone whose cameras are
off; on one whose cameras are already better than the matches, the solve only copies the
matches' noise into them.

The matcher says how noisy it is: a precision L_m per match. At the backbone's geometry

    s_m = r_m^T L_m r_m,   r_m = pi(K_j T_j T_i^-1 (d_m K_i^-1 u_m)) - u'_m

is chi^2 with 2 degrees of freedom if the geometry is exact, with median 2 ln 2. What a
camera's median shows beyond that floor is the variance of its own error in whitened
pixels, a moment estimate as in empirical Bayes (Morris, JASA 1983):

    t_i^2 = max(0, median_{m touches i} s_m - 2 ln 2)
    lambda_i = lambda_max / (1 + g t_i^2),   i.e. sigma_i^2 = sigma_min^2 (1 + g t_i^2)

The median, because a camera meets about eight neighbours and one bad neighbour should
not loosen it. Nothing reads the ground truth or the backbone's name. The depth anchor
and the shared focal length follow the same rule.

Three refinements (E158d), each a switch; the first helps, the second hurts, the third
helps only if it is allowed to close. The first and the third are the default (LOG.md):

- `per_rig`: the variance is the backbone's, which its cameras share, so all poses take
  T^2 = median_i t_i^2. An excess of one camera among many without shows bad matches.
- `clean`: a depth anchor per knot u instead of per view. With the bilinear weight b_mu
  of match m, and the view's excess counted as one match more,

      e_u = (sum_m b_mu min(s_m, 27) + k0 + t_v^2) / (sum_m b_mu + 1)
      keep_u = exp(-(max(0, e_u - k0) / tau_bad)^2)
      1 / sigma^2 = keep / sigma_clean^2 + (1 - keep) / max(sigma_v, 0.04)^2,

  so depth that already explains its matches is held and the rest may move.
- `gate_snap`: a view with t_v^2 = 0 keeps its own depth edges; a `bad_share` under 1
  also asks that at most that share of its knots shows an excess.

lambda_max has to outweigh what the energy believes about a camera, and it sums about
10^5 matches as if they were independent (order 10^11 per pose parameter). At
1 / (3e-7)^2 a camera without excess stays where it is, as a variance estimated as 0
demands; at one whitened pixel of excess the prior is v0.2's.

The energy and its Gauss-Newton step are the release's, which must be importable
(`data/third_party/resdba_release` on the path); only its prior weights become per view.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from resdba.bundle import STEPS, BundleProblem, Knots, Samples, corrected
from resdba.cameras import Cameras, se3_exp
from resdba.config import ResDBAConfig
from resdba.edge_snap import snap_edges
from resdba.matches import Matches
from resdba.pipeline import match_views, one_camera
from resdba.priors import fit_to_depth, load_depth_anything, relative_inverse_depth
from resdba.reprojection import Observations
from torch import Tensor

from src.geometry import Geometry
from src.refinement import cameras as pinhole

FLOOR = 2 * math.log(2)  # median of chi^2 with 2 degrees of freedom
CAP = 27.0  # s_m counts no more than the solver's first cutoff
HALF = 0.5  # a knot with less keep is bad


@dataclass(frozen=True, kw_only=True)
class Anchors:
    """How the priors follow the excess; at t^2 = 1 depth and focal are v0.2's."""

    sigma_pose: float = 3e-7  # rad, and median depths, at no excess
    gain: float = 1e8
    floor: float = FLOOR
    tightest: float = 0.1  # focal and depth sigma at no excess, as a share of v0.2's
    loosens: float = 100.0  # their gain
    depth: bool = True  # calibrate the depth anchor too
    keep_edges: bool = False  # no edge snap in views with t^2 <= 1
    own_camera: bool = False  # start from K per view if it explains the matches better
    per_rig: bool = True  # one pose variance for all cameras
    clean: float = 0.0  # sigma_clean, log-depth; 0 anchors per view
    tau_bad: float = 2.0  # excess of a knot at which keep falls to 1 / e
    gate_snap: bool = True  # clean views keep their edges
    bad_share: float = 1.0  # of a view's knots, from which on it is not clean

    def __post_init__(self) -> None:
        """Reject settings outside their range."""
        assert self.sigma_pose > 0 and self.gain > 0 and self.floor >= 0, self
        assert 0 < self.tightest <= 1 and self.loosens > 0, self
        assert self.clean >= 0 and self.tau_bad > 0 and 0 <= self.bad_share <= 1, self


@dataclass(frozen=True)
class Calibrated:
    """Refined geometry with the excess t_i^2 that set each camera's prior."""

    depth: Tensor  # (V, H, W)
    k: Tensor  # (V, 3, 3), pixel centres at integers
    world_to_cam: Tensor  # (V, 4, 4), view 0 unchanged
    excess: Tensor  # (V,)
    bad: Tensor  # (V,), share of knots that show an excess
    snapped: Tensor  # (V,), whether the view took the prior's depth edges
    energy: tuple[float, ...]


class PerView:
    """A diagonal pose prior (V, 6) in the two places where the release reads (6,)."""

    def __init__(self, weight: Tensor) -> None:
        """Hold one weight per view and degree of freedom."""
        assert weight.ndim == 2 and weight.shape[1] == 6, weight.shape  # noqa: PLR2004 - se(3)
        self.weight = weight

    def __mul__(self, twist: Tensor) -> Tensor:
        """Weigh the twists (V, 6) of all views."""
        return self.weight * twist

    def repeat(self, views: int) -> Tensor:
        """Return the diagonal of the stacked prior, (6 V,)."""
        assert views == len(self.weight), (views, self.weight.shape)
        return self.weight.flatten()


def whitened(cameras: Cameras, depth: Tensor, matches: Matches) -> Tensor:
    """s_m (M,) of every match at a geometry; infinite behind the target camera."""
    u, v = matches.uv_i.unbind(-1)
    log_depth = depth.double()[matches.view_i, v, u].log()
    pose = cameras.world_to_cam.double()
    parts = []
    for rows, seen in Observations.build(cameras.k.double(), matches).chunks():
        residual, hidden = seen.residuals(pose, log_depth[rows])
        parts.append(seen.mahalanobis(residual).masked_fill(hidden, torch.inf))
    out = torch.cat(parts)
    assert out.shape == (len(matches),) and (out >= 0).all(), out.shape
    return out


def excess_variance(s: Tensor, matches: Matches, views: int, floor: float) -> Tensor:
    """t_i^2 (V,): the median s_m of a camera's matches beyond the floor.

    A camera without a match shows no error, so it gets 0 and stays where it is.
    """
    out = s.new_zeros(views)
    for view in range(views):
        mine = s[(matches.view_i == view) | (matches.view_j == view)]
        if len(mine):
            out[view] = (mine.median() - floor).clamp(0, 1e6)
    assert torch.isfinite(out).all() and (out >= 0).all(), out
    return out


def knot_keep(
    at: Samples, s: Tensor, excess: Tensor, shape: torch.Size, anchors: Anchors
) -> Tensor:
    """keep_u (V, K) in [0, 1]: 1 where a knot's matches show no excess."""
    total = (excess + anchors.floor)[:, None, None].expand(*shape, 1).clone()
    count = torch.ones_like(total)
    at.add_rows(total, s.clamp_max(CAP)[:, None])
    at.add_rows(count, torch.ones_like(s)[:, None])
    over = ((total / count)[..., 0] - anchors.floor).clamp_min(0)
    keep = torch.exp(-((over / anchors.tau_bad) ** 2))
    assert keep.shape == shape and torch.isfinite(keep).all(), keep.shape
    return keep


def with_priors(
    problem: BundleProblem, anchors: Anchors, excess: Tensor, keep: Tensor
) -> BundleProblem:
    """Give the release's problem each view's, or knot's, own prior weights."""
    cfg = problem.cfg
    shown = excess.median().expand_as(excess) if anchors.per_rig else excess
    pose = (anchors.sigma_pose / cfg.sigma_pose) ** -2 / (1 + anchors.gain * shown)
    problem.trust = PerView(problem.trust * pose[:, None])
    lens = anchors.tightest**-2 / (1 + anchors.loosens * excess.median())
    problem.lens_trust = problem.lens_trust * torch.stack(
        (lens, torch.ones_like(lens), torch.ones_like(lens))
    )
    if anchors.depth:
        wide = anchors.tightest * (1 + anchors.loosens * excess).sqrt()
        sigma = cfg.sigma_anchor * wide[problem.at_pixel.view]
        if anchors.clean:
            held = problem.at_pixel.read(keep).clamp(0, 1)
            loose = sigma.clamp_min(cfg.sigma_anchor)
            sigma = (held / anchors.clean**2 + (1 - held) / loose**2) ** -0.5
        problem.cfg = SimpleNamespace(**vars(cfg) | {"sigma_anchor": sigma})
    return problem


def descend(
    problem: BundleProblem, cfg: ResDBAConfig
) -> tuple[Tensor, Tensor, Tensor, tuple[float, ...]]:
    """Gauss-Newton as the release runs it: poses, log-depth knots, lens and energies.

    Each step is halved until it lowers E without pushing matches behind their camera;
    the matches' cutoff falls by 3 a step from c_start to c_reproj.
    """
    pose, x = problem.home.clone(), torch.zeros_like(problem.knots.at_knot)
    lens, cutoff = torch.zeros_like(problem.lens_trust), cfg.c_start
    first, behind = problem.energy(pose, x, lens, cutoff)
    energy, allowed = [first], max(cfg.behind_max, behind)
    for _ in range(cfg.gn_iters):
        shift, change, turn = problem.step(pose, x, lens, cutoff)
        shift, change = (t.clamp(-cfg.step_max, cfg.step_max) for t in (shift, change))
        last = energy[-1]
        for scale in STEPS:
            trial = pose.clone()
            trial[1:] = se3_exp(scale * shift[1:]) @ pose[1:]
            moved = (x + scale * change).clamp(-cfg.delta_max, cfg.delta_max)
            cost, behind = problem.energy(trial, moved, lens + scale * turn, cutoff)
            if cost < last and behind <= allowed:
                pose, x, lens = trial, moved, lens + scale * turn
                energy.append(cost)
                break
        if cutoff <= cfg.c_reproj:
            if (last - energy[-1]) / last < cfg.rel_tol:
                break
            continue
        cutoff = max(cutoff / 3, cfg.c_reproj)
        energy[-1] = problem.energy(pose, x, lens, cutoff)[0]
    return pose, x, lens, tuple(energy)


def refine(  # noqa: PLR0913, PLR0917 - the release's inputs plus the anchors
    images: Tensor,
    depth: Tensor,
    k: Tensor,
    world_to_cam: Tensor,
    matches: Matches,
    prior_depth: Tensor,
    anchors: Anchors,
    cfg: ResDBAConfig,
) -> Calibrated:
    """Refine V views as the release's `refine`, under priors calibrated per camera."""
    views, height, width = depth.shape
    assert images.shape == (views, height, width, 3), images.shape
    assert (depth > 0).all() and torch.isfinite(depth).all(), "depth must be positive"
    matches.check_bounds(views, height, width)
    given, prior = depth.double(), prior_depth.double()
    own = Cameras(k.double(), world_to_cam.double())
    s = whitened(own, given, matches)
    excess = excess_variance(s, matches, views, anchors.floor)
    start = Cameras(one_camera(own.k, height, width), own.world_to_cam)
    if anchors.own_camera and s.median() < whitened(start, given, matches).median():
        start = own
    knots = Knots.build(given.log(), cfg.grid, cfg.snap_tau)
    at = Samples(matches.view_i, *knots.weights(matches.view_i, *matches.uv_i.T))
    keep = knot_keep(at, s, excess, knots.at_knot.shape, anchors)
    bad = (keep < HALF).double().mean(1)
    snaps = excess > 1 if anchors.keep_edges else torch.ones_like(excess, dtype=bool)
    if anchors.gate_snap:
        snaps = (excess > 0) | (bad >= anchors.bad_share)

    def snapped(d: Tensor) -> Tensor:
        """Move depth edges onto the prior's in the views that need it."""
        if not snaps.any():
            return d
        sharp = snap_edges(d, prior, radius=cfg.snap_radius, tau=cfg.snap_tau)
        return torch.where(snaps[:, None, None], sharp, d)

    problem = BundleProblem(images, start, snapped(given), matches, cfg)
    problem = with_priors(problem, anchors, excess, keep)
    pose, x, lens, energy = descend(problem, cfg)
    refined = snapped((problem.knots.log_depth + problem.knots.expand(x)).exp())
    assert torch.isfinite(refined).all() and (refined > 0).all(), "bad refined depth"
    return Calibrated(
        refined.to(depth), corrected(problem.k, lens).to(k), pose.to(world_to_cam),
        excess, bad, snaps, energy,
    )  # fmt: skip


def refined_geometry(
    images: np.ndarray, depth: Tensor, rig: pinhole.Cameras
) -> Geometry:
    """Match (V, H, W, 3) uint8 views with RoMa v2 and refine their depth and cameras.

    Needs a GPU, and `data/third_party`'s `resdba_release` and `romav2/src` on the path.
    """
    from resdba.roma import load_roma  # noqa: PLC0415 - imports RoMa v2, tests have none

    cfg, device = ResDBAConfig(), torch.device("cuda")
    shown = torch.from_numpy(images).to(device).float() / 255
    given = depth.to(device).float()
    k, pose = (x.to(device).float() for x in rig)
    shared = Cameras(one_camera(k.double(), *given.shape[1:]), pose.double())
    matches = match_views(shown, given.double(), shared, cfg, load_roma())
    inverse = relative_inverse_depth(shown, load_depth_anything(device))
    prior = fit_to_depth(inverse, given.double())
    out = refine(shown, given, k, pose, matches, prior, Anchors(), cfg)
    k = out.k.double().cpu()
    k[:, :2, 2] += 0.5
    return Geometry(
        out.depth.cpu().numpy(), np.ones(given.shape, np.float32), k.numpy(),
        torch.linalg.inv(out.world_to_cam.double()).cpu().numpy(),
    )  # fmt: skip
