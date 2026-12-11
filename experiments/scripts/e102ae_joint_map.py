"""E102ae: one Gauss-Newton loop over cameras and dense depth, in place of two stages.

With log-depth ``x = x0 + delta`` per pixel and poses ``T``, minimizes the one energy::

    E = sum_m rho(r_m^T L_m r_m) + sum_u rho(delta_u^2 / sigma_a^2)
      + 1 / (2 sigma_s^2) sum_(u,v) w_uv (delta_u - delta_v)^2

Each iteration linearizes the matches once, takes the camera step from the Schur
complement over the depths (smoothness left out, so the depth block is diagonal), then
the depth step given that camera step by conjugate gradients. For left perturbations
``exp(xi) T`` a match sees only the relative pose ``T_ji = T_j T_i^-1``, so its source
Jacobian is ``B_i = -B_j Ad(T_ji)``: one 6 x 6 block per directed pair holds the whole
camera part, and nothing loops over pairs.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import torch
from torch import Tensor

RESDBA = str(Path("data/third_party/resdba").resolve())
if RESDBA not in sys.path:
    sys.path.insert(0, RESDBA)

from resdba import ResDBAConfig
from resdba.cameras import Cameras, invert_se3, lift, se3_exp, skew
from resdba.dense_gn import Smoothness, pcg
from resdba.matches import Matches
from resdba.schur_ba import robust_cost, robust_weight

DOF = 6
STEPS = (1.0, 0.5, 0.25, 0.125)
CHUNK = 1 << 20
RIDGE = 1e-6


@dataclass(frozen=True, kw_only=True)
class JointConfig(ResDBAConfig):
    """ResDBA's settings and three more, all neutral at their defaults.

    `sigma_view` is the standard deviation of one log-scale per view that the anchor
    leaves free, `data_weight` multiplies the match cost, `sigma_pose` is the standard
    deviation of the given cameras' rotations (rad) and of their positions in units of
    the median depth.
    """

    sigma_view: float = 1e-9
    data_weight: float = 1.0
    sigma_pose: float = torch.inf


def adjoint(transform: Tensor) -> Tensor:
    """Adjoint (..., 6, 6) of rigid transforms for twists (rotation, translation)."""
    rotation, shift = transform[..., :3, :3], transform[..., :3, 3]
    top = torch.cat((rotation, torch.zeros_like(rotation)), -1)
    return torch.cat((top, torch.cat((skew(shift) @ rotation, rotation), -1)), -2)


def relatives(pose: Tensor) -> Tensor:
    """Rigid transforms (V * V, 4, 4) from view i's to view j's frame at i V + j."""
    return (pose[None] @ invert_se3(pose)[:, None]).flatten(0, 1)


@dataclass(frozen=True)
class Joint:
    """The matches and images of one scene as constants of the energy."""

    PER_MATCH: ClassVar = ("pair", "pixel", "ray", "focal", "target", "whitener")

    cfg: JointConfig
    pair: Tensor  # (M,) index into V * V directed pairs
    pixel: Tensor  # (M,) flat source pixel
    ray: Tensor  # (M, 3)
    focal: Tensor  # (M, 2) of the target view
    target: Tensor  # (M, 2) matched point, principal point removed
    whitener: Tensor  # (M, 3): u00, u01, u11 of U with U^T U = precision
    start: Tensor  # (V, H, W) log-depth
    smooth: Smoothness
    home: Tensor  # (V, 4, 4) given cameras
    trust: Tensor  # (6,) precision of their twists

    @classmethod
    def build(
        cls,
        images: Tensor,
        cameras: Cameras,
        depth: Tensor,
        matches: Matches,
        cfg: JointConfig,
    ) -> "Joint":
        """Precompute everything that does not change during the solve."""
        views, height, width = depth.shape
        k = cameras.k.float()
        ones = torch.ones(3, dtype=torch.double, device=depth.device)
        u, v = matches.uv_i.unbind(-1)
        p00, p01, p11 = matches.precision.float().unbind(-1)
        u00 = p00.sqrt()
        u01 = p01 / u00
        smooth = Smoothness.from_images(images, cfg.sigma_image, cfg.sigma_smooth)
        k_j = k[matches.view_j]
        return cls(
            cfg=cfg,
            pair=matches.view_i * views + matches.view_j,
            pixel=(matches.view_i * height + v) * width + u,
            ray=lift(k[matches.view_i], torch.ones_like(p00), matches.uv_i.float()),
            focal=k_j[:, [0, 1], [0, 1]],
            target=(matches.uv_j - k_j[:, :2, 2].double()).float(),
            whitener=torch.stack((u00, u01, (p11 - u01 * u01).sqrt()), -1),
            start=depth.float().log(),
            smooth=Smoothness(smooth.across.float(), smooth.down.float()),
            home=cameras.world_to_cam.double(),
            trust=torch.cat((ones, ones / depth.median().double() ** 2))
            / cfg.sigma_pose**2,
        )

    def chunks(self) -> list["Joint"]:
        """Split the matches into blocks that bound the memory of the Jacobians."""
        return [
            replace(
                self, **{n: getattr(self, n)[at : at + CHUNK] for n in self.PER_MATCH}
            )
            for at in range(0, len(self.pair), CHUNK)
        ]

    def error(self, relative: Tensor, depth: Tensor) -> tuple[Tensor, ...]:
        """Whitened residuals (M, C) and what they derive from, see `moved`."""
        seen, point, turned = self.moved(relative, depth)
        u00, u01, u11 = self.whitener.unbind(-1)
        root = torch.stack((u00, u01, torch.zeros_like(u00), u11), -1)
        root = root.reshape(-1, 2, 2)
        error = (root @ (seen - self.target)[..., None])[..., 0]
        return error, point, turned, root

    def moved(self, relative: Tensor, depth: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Pixels (M, 2) off the principal point, points and turned sources (M, 3)."""
        rigid = relative[self.pair]
        source = depth[self.pixel][:, None] * self.ray
        turned = (rigid[:, :3, :3] @ source[..., None])[..., 0]
        point = turned + rigid[:, :3, 3]
        seen = point[:, :2] / point[:, 2:].clamp_min(1e-3)
        return self.focal * seen, point, turned

    def drift(self, pose: Tensor) -> Tensor:
        """First-order twists (V, 6) from the given cameras to `pose`."""
        moved = pose @ invert_se3(self.home)
        odd = (moved - moved.mT) / 2
        return torch.stack(
            (odd[:, 2, 1], odd[:, 0, 2], odd[:, 1, 0], *moved[:, :3, 3].T), -1
        )

    def view_scale(self, delta: Tensor) -> tuple[Tensor, Tensor]:
        """The anchor's weights (V, H, W) and the view scales (V, 1, 1) that fit it."""
        cfg = self.cfg
        shift = delta.new_zeros(len(delta), 1, 1)
        for _ in range(5):
            gap = (delta - shift) / cfg.sigma_anchor
            weight = robust_weight(gap.square(), cfg.c_reproj) / cfg.sigma_anchor**2
            mass = weight.sum((1, 2), keepdim=True) + cfg.sigma_view**-2
            shift = (weight * delta).sum((1, 2), keepdim=True) / mass
        return weight, shift

    def energy(self, pose: Tensor, delta: Tensor) -> float:
        """Evaluate E."""
        c = self.cfg.c_reproj
        relative, depth = relatives(pose).float(), (self.start + delta).flatten().exp()
        shift = self.view_scale(delta)[1]
        gap = (delta - shift).double() / self.cfg.sigma_anchor
        total = robust_cost(gap.square(), c).sum()
        total = total + (shift.double() / self.cfg.sigma_view).square().sum() / 2
        total = total + self.smooth.energy(delta).double()
        total = total + (self.trust * self.drift(pose).square()).sum() / 2
        for part in self.chunks():
            squared = part.error(relative, depth)[0].square().sum(-1).double()
            total = total + self.cfg.data_weight * robust_cost(squared, c).sum()
        return float(total)

    def step(
        self, pose: Tensor, delta: Tensor, *, move: bool, cg: int, full: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Camera step (V, 6), zero for view 0 or without `move`, and depth step.

        With `full` the step solves the whole linear system; without, the camera step
        ignores the smoothness and overshoots.
        """
        cfg, (views, height, width) = self.cfg, self.start.shape
        relative, depth = relatives(pose), (self.start + delta).flatten().exp()
        anchor, scale = self.view_scale(delta)
        mass = anchor.sum((1, 2), keepdim=True) + cfg.sigma_view**-2
        gradient = (anchor * (delta - scale) + self.smooth.apply(delta)).flatten()
        hessian = anchor.flatten().clone()
        block = pose.new_zeros(views * views, DOF, DOF)
        slope = pose.new_zeros(views * views, DOF)
        couples = []
        for part in self.chunks():
            error, point, turned, spread = part.error(relative.float(), depth)
            root = robust_weight(error.square().sum(-1), cfg.c_reproj)
            root = (cfg.data_weight * root).sqrt()[:, None]
            inverse = 1 / point[:, 2].clamp_min(1e-3)
            zero = torch.zeros_like(inverse)
            x, y = (point[:, :2] * inverse[:, None]).unbind(-1)
            perspective = torch.stack(
                (inverse, zero, -x * inverse, zero, inverse, -y * inverse), -1
            ).reshape(-1, 2, 3)
            d_point = spread @ (part.focal[..., None] * perspective)
            d_point = d_point * root[..., None]
            error = error * root
            a = (d_point @ turned[..., None])[..., 0]
            gradient.index_add_(0, part.pixel, (a * error).sum(-1))
            hessian.index_add_(0, part.pixel, a.square().sum(-1))
            if move:
                # A row g of the point Jacobian turns into p x g.
                turn = torch.linalg.cross(point[:, None].expand_as(d_point), d_point)
                b = torch.cat((turn, d_point), -1)
                couples.append((b.mT @ a[..., None])[..., 0])
                block.index_add_(0, part.pair, (b.mT @ b).double())
                slope.index_add_(
                    0, part.pair, (b.mT @ error[..., None])[..., 0].double()
                )
        shift = pose.new_zeros(views, DOF)
        if move:
            couple = torch.cat(couples)
            shift, pull, system = self.cameras(
                relative, block, slope, couple, gradient, hessian, self.drift(pose)
            )
            if full:
                shift, change = self.whole(*system, gradient, hessian, cg)
                return shift, change.clamp(-cfg.step_max, cfg.step_max)
            gradient = gradient + pull
        gradient, hessian = (
            t.reshape(views, height, width) for t in (gradient, hessian)
        )
        diagonal = hessian + self.smooth.diagonal()
        depth_step = pcg(
            lambda z: (
                hessian * z
                + self.smooth.apply(z)
                - anchor * (anchor * z).sum((1, 2), keepdim=True) / mass
            ),
            -gradient,
            diagonal,
            cg,
            1e-3,
        )
        return shift, depth_step.clamp(-cfg.step_max, cfg.step_max)

    def cameras(
        self,
        relative: Tensor,
        block: Tensor,
        slope: Tensor,
        couple: Tensor,
        gradient: Tensor,
        hessian: Tensor,
        drift: Tensor,
    ) -> tuple[Tensor, Tensor, tuple]:
        """Solve the Schur complement; return camera steps, their pull on depth, blocks."""
        views, size = len(self.start), self.start[0].numel()
        turn = -adjoint(relative)
        grid = torch.arange(views, device=block.device)
        i, j = grid.repeat_interleave(views), grid.repeat(views)
        system = block.new_zeros(views * views, DOF, DOF)
        at_i = turn.mT @ block
        for rows, columns, value in (
            (i, i, at_i @ turn),
            (i, j, at_i),
            (j, i, at_i.mT),
            (j, j, block),
        ):
            system.index_add_(0, rows * views + columns, value)
        rhs = block.new_zeros(views, DOF)
        rhs.index_add_(0, i, (turn.mT @ slope[..., None])[..., 0])
        rhs.index_add_(0, j, slope)
        system = system.reshape(views, views, DOF, DOF).permute(0, 2, 1, 3)
        system = system.reshape(views * DOF, views * DOF)
        rhs = (rhs + self.trust * drift).flatten()
        system = system + torch.diag(self.trust.repeat(views))

        direct, force = system.clone(), rhs.clone()

        # Depths are eliminated one source view at a time; b_i is linear in b_j.
        view_i, view_j = self.pair // views, self.pair % views
        turn = turn.float().reshape(views, views, DOF, DOF)
        coupled = []
        for view in range(views):
            rows = (view_i == view).nonzero()[:, 0]
            local = self.pixel[rows] - view * size
            full = couple.new_zeros(size * views, DOF)
            full.index_add_(0, local * views + view_j[rows], couple[rows])
            full = full.reshape(size, views, DOF)
            full[:, view] = torch.einsum("pvd,vde->pe", full, turn[view])
            full = full.reshape(size, -1)
            span = slice(view * size, (view + 1) * size)
            scaled = full / hessian[span, None]
            system -= (full.T @ scaled).double()
            rhs -= (scaled.T @ gradient[span]).double()
            coupled.append(full)
        free = system[DOF:, DOF:]
        free = free + RIDGE * torch.diag(free.diagonal().clamp_min(1.0))
        solved = torch.linalg.solve(free, -rhs[DOF:])
        shift = torch.cat((solved.new_zeros(DOF), solved))
        pull = torch.cat([full @ shift.float() for full in coupled])
        return shift.reshape(views, DOF), pull, (direct, force, coupled, free)

    def whole(
        self,
        direct: Tensor,
        force: Tensor,
        coupled: list[Tensor],
        free: Tensor,
        gradient: Tensor,
        hessian: Tensor,
        cg: int,
    ) -> tuple[Tensor, Tensor]:
        """Solve one Gauss-Newton step, smoothness included, by preconditioned CG.

        Block-diagonal preconditioner: the camera Schur complement without smoothness
        and the depths' diagonal.
        """
        shape = self.start.shape
        size = shape[1] * shape[2]
        factor = torch.linalg.cholesky(free)
        diagonal = hessian + self.smooth.diagonal().flatten()

        def apply(x: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
            rows = z.split(size)
            pulled = sum((c.T @ r for c, r in zip(coupled, rows, strict=True)))
            pushed = torch.cat([c @ x.float() for c in coupled])
            top = direct @ x + pulled.double()
            top[:DOF] = 0
            stiff = self.smooth.apply(z.view(shape)).flatten()
            return top, hessian * z + stiff + pushed

        def ready(x: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
            out = torch.zeros_like(x)
            out[DOF:] = torch.cholesky_solve(x[DOF:, None], factor)[:, 0]
            return out, z / diagonal

        def dot(a: tuple, b: tuple) -> Tensor:
            return (a[0] * b[0]).sum() + (a[1].double() * b[1].double()).sum()

        x, z = torch.zeros_like(force), torch.zeros_like(gradient)
        left = (torch.cat((force.new_zeros(DOF), -force[DOF:])), -gradient)
        near = ready(*left)
        way, size_now = near, dot(left, near)
        stop = size_now * 1e-6
        for _ in range(cg):
            bent = apply(*way)
            step = size_now / dot(way, bent)
            x, z = x + step * way[0], z + step.float() * way[1]
            left = (left[0] - step * bent[0], left[1] - step.float() * bent[1])
            near = ready(*left)
            size_next = dot(left, near)
            if size_next < stop:
                break
            turn = size_next / size_now
            way = (near[0] + turn * way[0], near[1] + turn.float() * way[1])
            size_now = size_next
        return x.view(-1, DOF), z.view(shape)


def minimize(
    problem: Joint,
    pose: Tensor,
    delta: Tensor,
    iters: int,
    cg: int,
    *,
    move: bool,
    tol: float,
    full: bool = False,
    watch: Callable[[Tensor, Tensor], None] | None = None,
) -> tuple[Tensor, Tensor, list[float]]:
    """Descend E by Gauss-Newton steps, halved until they lower it.

    `watch` sees the poses and log-depth change after every step.
    """
    cfg = problem.cfg
    costs = [problem.energy(pose, delta)]
    for _ in range(iters):
        shift, change = problem.step(pose, delta, move=move, cg=cg, full=full)
        for scale in STEPS:
            trial = pose.clone()
            trial[1:] = se3_exp(scale * shift[1:]) @ pose[1:]
            moved = (delta + scale * change).clamp(-cfg.delta_max, cfg.delta_max)
            cost = problem.energy(trial, moved)
            if cost < costs[-1]:
                break
        else:
            break
        pose, delta = trial, moved
        costs.append(cost)
        if watch is not None:
            watch(pose, delta)
        if (costs[-2] - cost) / costs[-2] < tol:
            break
    return pose, delta, costs


@torch.no_grad()
def solve(
    images: Tensor,
    cameras: Cameras,
    depth: Tensor,
    matches: Matches,
    cfg: JointConfig,
    *,
    iters: int = 10,
    cg: int = 50,
    move: bool = True,
    tol: float = 1e-4,
    full: bool = False,
    watch: Callable[[Tensor, Tensor], None] | None = None,
) -> tuple[Cameras, Tensor, list[float]]:
    """Minimize E from `cameras` and `depth`; return both and E after every step."""
    problem = Joint.build(images, cameras, depth, matches, cfg)
    pose = cameras.world_to_cam.double()
    pose, delta, costs = minimize(
        problem,
        pose,
        torch.zeros_like(problem.start),
        iters,
        cg,
        move=move,
        tol=tol,
        full=full,
        watch=watch,
    )
    refined = (problem.start + delta).exp()
    assert refined.isfinite().all() and (refined > 0).all()
    return replace(cameras, world_to_cam=pose), refined, costs
