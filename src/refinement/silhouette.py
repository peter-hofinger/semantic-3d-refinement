"""Multi-view silhouette consistency of a feed-forward point cloud (E102n).

Every point is an isotropic Gaussian (Kerbl et al. 2023) that may only move along its
source ray, p_i = o_s + (d_i + d_i delta_i) r_i, with radius gamma d_i / f. Rendered
front to back with an (M + 1)-channel colour, channel 0 the background,

  P_v(u) = sum_k T_k alpha_k c_k + T_end e_0,

each view must reproduce its instance masks Y_v: points inconsistent with them in other
views move onto the surface or fade (visual hull, Laurentini 1994). The loss is
(1 / C) sum_v omega_v [CE + mean_m (1 - SoftDice_m)] + lambda_d mean delta_i^2, with
omega_v = clip(median L / L_v, 0.1, 1).

Before any gradient, instance ids are made consistent: points vote with the labels of
the views that see them (z-buffer test), the vote is projected back, SAM 3's masks are
matched to it (Hungarian), and a 3D instance no mask covers is excluded from that view.

This module needs torch, numpy and scipy only: it also runs in gsplat's own
environment, `data/third_party/gsplat` (gsplat 1.5.3, Apache-2.0), loaded by path.
Cameras are world to camera, pixel centres at integers, depth is the camera's z.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

NONE = -1  # a pixel with no instance id
TINY = 1e-6  # floor of depths, probabilities and Dice denominators


class Settings(NamedTuple):
    """Hyperparameters; `configs/silhouette.yaml` says what each one is."""

    stride: int
    depth_tolerance: float
    iou_match: float
    iou_dropped: float
    candidates: int
    vote_floor: float
    gamma: float
    eps2d: float
    rasterize_mode: str
    opacity_start: float
    pose_steps: int
    joint_steps: int
    lr_pose: float
    lr_opacity: float
    lr_depth: float
    lr_logit: float
    joint_pose_factor: float
    anchor_weight: float
    view_batch: int
    keep_above: float


def grid(height: int, width: int, like: Tensor) -> Tensor:
    """Return the homogeneous pixel indices (H, W, 3)."""
    v = torch.arange(height, dtype=like.dtype, device=like.device)
    u = torch.arange(width, dtype=like.dtype, device=like.device)
    u, v = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([u, v, torch.ones_like(u)], -1)


def camera_points(depth: Tensor, k: Tensor) -> Tensor:
    """Return camera-frame points (V, H, W, 3) of z-depth maps."""
    rays = torch.einsum(
        "vab,hwb->vhwa", torch.linalg.inv(k), grid(*depth.shape[1:], depth)
    )
    return rays * depth[..., None]


def to_world(points: Tensor, view: Tensor, poses: Tensor) -> Tensor:
    """Move camera points (N, 3) of views (N,) into the world."""
    rotation, shift = poses[view, :3, :3], poses[view, :3, 3]
    return torch.einsum("nba,nb->na", rotation, points - shift)


def landing(
    world: Tensor, pose: Tensor, k: Tensor, size: tuple[int, int]
) -> tuple[Tensor, Tensor, Tensor]:
    """Return per point the flat pixel it falls in, its z and whether it is inside."""
    height, width = size
    cam = world @ pose[:3, :3].T + pose[:3, 3]
    z = cam[:, 2]
    image = cam @ k.T
    u = (image[:, 0] / image[:, 2].clamp_min(TINY)).round().long()
    v = (image[:, 1] / image[:, 2].clamp_min(TINY)).round().long()
    inside = (z > TINY) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return torch.where(inside, v * width + u, 0), z, inside


def z_buffer(pixel: Tensor, z: Tensor, inside: Tensor, size: int) -> Tensor:
    """Return the nearest z per pixel, inf where nothing falls."""
    out = torch.full((size,), torch.inf, dtype=z.dtype, device=z.device)
    return out.scatter_reduce(0, pixel[inside], z[inside], "amin")


def vote(
    world: Tensor,
    labels: Tensor,
    poses: Tensor,
    k: Tensor,
    cfg: Settings,
) -> tuple[Tensor, Tensor]:
    """Return per point its candidate ids and votes (N, K), most voted first.

    A view votes for a point only if the point lies within `depth_tolerance` of the
    nearest point of its pixel. Ids are those of `labels` (V, H, W), NONE included;
    unused slots hold NONE with zero votes. A point no view sees keeps no vote.
    """
    views, height, width = labels.shape
    bins = int(labels.max()) + 2  # NONE becomes 0
    keys = []
    for v in range(views):
        pixel, z, inside = landing(world, poses[v], k[v], (height, width))
        near = z_buffer(pixel, z, inside, height * width)
        seen = (inside & (z <= near[pixel] * (1 + cfg.depth_tolerance))).nonzero()[:, 0]
        keys.append(seen * bins + labels[v].flatten()[pixel[seen]] + 1)
    keys, counts = torch.cat(keys).unique(return_counts=True)
    point, label = keys // bins, keys % bins - 1
    # per point, its labels by descending count
    order = torch.argsort(point * (views + 1) + (views - counts), stable=True)
    point, label, counts = point[order], label[order], counts[order]
    size = torch.bincount(point, minlength=len(world))
    rank = (
        torch.arange(len(point), device=point.device) - (size.cumsum(0) - size)[point]
    )
    keep = rank < cfg.candidates
    ids = torch.full((len(world), cfg.candidates), NONE, device=world.device)
    votes = torch.zeros((len(world), cfg.candidates), device=world.device)
    ids[point[keep], rank[keep]] = label[keep]
    votes[point[keep], rank[keep]] = counts[keep].float()
    return ids, votes


def projected_labels(
    world: Tensor, ids: Tensor, pose: Tensor, k: Tensor, size: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """Return the id of the nearest point per pixel (H W,) and where one landed."""
    pixel, z, inside = landing(world, pose, k, size)
    near = z_buffer(pixel, z, inside, size[0] * size[1])
    front = inside & (z <= near[pixel])
    out = torch.full((size[0] * size[1],), NONE, device=world.device)
    out[pixel[front]] = ids[front]
    covered = torch.zeros_like(out, dtype=torch.bool)
    covered[pixel[front]] = True
    return out, covered


def reconcile(
    seen: np.ndarray, covered: np.ndarray, mask: np.ndarray, cfg: Settings
) -> tuple[np.ndarray, np.ndarray]:
    """Match one view's masks to the projected 3D ids: its labels and validity.

    `seen` is the 3D consensus id per pixel (where `covered`), `mask` SAM 3's ids. A
    mask matched with IoU >= `iou_match` takes the 3D id; an unmatched one keeps its id
    if the 3D consensus has it and is otherwise invalid. A 3D instance whose IoU with
    every mask is below `iou_dropped` was missed here: its footprint is invalid.
    """
    assert seen.shape == covered.shape == mask.shape, seen.shape
    solid = np.unique(seen[covered & (seen != NONE)])
    found = np.unique(mask[mask != NONE])
    labels, valid = mask.copy(), np.ones(mask.shape, dtype=bool)
    if not len(solid):
        return labels, valid & (mask == NONE)
    a = np.where(covered & (seen != NONE), np.searchsorted(solid, seen), len(solid))
    b = np.where(mask != NONE, np.searchsorted(found, mask), len(found))
    joint = np.bincount(
        (a * (len(found) + 1) + b)[covered],
        minlength=(len(solid) + 1) * (len(found) + 1),
    ).reshape(len(solid) + 1, len(found) + 1)
    area_a = joint[:-1].sum(1)
    area_b = joint[:, :-1].sum(0)
    inter = joint[:-1, :-1]
    iou = inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1)
    unmatched = np.ones(len(found), dtype=bool)
    if len(found):
        rows, cols = linear_sum_assignment(iou, maximize=True)
        for row, col in zip(rows, cols, strict=True):
            if iou[row, col] >= cfg.iou_match:
                labels[mask == found[col]] = solid[row]
                unmatched[col] = False
    orphan = found[unmatched & ~np.isin(found, solid)]
    valid[np.isin(mask, orphan)] = False
    best = iou.max(1) if len(found) else np.zeros(len(solid))
    dropped = solid[best < cfg.iou_dropped]
    valid[covered & np.isin(seen, dropped)] = False
    return labels, valid


def twist(xi: Tensor) -> Tensor:
    """Return exp(xi^) (V, 4, 4) of twists (V, 6), rotation part first."""
    x, y, z = xi[:, 0], xi[:, 1], xi[:, 2]
    o = torch.zeros_like(x)
    hat = torch.stack(
        [o, -z, y, xi[:, 3], z, o, -x, xi[:, 4], -y, x, o, xi[:, 5], o, o, o, o], -1
    )
    return torch.linalg.matrix_exp(hat.reshape(-1, 4, 4))


class Splats(NamedTuple):
    """The fixed parts of N Gaussians and what their colours may be."""

    local: Tensor  # (N, 3) points in their source camera at delta = 0
    source: Tensor  # (N,) source view
    radius: Tensor  # (N,)
    ids: Tensor  # (N, K) candidate instance ids, NONE in unused slots
    background: Tensor  # (N,) consensus background: colour e_0 for good


class State(NamedTuple):
    """The unknowns."""

    xi: Tensor  # (V, 6) pose twists; view 0's is held at zero
    opacity: Tensor  # (N,) logits
    delta: Tensor  # (N,) relative move along the ray
    logits: Tensor  # (N, K)


def poses_of(state: State, start: Tensor) -> Tensor:
    """Return T' = exp(xi^) T with the first view fixed."""
    free = torch.ones_like(state.xi)
    free[0] = 0
    return twist(state.xi * free) @ start


def centres(splats: Splats, state: State, poses: Tensor) -> Tensor:
    """Return the world positions p_i(delta_i), riding with their source camera."""
    local = splats.local * (1 + state.delta)[:, None]
    return to_world(local, splats.source, poses)


def probabilities(splats: Splats, state: State) -> Tensor:
    """Return each candidate's share (N, K): zero for background and unused slots."""
    usable = splats.ids != NONE
    logits = torch.where(usable, state.logits, -torch.inf)
    foreground = ~splats.background & usable.any(1)
    logits = torch.where(foreground[:, None], logits, 0.0)
    return logits.softmax(1) * (foreground[:, None] & usable)


def colours(splats: Splats, share: Tensor, channels: list[Tensor], bins: int) -> Tensor:
    """Return (C, N, K_max) colours, each view with only its own ids as channels.

    Channel 0 is the background, channels 1.. the view's ids, the last the sum of all
    other ids: compositing is linear in the colour, so the view's loss is unchanged.
    """
    width = max(len(c) for c in channels) + 2
    foreground = ~splats.background & (splats.ids != NONE).any(1)
    slot = torch.where(splats.ids == NONE, bins, splats.ids)
    out = []
    for ids in channels:
        table = torch.full((bins + 1,), width - 1, device=share.device)
        table[ids] = torch.arange(1, len(ids) + 1, device=share.device)
        colour = share.new_zeros(len(share), width)
        colour = colour.scatter_add(1, table[slot], share)
        colour[:, 0] = colour[:, 0] + (~foreground).to(share)
        out.append(colour)
    return torch.stack(out)


def view_loss(rendered: Tensor, target: Tensor, valid: Tensor, ids: int) -> Tensor:
    """Return CE + mean over the view's masks of (1 - SoftDice), on valid pixels.

    `rendered` (H, W, K) lies on the simplex, `target` (H, W) holds channel indices,
    channels 1..ids are the view's masks.
    """
    p = rendered[valid]
    y = target[valid]
    ce = -p.gather(1, y[:, None])[:, 0].clamp_min(TINY).log().mean()
    if not ids:
        return ce
    masks = p[:, 1 : ids + 1]
    inter = torch.zeros(ids + 1, device=p.device).scatter_add(
        0, torch.where(y <= ids, y, 0), p.gather(1, y[:, None])[:, 0]
    )[1:]
    area = torch.bincount(y, minlength=ids + 1)[1 : ids + 1].to(p)
    dice = 2 * inter / (masks.sum(0) + area + TINY)
    present = area > 0
    if not present.any():
        return ce
    return ce + (1 - dice[present]).mean()


def view_weights(losses: Tensor) -> Tensor:
    """Return omega_v = clip(median L / (L_v + eps), 0.1, 1)."""
    return (losses.median() / (losses + 1e-8)).clamp(0.1, 1.0)


Renderer = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, tuple], Tensor]


def gsplat_renderer(cfg: Settings) -> Renderer:
    """Return gsplat's rasterization of isotropic Gaussians, (C, H, W, K)."""
    from gsplat import rasterization  # noqa: PLC0415 - only in gsplat's environment

    def render(  # noqa: PLR0913, PLR0917 - the Renderer's signature
        means: Tensor,
        radius: Tensor,
        opacity: Tensor,
        colour: Tensor,
        cameras: Tensor,
        size: tuple,
    ) -> Tensor:
        poses, k = cameras[:, :4], cameras[:, 4:7, :3]
        quats = means.new_zeros(len(means), 4)
        quats[:, 0] = 1
        e0 = colour.new_zeros(len(poses), colour.shape[-1])
        e0[:, 0] = 1
        shifted = k.clone()
        shifted[:, :2, 2] += 0.5  # gsplat's pixel centres are at +0.5
        out, _, _ = rasterization(
            means,
            quats,
            radius[:, None].expand(-1, 3),
            opacity,
            colour,
            poses,
            shifted,
            size[1],
            size[0],
            sh_degree=None,
            backgrounds=e0,
            packed=False,
            channel_chunk=32,
            eps2d=cfg.eps2d,
            rasterize_mode=cfg.rasterize_mode,
        )
        return out

    return render


def stack_cameras(poses: Tensor, k: Tensor) -> Tensor:
    """Pack poses (V, 4, 4) and intrinsics (V, 3, 3) into (V, 7, 4)."""
    padded = torch.cat([k, k.new_zeros(len(k), 3, 1)], 2)
    return torch.cat([poses, padded], 1)


def optimize(  # noqa: PLR0913, PLR0917 - the splats, their targets, cameras and the renderer
    splats: Splats,
    state: State,
    targets: list[tuple[Tensor, Tensor, Tensor]],
    start: Tensor,
    k: Tensor,
    size: tuple[int, int],
    bins: int,
    render: Renderer,
    cfg: Settings,
) -> tuple[State, State, list[float]]:
    """Run the pose warm-up and the joint stage; return both states and the losses.

    `targets` holds per view its channel ids, target channels (H, W) and validity.
    Every step uses all views; they are rendered `view_batch` at a time and their
    gradients summed, which is the full-batch gradient.
    """
    views = len(start)
    weights = torch.ones(views, device=start.device)
    history: list[float] = []
    warm = state
    stages = (
        (cfg.pose_steps, {"xi": cfg.lr_pose}),
        (
            cfg.joint_steps,
            {
                "xi": cfg.lr_pose * cfg.joint_pose_factor,
                "opacity": cfg.lr_opacity,
                "delta": cfg.lr_depth,
                "logits": cfg.lr_logit,
            },
        ),
    )
    for number, (steps, rates) in enumerate(stages):
        free = {name: getattr(state, name).clone().requires_grad_() for name in rates}
        now = state._replace(**free)
        solver = torch.optim.Adam(
            [{"params": [free[name]], "lr": rate} for name, rate in rates.items()]
        )
        for _ in range(steps):
            solver.zero_grad(set_to_none=True)
            losses = torch.zeros(views, device=start.device)
            for first in range(0, views, cfg.view_batch):
                batch = range(first, min(first + cfg.view_batch, views))
                poses = poses_of(now, start)
                colour = colours(
                    splats,
                    probabilities(splats, now),
                    [targets[v][0] for v in batch],
                    bins,
                )
                images = render(
                    centres(splats, now, poses),
                    splats.radius,
                    now.opacity.sigmoid(),
                    colour,
                    stack_cameras(poses[list(batch)], k[list(batch)]),
                    size,
                )
                total = 0.0
                for image, v in zip(images, batch, strict=True):
                    ids, target, valid = targets[v]
                    loss = view_loss(image, target, valid, len(ids))
                    losses[v] = loss.detach()
                    total = total + weights[v] * loss / views
                if number:
                    share = len(batch) / views
                    total = total + share * cfg.anchor_weight * (now.delta**2).mean()
                total.backward()
            solver.step()
            weights = view_weights(losses)
            history.append(float((weights * losses).mean()))
        state = state._replace(**{name: p.detach() for name, p in free.items()})
        if number == 0:
            warm = state
    assert all(field.isfinite().all() for field in state), "non-finite state"
    return state, warm, history


def lift_to_full(
    full: Tensor, working: Tensor, values: Tensor, stride: int
) -> tuple[Tensor, Tensor]:
    """Give every pixel the neighbouring working point closest to it in depth.

    `full` (V, H, W) and `working` (V, h, w) = full[:, ::stride, ::stride] are depths,
    `values` (V, h, w) flat indices of the working points. Returns per pixel the chosen
    index and that point's depth.
    """
    views, height, width = full.shape
    h, w = working.shape[1:]
    best = torch.full_like(full, torch.inf)
    index = torch.zeros(full.shape, dtype=values.dtype, device=values.device)
    depth = torch.zeros_like(full)
    rows = torch.arange(height, device=full.device) // stride
    cols = torch.arange(width, device=full.device) // stride
    for dy in (0, 1):
        for dx in (0, 1):
            r = (rows + dy).clamp(max=h - 1)
            c = (cols + dx).clamp(max=w - 1)
            near = working[:, r][:, :, c]
            gap = (full / near).log().abs()
            better = gap < best
            best = torch.where(better, gap, best)
            index = torch.where(better, values[:, r][:, :, c], index)
            depth = torch.where(better, near, depth)
    assert best.isfinite().all() and index.shape == (views, height, width)
    return index, depth


def stage_zero(
    world: Tensor, labels: Tensor, poses: Tensor, k: Tensor, cfg: Settings
) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor, Tensor]], Tensor]:
    """Vote in 3D, then reconcile every view's masks with the vote.

    Returns per point its candidate ids and votes (N, K), per view its channel ids,
    target channels and validity, and the reconciled labels (V, H, W), NONE where a
    pixel is invalid.
    """
    views, *size = labels.shape
    ids, votes = vote(world, labels, poses, k, cfg)
    unseen = votes.sum(1) == 0
    ids[unseen, 0], votes[unseen, 0] = labels.flatten()[unseen], 1.0
    votes = torch.where(ids == NONE, 0.0, votes)  # candidates are instances only
    bins = int(labels.max()) + 1
    targets, reconciled = [], []
    for v in range(views):
        seen, covered = projected_labels(world, ids[:, 0], poses[v], k[v], tuple(size))
        label, valid = reconcile(
            seen.reshape(size).cpu().numpy(),
            covered.reshape(size).cpu().numpy(),
            labels[v].cpu().numpy(),
            cfg,
        )
        label = torch.from_numpy(label).to(labels.device)
        valid = torch.from_numpy(valid).to(labels.device)
        present = label[valid & (label != NONE)].unique()
        table = torch.zeros(bins + 1, dtype=torch.long, device=labels.device)
        table[present] = torch.arange(1, len(present) + 1, device=labels.device)
        channel = table[torch.where(label == NONE, bins, label)]
        targets.append((present, channel, valid))
        reconciled.append(torch.where(valid, label, NONE))
    return ids, votes, targets, torch.stack(reconciled)


def refine(  # noqa: PLR0913, PLR0917 - one scene's four inputs, renderer and settings
    depth: Tensor,
    k: Tensor,
    poses: Tensor,
    masks: Tensor,
    render: Renderer,
    cfg: Settings,
) -> dict:
    """Refine one scene: depth (V, H, W), K, poses and instance ids (V, H, W).

    Returns per pixel the refined depth, whether it is kept and its id, the refined
    poses (also those after the warm-up), and diagnostics on the working grid.
    """
    assert depth.ndim == 3 and masks.shape == depth.shape, masks.shape  # noqa: PLR2004
    assert depth.isfinite().all() and (depth > 0).all()
    assert k.shape == (len(depth), 3, 3) and poses.shape == (len(depth), 4, 4)
    stride = cfg.stride
    views = len(depth)
    small = depth[:, ::stride, ::stride]
    size = small.shape[1:]
    scale = torch.tensor([1 / stride, 1 / stride, 1.0], device=depth.device)
    k_small = k * scale[:, None]
    labels = masks[:, ::stride, ::stride].long()  # nearest: every stride-th pixel

    local = camera_points(small, k_small).reshape(-1, 3)
    source = torch.arange(views, device=depth.device).repeat_interleave(
        small[0].numel()
    )
    world = to_world(local, source, poses)
    ids, votes, targets, reconciled = stage_zero(world, labels, poses, k_small, cfg)
    consensus = ids[:, 0]
    bins = int(labels.max()) + 1

    distance = local.norm(dim=-1)
    focal = (k_small[:, 0, 0] + k_small[:, 1, 1]) / 2
    radius = cfg.gamma * distance / focal[source]
    splats = Splats(local, source, radius, ids, consensus == NONE)
    start = State(
        local.new_zeros(views, 6),
        torch.full_like(
            distance, float(np.log(cfg.opacity_start / (1 - cfg.opacity_start)))
        ),
        torch.zeros_like(distance),
        (votes + cfg.vote_floor).log(),
    )
    state, warm, history = optimize(
        splats, start, targets, poses, k_small, size, bins, render, cfg
    )

    final = poses_of(state, poses)
    with torch.no_grad():
        share = probabilities(splats, state)
        best = share.argmax(1)
        chosen = ids.gather(1, best[:, None])[:, 0]
        chosen = torch.where(splats.background, NONE, chosen)
        keep = state.opacity.sigmoid() > cfg.keep_above
        rendered = []
        colour_ids = [t[0] for t in targets]
        for v in range(views):
            image = render(
                centres(splats, state, final),
                splats.radius,
                state.opacity.sigmoid(),
                colours(splats, share, colour_ids[v : v + 1], bins),
                stack_cameras(final[v : v + 1], k_small[v : v + 1]),
                size,
            )[0]
            names = torch.cat(
                [
                    colour_ids[v].new_tensor([NONE]),
                    colour_ids[v],
                    colour_ids[v].new_tensor([NONE]),
                ]
            )
            top = image[..., : len(colour_ids[v]) + 1].argmax(-1)
            rendered.append(names[top])

    index = torch.arange(small.numel(), device=depth.device).reshape(small.shape)
    pixel, _ = lift_to_full(depth, small, index, stride)
    move = 1 + state.delta[pixel]
    out = {
        "depth": depth * move,
        "keep": keep[pixel],
        "ids": chosen[pixel],
        "world_to_cam": final,
        "world_to_cam_warm": poses_of(warm, poses),
        "sampled": torch.zeros_like(keep[pixel]),
        "reconciled": reconciled,
        "valid": torch.stack([t[2] for t in targets]),
        "rendered": torch.stack(rendered),
        "opacity": state.opacity.sigmoid().reshape(small.shape),
        "delta": state.delta.reshape(small.shape),
        "consensus": consensus.reshape(small.shape),
        "history": torch.tensor(history),
    }
    out["sampled"][:, ::stride, ::stride] = True
    assert out["depth"].isfinite().all() and (out["depth"] > 0).all()
    return out
