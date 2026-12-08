"""Silhouette refinement against known answers, with a tiny CPU compositor."""

from pathlib import Path

import numpy as np
import torch
import yaml

from src.refinement import silhouette as sil
from src.refinement.cameras import se3_exp

H, W, F = 24, 32, 30.0
raw = yaml.safe_load(Path("configs/silhouette.yaml").read_text())["silhouette"]
CFG = sil.Settings(**(raw | {"stride": 1, "gamma": 0.5, "pose_steps": 2}))


def compose(  # noqa: PLR0913, PLR0917 - the Renderer's signature
    means: torch.Tensor,
    radius: torch.Tensor,
    opacity: torch.Tensor,
    colour: torch.Tensor,
    cameras: torch.Tensor,
    size: tuple,
) -> torch.Tensor:
    """Front-to-back composite of isotropic splats, background channel 0."""
    out = []
    pixel = sil.grid(*size, means)[..., :2].reshape(-1, 2)
    for camera, c in zip(cameras, colour, strict=True):
        pose, k = camera[:4], camera[4:7, :3]
        cam = means @ pose[:3, :3].T + pose[:3, 3]
        order = cam[:, 2].argsort()
        cam = cam[order]
        mu = (cam @ k.T)[:, :2] / cam[:, 2:]
        sigma = (k[0, 0] * radius[order] / cam[:, 2]).clamp_min(0.3)
        d2 = ((pixel[:, None] - mu[None]) ** 2).sum(-1)
        alpha = opacity[order] * torch.exp(-d2 / (2 * sigma**2)) * (cam[:, 2] > 0)
        through = torch.cumprod(1 - alpha.clamp(max=0.999), 1)
        weight = alpha * torch.cat(
            [torch.ones_like(through[:, :1]), through[:, :-1]], 1
        )
        image = weight @ c[order]
        image[:, 0] = image[:, 0] + through[:, -1]
        out.append(image.reshape(*size, -1))
    return torch.stack(out)


def room() -> tuple[torch.Tensor, ...]:
    """Three cameras side by side before a wall (id 1) and a square (id 2) nearer."""
    k = torch.tensor([[F, 0, 15.5], [0, F, 11.5], [0, 0, 1.0]]).repeat(3, 1, 1)
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[1, 0, 3], poses[2, 0, 3] = -0.4, 0.4
    rays = torch.einsum("ab,hwb->hwa", torch.linalg.inv(k[0]), sil.grid(H, W, k))
    depth = torch.full((3, H, W), 3.0)
    ids = torch.ones(3, H, W, dtype=torch.long)
    for v in range(3):
        centre = -poses[v, :3, 3]
        hit = centre[:2] + rays[..., :2] * (2.0 - centre[2])
        square = (hit.abs() < 0.35).all(-1)
        depth[v][square] = 2.0
        ids[v][square] = 2
    return depth, k, poses, ids


def test_floaters_off_the_silhouette_are_removed_and_surfaces_stay() -> None:
    """A floater inside every view's silhouette cannot be seen; the others go."""
    depth, k, poses, ids = room()
    corrupted = depth.clone()
    floaters = torch.zeros_like(depth, dtype=torch.bool)
    floaters[0, 8:16, 13:19:2] = True  # square pixels lifted towards the camera
    floaters &= ids == 2
    corrupted[floaters] = 1.3
    view = torch.arange(3).repeat_interleave(H * W)
    local = sil.camera_points(corrupted, k).reshape(-1, 3)
    lifted = sil.to_world(local, view, poses)[floaters.flatten()]
    off = torch.zeros(len(lifted), dtype=torch.bool)
    for pose, camera, mask in zip(poses, k, ids, strict=True):
        cam = lifted @ pose[:3, :3].T + pose[:3, 3]
        u, v = ((cam @ camera.T)[:, :2] / cam[:, 2:]).round().long().T
        off |= mask[v, u] != 2
    assert off.sum() >= 8
    out = sil.refine(corrupted, k, poses, ids, compose, CFG)
    gone = ~out["keep"] | ((out["depth"] - depth).abs() < 0.1)
    assert gone[floaters][off].float().mean() > 0.9
    assert out["keep"][~floaters].float().mean() > 0.95


def test_vote_skips_occluded_points() -> None:
    k = torch.tensor([[F, 0, 15.5], [0, F, 11.5], [0, 0, 1.0]])[None]
    pose = torch.eye(4)[None]
    world = torch.tensor([[0.0, 0, 1.0], [0.0, 0, 2.0]])  # the second is behind
    labels = torch.full((1, H, W), 7)
    ids, votes = sil.vote(world, labels, pose, k, CFG)
    assert ids[0, 0] == 7 and votes[0, 0] == 1
    assert votes[1].sum() == 0


def test_reconcile_repairs_swaps_and_gates_dropped_masks() -> None:
    seen = np.full((10, 10), -1)
    seen[:5, :5], seen[5:, 5:] = 3, 4
    covered = np.ones((10, 10), dtype=bool)
    mask = np.full((10, 10), -1)
    mask[:5, :5] = 9  # object 3 under a wrong id; object 4 not detected
    labels, valid = sil.reconcile(seen, covered, mask, CFG)
    assert (labels[:5, :5] == 3).all()
    assert not valid[5:, 5:].any()
    assert valid[:5, :].all()


def test_merging_unused_ids_leaves_a_views_loss_unchanged() -> None:
    torch.manual_seed(0)
    splats = sil.Splats(
        torch.zeros(40, 3),
        torch.zeros(40, dtype=torch.long),
        torch.full((40,), 0.05),
        torch.randint(0, 6, (40, 2)),
        torch.rand(40) < 0.3,
    )
    state = sil.State(
        torch.zeros(1, 6), torch.zeros(40), torch.zeros(40), torch.randn(40, 2)
    )
    share = sil.probabilities(splats, state)
    means = torch.rand(40, 3) + torch.tensor([-0.5, -0.5, 1.5])
    camera = sil.stack_cameras(
        torch.eye(4)[None],
        torch.tensor([[F, 0, 15.5], [0, F, 11.5], [0, 0, 1.0]])[None],
    )
    target = torch.randint(0, 3, (H, W))  # the view shows background, ids 1 and 4
    valid = torch.ones(H, W, dtype=torch.bool)
    losses = []
    for channels in (torch.tensor([1, 4]), torch.tensor([1, 4, 0, 2, 3, 5])):
        colour = sil.colours(splats, share, [channels], 6)
        image = compose(
            means, splats.radius, torch.full((40,), 0.8), colour, camera, (H, W)
        )[0]
        torch.testing.assert_close(image.sum(-1), torch.ones(H, W))
        losses.append(sil.view_loss(image, target, valid, 2))
    torch.testing.assert_close(*losses)


def test_twist_is_the_projects_se3_exponential() -> None:
    torch.manual_seed(0)
    xi = torch.randn(4, 6, dtype=torch.float64)
    torch.testing.assert_close(sil.twist(xi), se3_exp(xi))


def test_lift_to_full_takes_the_neighbour_closest_in_depth() -> None:
    full = torch.tensor([[[1.0, 1.9, 2.0, 2.0]]])
    working = full[:, :, ::2]
    index, depth = sil.lift_to_full(full, working, torch.tensor([[[0, 1]]]), 2)
    assert index.tolist() == [[[0, 1, 1, 1]]]
    assert depth.tolist() == [[[1.0, 2.0, 2.0, 2.0]]]
