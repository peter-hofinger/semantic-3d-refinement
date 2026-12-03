"""E69f's coarse stage: grid and target shared with the fine stage, inputs, U-Net."""

import dataclasses

import numpy as np
import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from src.refinement import voxel_children as vc
from src.refinement import voxel_parents as vp

CPU = torch.device("cpu")


def toy_arrays(seed: int = 0) -> dict:
    """A noisy plane of input points from 3 views and a GT plane slightly above it."""
    rng = np.random.default_rng(seed)
    n = 6000
    pts = np.c_[rng.uniform(0, 1, (n, 2)), 0.3 + 0.01 * rng.standard_normal(n)]
    pts = np.r_[pts, [[0, 0, 0], [1, 1, 1]]]
    rays = rng.standard_normal(pts.shape)
    return {
        "points": pts,
        "view": rng.integers(0, 3, len(pts)),
        "color": rng.uniform(0, 1, pts.shape),
        "log_conf": rng.standard_normal(len(pts)),
        "rays": rays / np.linalg.norm(rays, axis=1, keepdims=True),
        "gt": np.c_[rng.uniform(0, 1, (5000, 2)), np.full(5000, 0.36)],
        "align": np.eye(4),
    }


def test_grid_and_target_are_the_fine_stages() -> None:
    a = toy_arrays()
    coarse = vp.build_parents(**a, resolution=16)
    fine = vc.build_scene(**a, resolution=16)
    assert coarse.dims == fine.dims and coarse.cell == fine.cell
    assert torch.equal(coarse.lo, fine.lo)
    assert torch.equal(coarse.parents, fine.parents.sort().values)
    g = (a["points"] - coarse.lo.numpy()) / coarse.cell
    assert set(vc.flat(vc.voxel_of(g, coarse.dims), coarse.dims)) == set(
        coarse.voxels.tolist()
    )


def test_dense_inputs_place_stats_and_flag_empty_voxels() -> None:
    s = vp.build_parents(**toy_arrays(), resolution=16)
    x = vp.dense_inputs(s, CPU).reshape(vc.STATS, -1)
    assert torch.equal(x[:, s.voxels].T, s.stats)
    empty = torch.ones(x.shape[1], dtype=torch.bool)
    empty[s.voxels] = False
    assert (x[1, empty] == 1).all() and (x[1, ~empty] == 0).all()
    assert (x[[0, *range(2, vc.STATS)]][:, empty] == 0).all()
    y = vp.dense_target(s, CPU).reshape(-1)
    assert y.sum() == len(s.parents) and (y[s.parents] == 1).all()


def test_scores_are_zero_loss_and_perfect_at_the_target() -> None:
    s = vp.build_parents(**toy_arrays(), resolution=16)
    y = vp.dense_target(s, CPU)
    r = vp.scores(40 * (2 * y - 1), y)
    assert r["bce"] < 1e-12 and r["f1"] == r["precision"] == r["recall"] == 1


def test_initial_loss_is_the_targets_entropy() -> None:
    s = vp.build_parents(**toy_arrays(), resolution=16)
    y = vp.dense_target(s, CPU)
    rate = float(y.mean())
    model = vp.UNet3d(4, 2)
    vp.init_bias(model, rate)
    torch.nn.init.zeros_(model.head.weight)
    loss = F.binary_cross_entropy_with_logits(model(vp.dense_inputs(s, CPU)), y)
    entropy = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))
    assert abs(loss.item() - entropy) < 1e-6


def test_unet_is_equivariant_to_shifts_by_its_stride() -> None:
    torch.manual_seed(0)
    model = vp.UNet3d(4, 2).double()
    x = torch.zeros(1, vc.STATS, 80, 80, 80, dtype=torch.float64)
    x[0, :, 38:42, 39:41, 38:41] = torch.randn(vc.STATS, 4, 2, 3, dtype=torch.float64)
    shift = (4, -4, 8)
    with torch.no_grad():
        a = torch.roll(model(x), shift, (2, 3, 4))
        b = model(torch.roll(x, shift, (2, 3, 4)))
    inner = (..., slice(32, 48), slice(32, 48), slice(32, 48))  # far from the walls
    assert torch.allclose(a[inner], b[inner], atol=1e-12)
    assert not torch.allclose(a[inner], torch.roll(a, 4, 2)[inner])


def test_recompute_gives_the_same_gradients() -> None:
    s = vp.build_parents(**toy_arrays(), resolution=16)
    x, y = vp.dense_inputs(s, CPU), vp.dense_target(s, CPU)
    grads = []
    for recompute in (False, True):
        torch.manual_seed(0)
        model = vp.UNet3d(4, 2, recompute=recompute)
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        grads.append([p.grad for p in model.parameters()])
    assert all(torch.allclose(a, b) for a, b in zip(*grads, strict=True))


def test_save_load_round_trip(tmp_path) -> None:  # noqa: ANN001 - pytest's fixture
    s = vp.build_parents(**toy_arrays(), resolution=16)
    vp.save_parents(s, tmp_path / "s.npz")
    t = vp.load_parents(tmp_path / "s.npz")
    for f in dataclasses.fields(vp.ParentScene):
        a, b = getattr(s, f.name), getattr(t, f.name)
        assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def test_adamw_without_decay_is_adam() -> None:
    params = []
    for opt_class in (torch.optim.Adam, torch.optim.AdamW):
        torch.manual_seed(0)
        model = vp.UNet3d(2, 1)
        x = torch.randn(1, vc.STATS, 8, 8, 8)
        opt = opt_class(model.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0)
        for _ in range(3):
            opt.zero_grad()
            model(x).square().mean().backward()
            opt.step()
        params.append([p.detach().clone() for p in model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*params, strict=True))


@pytest.mark.parametrize(
    ("perm", "sign"), [((1, 2, 0), (1, -1, 1)), ((2, 0, 1), (-1, -1, 1))]
)
def test_octahedral_equals_the_scene_built_from_moved_points(perm, sign) -> None:  # noqa: ANN001 - pytest's parameters
    a = toy_arrays()
    moved = dict(a)
    for key in ("points", "rays", "gt"):
        moved[key] = a[key][:, list(perm)] * np.array(sign)
    s, t = (
        vp.build_parents(**a, resolution=16),
        vp.build_parents(**moved, resolution=16),
    )
    assert s.dims == t.dims == (16, 16, 16)
    x, y = vp.octahedral(vp.dense_inputs(s, CPU), vp.dense_target(s, CPU), perm, sign)
    assert torch.allclose(x, vp.dense_inputs(t, CPU), atol=1e-5)
    assert torch.equal(y, vp.dense_target(t, CPU))


def ramp_camera(height: int = 28, width: int = 42) -> tuple:
    """One view at the origin looking down +z; its feature is the pixel's u and v."""
    k = torch.tensor([[30.0, 0, width / 2], [0, 30.0, height / 2], [0, 0, 1]])
    h, w = height // 14, width // 14
    u = (torch.arange(w) + 0.5) * 14
    v = (torch.arange(h) + 0.5) * 14
    patches = torch.stack([u[None].expand(h, w), v[:, None].expand(h, w)])[None]
    return patches, k[None], torch.eye(4)[None], (height, width)


def test_projected_features_are_the_feature_at_the_voxels_pixel() -> None:
    patches, k, c2w, size = ramp_camera()
    lo = torch.tensor([-0.2, -0.15, 1.0], dtype=torch.float64)
    out = vp.project_features(lo, 0.05, (8, 6, 4), patches, k, c2w, size)
    assert out.shape == (1, 3, 8, 6, 4)
    i = torch.arange(8, dtype=torch.float64)[:, None, None] + 0.5
    j = torch.arange(6, dtype=torch.float64)[None, :, None] + 0.5
    z = 1.0 + 0.05 * (torch.arange(4, dtype=torch.float64)[None, None] + 0.5)
    u = 30 * (lo[0] + 0.05 * i) / z + 21
    v = 30 * (lo[1] + 0.05 * j) / z + 14
    inner = (u > 7) & (u < 35) & (v > 7) & (v < 21)  # between patch centres: linear
    assert inner.sum() > 10
    assert torch.allclose(
        out[0, 0][inner], u.expand_as(inner)[inner].float(), atol=1e-4
    )
    assert torch.allclose(
        out[0, 1][inner], v.expand_as(inner)[inner].float(), atol=1e-4
    )
    assert (out[0, 2] == 1).all()


def test_projected_features_average_the_views_that_see_the_voxel() -> None:
    patches = torch.stack([torch.full((2, 2, 3), 2.0), torch.full((2, 2, 3), 6.0)])
    k = torch.tensor([[30.0, 0, 21], [0, 30.0, 14], [0, 0, 1]]).expand(2, 3, 3)
    behind = torch.eye(4)
    behind[:3, :3] = torch.diag(torch.tensor([-1.0, 1, -1]))  # looks down -z
    c2w = torch.stack([torch.eye(4), behind])
    lo = torch.tensor([-0.05, -0.05, -2.0], dtype=torch.float64)
    out = vp.project_features(lo, 0.1, (1, 1, 40), patches, k, c2w, (28, 42))
    front, back = out[0, :, 0, 0, -1], out[0, :, 0, 0, 0]  # z = +1.95 and -1.95
    assert torch.allclose(front, torch.tensor([2.0, 2.0, 0.5]))
    assert torch.allclose(back, torch.tensor([6.0, 6.0, 0.5]))
    lo = torch.tensor([3.0, -0.05, 0.95], dtype=torch.float64)  # off both images
    assert torch.equal(
        vp.project_features(lo, 0.1, (1, 1, 1), patches, k, c2w, (28, 42)).flatten(),
        torch.zeros(3),
    )


def test_spread_is_the_std_over_the_views_that_see_the_voxel() -> None:
    patches = torch.stack([torch.full((1, 2, 3), 2.0), torch.full((1, 2, 3), 6.0)])
    k = torch.tensor([[30.0, 0, 21], [0, 30.0, 14], [0, 0, 1]]).expand(2, 3, 3)
    behind = torch.eye(4)
    behind[:3, :3] = torch.diag(torch.tensor([-1.0, 1, -1]))
    for c2w, std in ((torch.stack([torch.eye(4), torch.eye(4)]), 2.0),
                     (torch.stack([torch.eye(4), behind]), 0.0)):  # fmt: skip
        lo = torch.tensor([-0.05, -0.05, 1.0], dtype=torch.float64)
        out = vp.project_features(lo, 0.1, (1, 1, 1), patches, k, c2w, (28, 42),
                                  spread=True).flatten()  # fmt: skip
        mean, seen = (4.0, 1.0) if std else (2.0, 0.5)
        assert torch.allclose(out, torch.tensor([mean, std, seen]), atol=1e-5)


def test_octahedral_moves_feature_channels_as_scalars() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, vc.STATS + 3, 4, 6, 8)
    y = torch.rand(1, 1, 4, 6, 8)
    perm, sign = (2, 0, 1), (-1, 1, -1)
    moved = vp.octahedral(x, y, perm, sign)[0]
    expected = x[:, vc.STATS :].permute(0, 1, 4, 2, 3).flip([2, 4])
    assert torch.equal(moved[:, vc.STATS :], expected)
