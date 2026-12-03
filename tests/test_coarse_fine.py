"""E69d's coarse-to-fine generator: targets, zero loss at the oracle, attention."""

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from src.refinement import coarse_fine as cf


def toy_scene(seed: int = 0) -> cf.GridScene:
    """A noisy plane of input points and a GT plane 1 cm above it."""
    rng = np.random.default_rng(seed)
    uv = rng.uniform(0, 1, (4000, 2))
    plane = np.c_[uv, 0.3 + 0.01 * rng.standard_normal(4000)]
    gt = np.c_[rng.uniform(0, 1, (3000, 2)), np.full(3000, 0.31)]
    color = rng.uniform(0, 1, plane.shape)
    rays = rng.standard_normal(plane.shape)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    conf = rng.standard_normal(len(plane))
    return cf.build_scene(plane, color, conf, rays, gt, resolution=16)


def test_group_median_minimises_l1() -> None:
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 5, 40)
    values = rng.standard_normal((40, 3))
    uniq, med = cf.group_median(keys, values)
    assert (uniq == np.unique(keys)).all()
    for u, m in zip(uniq, med, strict=True):
        own = values[keys == u]
        cost = lambda x, own=own: np.abs(own - x).sum(0)  # noqa: E731
        for delta in (-1e-3, 1e-3):
            assert (cost(m) <= cost(m + delta) + 1e-12).all()
        assert np.allclose(m, np.median(own, axis=0))


def test_voxel_mean_one_point_per_cell() -> None:
    pts = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1], [1.5, 0.2, 0.2]])
    out = cf.voxel_mean(pts, 1.0)
    assert np.allclose(sorted(out[:, 0]), [0.2, 1.5])


def test_indices_round_trip() -> None:
    dims = (5, 7, 3)
    ijk = torch.stack(
        torch.meshgrid(*(torch.arange(d) for d in dims), indexing="ij"), -1
    )
    ijk = ijk.reshape(-1, 3)
    flat = cf.flat_index(ijk, dims)
    assert (flat == torch.arange(5 * 7 * 3)).all()
    assert (cf.unflat(flat, dims) == ijk).all()
    child = torch.arange(cf.CHILDREN)
    assert (cf.child_index(cf.child_coords(child)) == child).all()


def test_oracle_points_sit_in_their_children_and_reproduce_single_points() -> None:
    scene = toy_scene()
    pts = cf.oracle_points(scene)
    assert len(pts) == len(scene.gt_children)
    g = (pts - scene.lo) / scene.cell
    ijk = g.floor().long()
    sub = ((g - ijk) * 4).floor().long()
    key = cf.flat_index(ijk, scene.dims) * cf.CHILDREN + cf.child_index(sub)
    assert (key == scene.gt_children).all()
    one = cf.oracle_points(cf.build_scene(*_single(), resolution=4))
    assert torch.allclose(one, torch.tensor([[0.33, 0.52, 0.71]]), atol=1e-5)


def _single() -> tuple[np.ndarray, ...]:
    """A scene of a few input points and one GT point."""
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]])
    rays = np.tile([0.0, 0.0, 1.0], (3, 1))
    return (
        pts,
        np.zeros((3, 3)),
        np.array([0.0, 1.0, 2.0]),
        rays,
        np.array([[0.33, 0.52, 0.71]]),
    )


class OracleModel(cf.CoarseFine):
    """Logits of +-30 at the targets, positions at the target offsets."""

    def __init__(self, scene: cf.GridScene) -> None:
        super().__init__(4, (4, 4, 4), 1)
        self.scene = scene

    def forward(self, scene: cf.GridScene) -> tuple[Tensor, Tensor]:
        logit = torch.full((int(np.prod(scene.dims)),), -30.0)
        logit[scene.gt_voxels] = 30.0
        return logit, torch.zeros(len(logit), 1)

    def subdivide(self, _feats: Tensor, parents: Tensor) -> tuple[Tensor, Tensor]:
        keys = parents[:, None] * cf.CHILDREN + torch.arange(cf.CHILDREN)
        occ, where = cf.member(keys.reshape(-1), self.scene.gt_children)
        logit = torch.where(occ, 30.0, -30.0).view(len(parents), cf.CHILDREN)
        pos = self.scene.gt_offsets[where].view(len(parents), cf.CHILDREN, 3)
        return logit, pos


def test_loss_is_zero_at_the_oracle_and_generate_returns_it() -> None:
    scene = toy_scene()
    model = OracleModel(scene)
    terms = cf.losses(model, scene)
    assert float(terms["total"]) < 1e-10
    assert torch.allclose(cf.generate(model, scene), cf.oracle_points(scene))
    assert (
        cf.chamfer_cm(cf.oracle_points(scene).numpy(), scene.gt.numpy())["chamfer_cm"]
        < 1.0
    )


def test_segment_mean_matches_loop() -> None:
    x = torch.randn(10, 3)
    cu = torch.tensor([0, 2, 3, 10], dtype=torch.int32)
    out = cf.segment_mean(x, cu)
    for i in range(3):
        assert torch.allclose(out[i], x[cu[i] : cu[i + 1]].mean(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="varlen_attn needs CUDA")
def test_packed_attention_matches_per_voxel_attention_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    lengths = torch.tensor([1, 5, 2, 7, 3])
    cu = torch.cat([torch.zeros(1), lengths.cumsum(0)]).int().cuda()
    q, k, v = (
        torch.randn(int(lengths.sum()), 2, 8, device="cuda").bfloat16()
        for _ in range(3)
    )
    ref = torch.cat(
        [
            F.scaled_dot_product_attention(
                *(t[a:b].transpose(0, 1) for t in (q, k, v))
            ).transpose(0, 1)
            for a, b in zip(cu[:-1].tolist(), cu[1:].tolist(), strict=True)
        ]
    )
    assert torch.allclose(
        cf.packed_attention(q, k, v, cu).float(), ref.float(), atol=2e-2
    )
    enc = cf.VoxelEncoder(16, 2).cuda()
    feats = torch.randn(int(lengths.sum()), cf.POINT_FEATURES, device="cuda")
    whole = enc(feats, cu)
    monkeypatch.setattr(cf, "MAX_SEQUENCES", 2)
    assert torch.allclose(enc(feats, cu), whole, atol=1e-5)
