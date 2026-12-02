"""E69e's fine stage: grid, statistics, targets, packing, RoPE, oracle loss."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from src.refinement import voxel_children as vc


def toy_scene(seed: int = 0, parents: np.ndarray | None = None) -> vc.ChildScene:
    """A noisy plane of input points from 3 views and a GT plane slightly above it."""
    rng = np.random.default_rng(seed)
    n = 6000
    pts = np.c_[rng.uniform(0, 1, (n, 2)), 0.3 + 0.01 * rng.standard_normal(n)]
    pts = np.r_[pts, [[0, 0, 0], [1, 1, 1]]]
    gt = np.c_[rng.uniform(0, 1, (5000, 2)), np.full(5000, 0.31)]
    rays = rng.standard_normal(pts.shape)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return vc.build_scene(
        pts,
        rng.integers(0, 3, len(pts)),
        rng.uniform(0, 1, pts.shape),
        rng.standard_normal(len(pts)),
        rays,
        gt,
        np.eye(4),
        resolution=16,
        parents=parents,
    )


def test_grid_is_min_max_and_rounded_to_windows() -> None:
    pts = np.random.default_rng(0).uniform(-1, [2, 0.5, 0.2], (500, 3))
    lo, cell, dims = vc.grid_of(pts, 192)
    assert np.allclose(lo, pts.min(0)) and dims[0] == 192
    assert all(d % vc.SIDE == 0 for d in dims)
    ijk = vc.voxel_of((pts - lo) / cell, dims)
    assert (ijk >= 0).all() and (ijk < np.array(dims)).all()
    assert ((pts.max(0) - lo) / cell <= np.array(dims) + 1e-9).all()


def test_target_is_the_gt_point_nearest_the_child_centre() -> None:
    dims = (4, 8, 12)
    g = np.array(
        [
            [-0.1, 0.5, 0.5],
            [4.1, 0.5, 0.5],
            [1.26, 2.51, 3.76],
            [1.37, 2.62, 3.88],
            [4.0, 8.0, 12.0],
        ]
    )
    parents, keys, targets = vc.child_targets(g, dims)
    v0 = int(vc.flat(np.array([[1, 2, 3]]), dims)[0])
    v1 = int(vc.flat(np.array([[3, 7, 11]]), dims)[0])
    assert parents.tolist() == [v0, v1]
    k0 = v0 * vc.CHILDREN + (1 * vc.SIDE + 2) * vc.SIDE + 3
    k1 = v1 * vc.CHILDREN + vc.CHILDREN - 1
    assert keys.tolist() == [k0, k1]
    assert np.allclose(targets[0], [0.48, 0.48, 0.52], atol=1e-6)
    assert np.allclose(targets[1], [1.0, 1.0, 1.0], atol=1e-6)


def test_voxel_stats_match_a_loop() -> None:
    rng = np.random.default_rng(2)
    dims = (4, 8, 12)
    g = rng.uniform(0, dims, (300, 3))
    view = rng.integers(0, 5, 300)
    color, rays = rng.uniform(0, 1, (300, 3)), rng.standard_normal((300, 3))
    conf = rng.standard_normal(300)
    parents = np.array([0, 19, 123, int(vc.flat(np.array([[3, 7, 11]]), dims)[0])])
    out = vc.voxel_stats(g, view, color, conf, rays, parents, dims, 5)
    ijk = vc.voxel_of(g, dims)
    for row, p in zip(out, parents, strict=True):
        m = vc.flat(ijk, dims) == p
        if not m.any():
            assert row[1] == 1 and np.allclose(np.delete(row, 1), 0)
            continue
        off = g[m] - ijk[m]
        cov = np.cov(off.T, bias=True) * 12
        want = np.r_[
            np.log1p(m.sum()), 0, off.mean(0) - 0.5,
            cov[0, 0], cov[1, 1], cov[2, 2], cov[0, 1], cov[0, 2], cov[1, 2],
            color[m].mean(0) - 0.5, conf[m].mean(), conf[m].std(), rays[m].mean(0),
            len(np.unique(view[m])) / 5,
        ]  # fmt: skip
        assert np.allclose(row, want, atol=1e-5)


def test_batch_places_every_token_once_and_children_by_parent() -> None:
    scene = toy_scene()
    n_win = len(scene.windows)
    sel = torch.tensor([0, 2]) if n_win > 2 else torch.arange(n_win)
    b = vc.batch_of(scene, sel)
    taken = torch.cat([b.child_at.reshape(-1), b.point_at]).sort().values
    assert (taken == torch.arange(int(b.cu[-1]))).all()
    n_par_exp = int((scene.par_cu[sel + 1] - scene.par_cu[sel]).sum())
    n_pt_exp = int((scene.pt_cu[sel + 1] - scene.pt_cu[sel]).sum())
    assert len(b.parent) == n_par_exp and len(b.point) == n_pt_exp
    assert (b.pos >= 0).all() and (b.pos <= vc.WINDOW).all()
    assert torch.allclose(b.pos[b.child_at], vc.child_centres(scene, b.parent))
    exp_pt_pos = (scene.points[b.point, :3] + 0.5) * vc.WINDOW
    assert torch.allclose(b.pos[b.point_at], exp_pt_pos)
    for idx, w in enumerate(sel.tolist()):
        lo, hi = int(b.cu[idx]), int(b.cu[idx + 1])
        n_par = int(scene.par_cu[w + 1] - scene.par_cu[w])
        n_pt = int(scene.pt_cu[w + 1] - scene.pt_cu[w])
        assert hi - lo == vc.CHILDREN * n_par + n_pt
        p_lo, p_hi = int(scene.par_cu[w]), int(scene.par_cu[w + 1])
        win_par = [i for i, p in enumerate(b.parent.tolist()) if p_lo <= p < p_hi]
        rows = b.child_at[b.parent.new_tensor(win_par)].reshape(-1)
        assert (rows == torch.arange(lo, lo + vc.CHILDREN * n_par)).all()


def test_rope_scores_depend_only_on_relative_position() -> None:
    torch.manual_seed(0)
    freqs = 2 * torch.pi / torch.tensor([2.0, 5.0, 13.0, 32.0])
    q, k = torch.randn(1, 1, 24), torch.randn(1, 1, 24)
    a, b, shift = torch.rand(1, 3) * 16, torch.rand(1, 3) * 16, torch.rand(1, 3) * 50
    s1 = (vc.rope(q, a, freqs) * vc.rope(k, b, freqs)).sum()
    s2 = (vc.rope(q, a + shift, freqs) * vc.rope(k, b + shift, freqs)).sum()
    s3 = (vc.rope(q, a, freqs) * vc.rope(k, b + shift, freqs)).sum()
    assert torch.allclose(s1, s2, atol=1e-4)
    assert not torch.allclose(s1, s3, atol=1e-2)
    assert torch.allclose(vc.rope(q, a, freqs).norm(), q.norm(), atol=1e-5)
    q_unit = torch.zeros(1, 1, 6)
    q_unit[0, 0, 0] = 1.0
    rot = vc.rope(q_unit, torch.tensor([[0.25, 0.0, 0.0]]), torch.tensor([2 * math.pi]))
    assert torch.allclose(rot[0, 0, :2], torch.tensor([0.0, 1.0]), atol=1e-6)


class OracleModel(vc.FineStage):
    """Logits of +-30 at the targets, points at the targets."""

    def forward(self, scene: vc.ChildScene, b: vc.Batch) -> tuple[Tensor, Tensor]:
        occ, where = vc.member(vc.child_keys(scene, b.parent).reshape(-1), scene.keys)
        logit = torch.where(occ, 30.0, -30.0).view(len(b.parent), vc.CHILDREN)
        point = scene.targets[where].view(len(b.parent), vc.CHILDREN, 3)
        return logit, point


def test_loss_is_zero_at_the_oracle_and_generate_returns_it() -> None:
    scene = toy_scene()
    model = OracleModel(24, 1, 1, [2.0, 4.0, 8.0, 16.0])
    b = vc.batch_of(scene, torch.arange(len(scene.windows)))
    assert float(vc.losses(*model(scene, b), scene, b)["total"]) < 1e-10
    out = vc.generate(model, scene, budget=5000)
    oracle = vc.oracle_points(scene)
    assert len(out) == len(oracle)
    key = lambda p: np.lexsort(p.numpy().T)  # noqa: E731
    assert torch.allclose(out[key(out)], oracle[key(oracle)])


def test_distance_gradient_is_finite_at_zero() -> None:
    x = torch.zeros(4, 3, requires_grad=True)
    torch.linalg.vector_norm(x, dim=1).mean().backward()
    assert torch.isfinite(x.grad).all()


def test_save_load_round_trip(tmp_path) -> None:  # noqa: ANN001 - pytest's fixture
    scene = toy_scene()
    vc.save_scene(scene, tmp_path / "s.npz")
    back = vc.load_scene(tmp_path / "s.npz")
    assert back.dims == scene.dims and back.cell == scene.cell
    assert all(
        torch.equal(getattr(back, f.name), getattr(scene, f.name))
        for f in dataclasses.fields(vc.ChildScene)
        if isinstance(getattr(scene, f.name), Tensor)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="varlen_attn needs CUDA")
def test_packed_attention_matches_per_window_attention_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    lengths = torch.tensor([1, 70, 2, 7, 33])
    cu = torch.cat([torch.zeros(1), lengths.cumsum(0)]).int().cuda()
    q, k, v = (
        torch.randn(int(lengths.sum()), 2, 24, device="cuda").bfloat16()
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
    whole = vc.packed_attention(q, k, v, cu)
    assert torch.allclose(whole.float(), ref.float(), atol=2e-2)
    monkeypatch.setattr(vc, "MAX_SEQUENCES", 2)
    assert torch.equal(vc.packed_attention(q, k, v, cu), whole)


def test_subset_keeps_its_windows_tokens_and_targets() -> None:
    scene = toy_scene()
    sel = torch.tensor([0, 2])
    part = vc.subset(scene, sel)
    full = vc.batch_of(scene, sel)
    assert torch.equal(part.parents, scene.parents[full.parent])
    assert torch.equal(part.points, scene.points[full.point])
    assert torch.isin(part.keys // vc.CHILDREN, part.parents).all()
    assert len(part.keys) == int(
        torch.isin(scene.keys // vc.CHILDREN, part.parents).sum()
    )
    b = vc.batch_of(part, torch.arange(len(sel)))
    assert torch.equal(b.cu, full.cu) and torch.equal(b.pos, full.pos)


def test_recompute_gives_the_same_gradients() -> None:
    if not torch.cuda.is_available():
        pytest.skip("varlen_attn needs CUDA")
    scene = vc.to_device(toy_scene(), torch.device("cuda"))
    b = vc.batch_of(scene, torch.arange(len(scene.windows), device="cuda"))
    grads = []
    for recompute in (False, True):
        torch.manual_seed(0)
        model = vc.FineStage(24, 1, 2, [2.0, 4.0, 8.0, 16.0], recompute=recompute)
        model = model.cuda()
        vc.losses(*model(scene, b), scene, b)["total"].backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_losses_match_analytic_values_on_nonzero_batch() -> None:
    scene = vc.ChildScene(
        lo=torch.zeros(3, dtype=torch.float64),
        cell=1.0,
        dims=(4, 4, 4),
        align=torch.eye(4, dtype=torch.float64),
        windows=torch.tensor([0]),
        par_cu=torch.tensor([0, 1]),
        parents=torch.tensor([0]),
        stats=torch.zeros(1, vc.STATS),
        pt_cu=torch.tensor([0, 0]),
        points=torch.zeros(0, vc.POINT_FEATURES),
        keys=torch.tensor([0]),
        targets=torch.tensor([[0.1, 0.2, 0.3]]),
    )
    b = vc.batch_of(scene, torch.tensor([0]))
    logit = torch.zeros(1, vc.CHILDREN)
    point = torch.full((1, vc.CHILDREN, 3), 0.5)
    loss = vc.losses(logit, point, scene, b)
    assert math.isclose(float(loss["child"]), math.log(2.0), rel_tol=1e-6)
    exp_dist = math.sqrt(0.4**2 + 0.3**2 + 0.2**2)
    assert math.isclose(float(loss["dist"]), exp_dist, rel_tol=1e-6)


def test_flat_unflat_and_points_of_round_trip_non_cubic() -> None:
    dims = (4, 8, 12)
    ijk = np.array([[0, 0, 0], [1, 5, 9], [3, 7, 11]])
    assert np.array_equal(vc.unflat(vc.flat(ijk, dims), dims), ijk)
    v = int(vc.flat(np.array([[1, 2, 3]]), dims)[0])
    scene = vc.ChildScene(
        lo=torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        cell=0.5,
        dims=dims,
        align=torch.eye(4, dtype=torch.float64),
        windows=torch.tensor([0]),
        par_cu=torch.tensor([0, 1]),
        parents=torch.tensor([v]),
        stats=torch.zeros(1, vc.STATS),
        pt_cu=torch.tensor([0, 0]),
        points=torch.zeros(0, vc.POINT_FEATURES),
        keys=torch.tensor([v * vc.CHILDREN + 19]),
        targets=torch.tensor([[0.5, 0.5, 0.5]]),
    )
    pts = vc.points_of(scene, scene.keys, scene.targets)
    want = torch.tensor(
        [
            [
                1.0 + 0.5 * (1 + (1 + 0.5) / 4),
                2.0 + 0.5 * (2 + (0 + 0.5) / 4),
                3.0 + 0.5 * (3 + (3 + 0.5) / 4),
            ]
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(pts, want)


def test_chamfer_cm_symmetric_and_empty() -> None:
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.0]])
    res = vc.chamfer_cm(a, b, 2.0)
    assert math.isclose(res["acc_cm"], 100.0)
    assert math.isclose(res["comp_cm"], 0.0)
    assert math.isclose(res["chamfer_cm"], 50.0)
    assert math.isinf(vc.chamfer_cm(np.zeros((0, 3)), b, 1.0)["chamfer_cm"])


def test_init_bias_sets_base_rate_and_zero_offset() -> None:
    model = vc.FineStage(24, 1, 1, [2.0, 4.0, 8.0, 16.0])
    vc.init_bias(model, 0.2)
    assert math.isclose(float(model.head.bias[0]), math.log(0.2 / 0.8), rel_tol=1e-6)
    assert torch.allclose(model.head.bias[1:], torch.zeros(3))


def test_random_windows_samples_uniformly() -> None:
    lengths = [10, 10, 100]
    scene = vc.ChildScene(
        lo=torch.zeros(3, dtype=torch.float64),
        cell=1.0,
        dims=(4, 4, 12),
        align=torch.eye(4, dtype=torch.float64),
        windows=torch.tensor([0, 1, 2]),
        par_cu=torch.tensor([0, 0, 0, 0]),
        parents=torch.zeros(0, dtype=torch.long),
        stats=torch.zeros(0, vc.STATS),
        pt_cu=torch.tensor([0, 10, 20, 120]),
        points=torch.zeros(120, vc.POINT_FEATURES),
        keys=torch.zeros(0, dtype=torch.long),
        targets=torch.zeros(0, 3),
    )
    assert [len(b) for b in vc.window_batches(scene, 50)] == [2, 1]
    counts = torch.zeros(len(lengths))
    gen = torch.Generator().manual_seed(0)
    for _ in range(3000):
        counts[vc.random_windows(scene, 50, gen)] += 1
    rates = counts / 3000
    assert (rates > 0.40).all() and (rates < 0.49).all(), rates


def test_zero_inputs_and_eval_losses() -> None:
    scene = toy_scene()
    zeroed = vc.zero_inputs(scene)
    assert torch.equal(zeroed.stats, torch.zeros_like(scene.stats))
    assert torch.equal(zeroed.pt_cu, torch.zeros_like(scene.pt_cu))
    assert len(zeroed.points) == 0
    assert torch.equal(zeroed.parents, scene.parents)
    assert torch.equal(zeroed.keys, scene.keys)
    assert torch.equal(zeroed.targets, scene.targets)
    b = vc.batch_of(zeroed, torch.arange(len(zeroed.windows)))
    assert len(b.point) == 0
    oracle = OracleModel(24, 1, 1, [2.0, 4.0, 8.0, 16.0])
    out = vc.eval_losses(oracle, zeroed, budget=5000)
    assert out["total"] < 1e-10
    assert oracle.training


def test_trivial_losses_matches_zero_weight_model() -> None:
    scene = toy_scene()
    rate = 0.25
    got = vc.trivial_losses(scene, rate)
    b = vc.batch_of(scene, torch.arange(len(scene.windows)))
    logit = torch.full((len(b.parent), vc.CHILDREN), math.log(rate / (1.0 - rate)))
    point = torch.full((len(b.parent), vc.CHILDREN, 3), 0.5)
    want = vc.losses(logit, point, scene, b)
    for k in ("child", "dist", "total"):
        assert math.isclose(got[k], float(want[k]), rel_tol=1e-5, abs_tol=1e-5)


def test_dv_points_of_and_child_means_in_parents() -> None:
    # Two windows along z: w=0 (z=0..3) and w=1 (z=4..7), non-globally-sorted parents
    pts = np.array(
        [
            [0.05, 0.05, 0.05],  # parent v=0, child (0,0,0)
            [0.15, 0.05, 0.05],  # parent v=0, child (0,0,0) -> mean x=0.10
            [0.05, 0.05, 4.05],  # parent in w=1 (v=4), child (0,0,0)
            [0.05, 0.05, 1.05],  # non-parent voxel in w=0 (v=1)
            [7.99, 7.99, 7.99],  # box corner
        ],
        dtype=np.float64,
    )
    gt = np.array([[0.1, 0.1, 4.1], [0.1, 0.1, 0.1]], dtype=np.float64)
    n = len(pts)
    scene = vc.build_scene(
        pts,
        np.zeros(n, dtype=np.int64),
        np.full((n, 3), 0.5),
        np.arange(n, dtype=np.float64),
        np.tile([0.0, 0.0, 1.0], (n, 1)),
        gt,
        np.eye(4),
        resolution=8,
    )
    all_pts = vc.dv_points_of(scene, parents_only=False).numpy()
    assert len(all_pts) == 4  # v=1, both v=0 pts, v=4, and corner is in w=7 (no parent)
    par_pts = vc.dv_points_of(scene, parents_only=True).numpy()
    assert len(par_pts) == 3
    means = vc.dv_child_means_in_parents(scene).numpy()
    assert len(means) == 2
    means_sorted = means[np.argsort(means[:, 2])]
    assert np.allclose(means_sorted[0], [0.10, 0.05, 0.05], atol=1e-5)
    assert np.allclose(means_sorted[1], [0.05, 0.05, 4.05], atol=1e-5)


def test_octahedral_transform_matches_raw_point_transform() -> None:
    rng = np.random.default_rng(7)
    n = 300
    # Strictly inside [0.2, 7.8]^3 so min/max box stays at [0,0,0]..[8,8,8]
    pts = np.r_[
        [[0.0, 0.0, 0.0], [8.0, 8.0, 8.0]],
        rng.uniform(0.2, 7.8, (n, 3)),
    ]
    gt = rng.uniform(0.2, 7.8, (200, 3))
    view = rng.integers(0, 4, len(pts))
    color = rng.uniform(0.0, 1.0, pts.shape)
    log_conf = rng.standard_normal(len(pts))
    rays = rng.standard_normal(pts.shape)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)

    scene = vc.build_scene(
        pts, view, color, log_conf, rays, gt, np.eye(4), resolution=8
    )
    b = vc.batch_of(scene, torch.arange(len(scene.windows)))
    occ, where = vc.member(vc.child_keys(scene, b.parent).reshape(-1), scene.keys)

    perm = (2, 0, 1)
    sign = (-1, 1, -1)
    st_aug, pt_aug, ps_aug, tgt_aug = vc.octahedral_transform(
        scene.stats[b.parent],
        scene.points[b.point],
        b.pos,
        scene.targets[where[occ]],
        perm,
        sign,
    )

    def xform_raw(arr: np.ndarray, *, shift: float) -> np.ndarray:
        out = arr[:, perm].copy()
        for a, s in enumerate(sign):
            if s < 0:
                out[:, a] = shift - out[:, a]
        return out

    pts_raw = xform_raw(pts, shift=8.0)
    gt_raw = xform_raw(gt, shift=8.0)
    rays_raw = xform_raw(rays, shift=0.0)
    scene_raw = vc.build_scene(
        pts_raw, view, color, log_conf, rays_raw, gt_raw, np.eye(4), resolution=8
    )
    b_raw = vc.batch_of(scene_raw, torch.arange(len(scene_raw.windows)))

    # Map original parent voxel indices to transformed parent voxel indices
    ijk_orig = vc.unflat(scene.parents[b.parent].numpy(), scene.dims)
    ijk_xform = ijk_orig[:, perm].copy()
    for a, s in enumerate(sign):
        if s < 0:
            ijk_xform[:, a] = scene.dims[a] - 1 - ijk_xform[:, a]
    v_xform = torch.from_numpy(vc.flat(ijk_xform, scene_raw.dims))
    order_orig = torch.argsort(v_xform)
    order_raw = torch.argsort(scene_raw.parents[b_raw.parent])
    assert torch.equal(v_xform[order_orig], scene_raw.parents[b_raw.parent][order_raw])
    assert torch.allclose(
        st_aug[order_orig], scene_raw.stats[b_raw.parent][order_raw], atol=1e-5
    )

    # Compare window-level point features after sorting by (x, y, z, conf)
    pt_key_aug = (
        pt_aug[:, 0] * 1e6 + pt_aug[:, 1] * 1e3 + pt_aug[:, 2] + pt_aug[:, 6] * 1e-3
    )
    pt_raw = scene_raw.points[b_raw.point]
    pt_key_raw = (
        pt_raw[:, 0] * 1e6 + pt_raw[:, 1] * 1e3 + pt_raw[:, 2] + pt_raw[:, 6] * 1e-3
    )
    assert torch.allclose(
        pt_aug[torch.argsort(pt_key_aug)],
        pt_raw[torch.argsort(pt_key_raw)],
        atol=1e-5,
    )

    # Compare child positions and targets
    assert ps_aug.shape == b_raw.pos.shape
    assert ((tgt_aug >= 0) & (tgt_aug <= 1)).all()
    occ_raw, _where_raw = vc.member(
        vc.child_keys(scene_raw, b_raw.parent).reshape(-1), scene_raw.keys
    )
    assert int(occ.sum()) == int(occ_raw.sum())


def test_child_local_stats_matches_loop_and_zero_inputs() -> None:
    scene = toy_scene()
    b = vc.batch_of(scene, torch.arange(len(scene.windows)))
    got = vc.child_local_stats(scene, b)
    assert got.shape == (len(b.parent), vc.CHILDREN, vc.CHILD_STATS)
    assert torch.isfinite(got).all()
    # At least some children have points and some are empty
    assert (got[..., 1] == 0).any() and (got[..., 1] == 1).any()
    # Empty children must have zero for all features except col 1 (empty flag)
    empty = got[..., 1] == 1
    assert torch.allclose(got[empty][:, [0, 2, 3, 4, 5, 6, 7]], torch.zeros(1))

    # Zeroed inputs -> all children empty
    z = vc.zero_inputs(scene)
    bz = vc.batch_of(z, torch.arange(len(z.windows)))
    got_z = vc.child_local_stats(z, bz)
    assert (got_z[..., 1] == 1).all()
    assert torch.allclose(got_z[..., 0], torch.zeros_like(got_z[..., 0]))

    # Equivariance under octahedral transform: log1p(n), empty, ray_len, col_diff
    occ, where = vc.member(vc.child_keys(scene, b.parent).reshape(-1), scene.keys)
    st_aug, pt_aug, ps_aug, _ = vc.octahedral_transform(
        scene.stats[b.parent],
        scene.points[b.point],
        b.pos,
        scene.targets[where[occ]],
        (1, 2, 0),
        (-1, 1, -1),
    )
    got_aug = vc.child_local_stats(scene, b, points=pt_aug, stats=st_aug, pos=ps_aug)
    assert torch.allclose(got_aug[..., 0].sum(), got[..., 0].sum(), atol=1e-4)
    assert torch.allclose(got_aug[..., 6].sum(), got[..., 6].sum(), atol=1e-4)
    assert torch.allclose(got_aug[..., 7].sum(), got[..., 7].sum(), atol=1e-4)


def test_generate_threshold_and_min_per_parent() -> None:
    scene = toy_scene()

    class StubModel(vc.FineStage):
        def __init__(self) -> None:
            super().__init__(24, 1, 1, [2.0, 4.0, 8.0, 16.0])

        def forward(self, _scene: vc.ChildScene, b: vc.Batch) -> tuple[Tensor, Tensor]:
            n = len(b.parent)
            logits = torch.full((n, vc.CHILDREN), -2.0)
            logits[0, 5] = (
                0.5  # only parent 0 crosses 0.0; parent 1+ max is -0.5 at idx 7
            )
            logits[1:, 7] = -0.5
            pts = torch.full((n, vc.CHILDREN, 3), 0.5)
            return logits, pts

    stub = StubModel()
    out_default = vc.generate(
        stub, scene, budget=500_000, threshold=0.0, min_per_parent=0
    )
    assert len(out_default) == 1
    out_mpp1 = vc.generate(stub, scene, budget=500_000, threshold=0.0, min_per_parent=1)
    assert len(out_mpp1) == len(scene.parents)
    out_low = vc.generate(stub, scene, budget=500_000, threshold=-1.0, min_per_parent=0)
    assert len(out_low) == len(scene.parents)


def test_given_parents_replace_the_oracle_and_keep_their_targets() -> None:
    oracle = toy_scene()
    given = oracle.parents.sort().values.numpy()[::2]
    s = toy_scene(parents=given)
    assert set(s.parents.tolist()) == set(given.tolist())
    keep = np.isin(oracle.keys.numpy() // vc.CHILDREN, given)
    assert torch.equal(s.keys, oracle.keys[keep])
    assert torch.equal(s.targets, oracle.targets[keep])
