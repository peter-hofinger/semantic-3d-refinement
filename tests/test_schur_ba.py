"""CPU unit tests for precision-weighted Schur-complement BA (`schur_ba.py`)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from src.refinement.cameras import covisibility, covisible_pairs, se3_exp
from src.refinement.schur_ba import (
    SchurBAConfig,
    SchurScene,
    anchor_cost_and_weight,
    dense_depth_gn,
    group_matches,
    laplacian_diag,
    laplacian_mv,
    reproj_residuals_and_jacs,
    schur_pose_ba,
)
from tests.test_map_ba import H, W, grid_matches, plane_scene


def test_reproj_jacobians_match_autograd() -> None:
    depth, cameras = plane_scene(views=2)
    src_flat = torch.tensor([0, 100, 350, 700], dtype=torch.int64)
    d_src = depth[0].flatten()[src_flat].clone()
    u_j = torch.tensor(
        [[-0.2, 0.1], [0.3, -0.4], [0.0, 0.2], [-0.5, -0.2]], dtype=torch.float64
    )
    r0, j_d, j_i, j_j, front = reproj_residuals_and_jacs(
        cameras, 0, 1, src_flat, d_src, u_j, H, W
    )
    assert front.all()

    def fn(d_val: torch.Tensor, xi0: torch.Tensor, xi1: torch.Tensor) -> torch.Tensor:
        poses = cameras.world_to_cam.clone()
        poses = torch.stack(
            (se3_exp(xi0[None])[0] @ poses[0], se3_exp(xi1[None])[0] @ poses[1])
        )
        moved = cameras._replace(world_to_cam=poses)
        res, _, _, _, _ = reproj_residuals_and_jacs(
            moved, 0, 1, src_flat, d_val, u_j, H, W
        )
        return res

    z6 = torch.zeros(6, dtype=torch.float64)
    ad_d, ad_i, ad_j = torch.autograd.functional.jacobian(fn, (d_src, z6, z6))
    ad_d_diag = torch.diagonal(ad_d, dim1=0, dim2=2).mT
    torch.testing.assert_close(j_d, ad_d_diag, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(j_i, ad_i, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(j_j, ad_j, rtol=1e-5, atol=1e-6)
    assert r0.isfinite().all()


def test_anchor_cost_and_weight_match_autograd() -> None:
    gap = torch.tensor([-0.5, -0.05, 0.0, 0.08, 0.4], dtype=torch.float64)
    for kind in ("cauchy", "l2"):
        cfg = SchurBAConfig(sigma_anchor=0.08, anchor_kind=kind, c_reproj=3.0)
        g = gap.clone().requires_grad_()
        cost, weight = anchor_cost_and_weight(g, cfg)
        grad = torch.autograd.grad(cost.sum(), g)[0]
        torch.testing.assert_close(grad, weight.detach() * gap, rtol=1e-12, atol=1e-12)


def test_laplacian_is_symmetric_psd_and_zero_on_constants() -> None:
    rng = torch.manual_seed(0)
    wx = torch.rand(2, H, W - 1, dtype=torch.float64, generator=rng)
    wy = torch.rand(2, H - 1, W, dtype=torch.float64, generator=rng)
    x = torch.randn(2, H, W, dtype=torch.float64, generator=rng)
    y = torch.randn(2, H, W, dtype=torch.float64, generator=rng)

    lx = laplacian_mv(x, wx, wy)
    ly = laplacian_mv(y, wx, wy)
    torch.testing.assert_close((x * ly).sum(), (lx * y).sum())
    assert float((x * lx).sum()) >= -1e-12
    assert float(laplacian_mv(torch.full_like(x, 3.14), wx, wy).abs().max()) < 1e-13

    diag = laplacian_diag(wx, wy)
    probe = torch.zeros_like(x)
    probe[1, 5, 7] = 1.0
    torch.testing.assert_close(laplacian_mv(probe, wx, wy)[1, 5, 7], diag[1, 5, 7])


def test_schur_stage1_recovers_corrupted_poses_and_depths() -> None:
    depth, cameras = plane_scene(views=3)
    matches = grid_matches(depth, cameras)
    grouped = group_matches(matches, 3, torch.device("cpu"))

    twist = torch.zeros(3, 6, dtype=torch.float64)
    twist[1] = torch.tensor([0.015, -0.012, 0.008, 0.04, -0.03, 0.02])
    twist[2] = torch.tensor([-0.01, 0.01, -0.005, -0.02, 0.03, -0.015])
    wrong_cams = cameras._replace(world_to_cam=se3_exp(twist) @ cameras.world_to_cam)
    x = torch.linspace(0, torch.pi, W, dtype=torch.float64)
    bumped = depth.clone()
    bumped[1] *= (0.04 * x.sin()).exp()

    cfg = SchurBAConfig(sigma_anchor=100.0, lm_iters=25)
    refined_cams, refined_depths, log = schur_pose_ba(
        wrong_cams, bumped.log(), grouped, cfg
    )
    assert log["stage1_cost_end"] < 0.05 * log["stage1_cost_start"]

    _, true_c = cameras.rotation_centre()
    _, init_c = wrong_cams.rotation_centre()
    _, ref_c = refined_cams.rotation_centre()
    init_err = float((init_c - true_c).norm(dim=-1).mean())
    ref_err = float((ref_c - true_c).norm(dim=-1).mean())
    assert ref_err < 0.2 * init_err

    vm1 = grouped[1]
    true_d1 = depth[1].log().flatten()[vm1.unique_src]
    init_d1 = bumped[1].log().flatten()[vm1.unique_src]
    ref_diff = refined_depths[1] - true_d1
    init_diff = init_d1 - true_d1
    assert float(ref_diff.abs().mean()) < 0.5 * float(init_diff.abs().mean())
    assert float((ref_diff - ref_diff.mean()).abs().mean()) < 0.05 * float(
        (init_diff - init_diff.mean()).abs().mean()
    )


def test_dense_depth_gn_recovers_bumped_depth() -> None:
    depth, cameras = plane_scene(views=3)
    matches = grid_matches(depth, cameras)
    grouped = group_matches(matches, 3, torch.device("cpu"))
    x = torch.linspace(0, torch.pi, W, dtype=torch.float64)
    bumped = depth.clone()
    bumped[1] *= (0.04 * x.sin()).exp()

    images = torch.full((3, H, W, 3), 0.5, dtype=torch.float64)
    cfg = SchurBAConfig(sigma_anchor=100.0, sigma_smooth=0.05, gn_iters=10, cg_iters=50)
    out_depth, log = dense_depth_gn(cameras, bumped.log(), images, grouped, cfg)
    assert log["stage2_cost_end"] < log["stage2_cost_start"]
    init_err = float((bumped[1].log() - depth[1].log()).abs().mean())
    ref_err = float((out_depth[1].log() - depth[1].log()).abs().mean())
    assert ref_err < 0.3 * init_err


def test_schur_ba_works_without_confidence(tmp_path: Path) -> None:
    depth, cameras = plane_scene(views=3)
    matches = grid_matches(depth, cameras)
    images_u8 = np.full((3, H, W, 3), 128, dtype=np.uint8)

    cfg = SchurBAConfig(stride=1, lm_iters=5, gn_iters=3, cg_iters=10)
    pairs = covisible_pairs(
        covisibility(depth, cameras, cfg.covis_depth), cfg.covis_min
    )
    settings = {
        k: getattr(cfg, k)
        for k in ("stride", "overlap_min", "cycle_px", "precision_min", "precision_max")
    }
    stamp = repr((sorted(settings.items()), pairs))
    cache = tmp_path / "cache.npz"
    np.savez(
        cache,
        stamp=np.array(stamp),
        seconds=0.1,
        pairs=matches.pairs.numpy(),
        counts=matches.counts.numpy(),
        source=matches.source.numpy(),
        u_j=matches.u_j.numpy(),
        precision=matches.precision.numpy(),
    )

    scene = SchurScene(cfg, depth, images_u8, cameras, cache)
    d1, c1, r1 = scene.run(1, cfg)
    d2, c2, r2 = scene.run(2, dataclasses.replace(cfg, sigma_smooth=0.02))
    assert d1.isfinite().all() and (d1 > 0).all()
    assert d2.isfinite().all() and (d2 > 0).all()
    assert c1.world_to_cam.shape == (3, 4, 4)
    assert c2.world_to_cam.shape == (3, 4, 4)
    assert r1["kept_matches"] == len(matches.source)
    assert r2["stage2_accepted"] >= 0
    assert pytest.approx(float(d1.mean())) == float(depth.mean())
