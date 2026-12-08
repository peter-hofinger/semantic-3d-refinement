import struct
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102g_gluemap_clouds import (
    extract_track_rgb,
    pose_metrics,
    qvec2rotmat,
    read_colmap_binary,
)
from experiments.scripts.e102g_gradients import (
    combined_gradient,
    multiview_gradient,
    multiview_nn_gradient,
    plane_depth_deltas,
    plane_tangent_gradients,
    tangent_gradients,
)
from experiments.scripts.e102g_normals import fit_ppd_view, gt_camera_normals
from src.refinement.normals import closer_neighbor_normals, closer_tangents


def test_closer_neighbor_normals_slanted_plane() -> None:
    h, w = 24, 32
    k = np.array([[200.0, 0.0, w / 2], [0.0, 200.0, h / 2], [0.0, 0.0, 1.0]])
    v_grid, u_grid = np.mgrid[0:h, 0:w] + 0.5
    x_dir = (u_grid - k[0, 2]) / k[0, 0]
    y_dir = (v_grid - k[1, 2]) / k[1, 1]
    # Plane n . x = d0 with n = (0.2, -0.3, -sqrt(1 - 0.13)) pointing toward camera
    n_true = np.array([0.2, -0.3, -np.sqrt(1.0 - 0.04 - 0.09)], dtype=np.float64)
    z = -2.0 / (n_true[0] * x_dir + n_true[1] * y_dir + n_true[2])
    pts = torch.from_numpy(np.stack([z * x_dir, z * y_dir, z], axis=-1)[None])
    n_est = closer_neighbor_normals(pts)[0].numpy()
    err = np.degrees(np.arccos(np.clip((n_est * n_true).sum(-1), -1.0, 1.0)))
    assert err.max() < 1e-4


def test_gt_camera_normals_masks_invalid_neighbors() -> None:
    depth = np.full((1, 8, 8), 2.0, dtype=np.float32)
    depth[0, 3, 3] = 0.0
    k = np.array([[[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]]])
    normals, usable = gt_camera_normals(depth, k)
    assert normals.shape == (1, 8, 8, 3)
    assert torch.isfinite(normals).all()
    assert not usable[0, 3, 3]
    assert usable[0, 0, 0]


def test_fit_ppd_view_recovers_log_affine() -> None:
    rng = np.random.default_rng(7)
    ref = rng.uniform(0.5, 5.0, size=(32, 32))
    a, b = 1.4, 0.25
    pred = (np.log(ref + 1.0) - b) / a
    mask = np.ones_like(ref, dtype=bool)
    fitted = fit_ppd_view(pred, ref, mask, seed=123)
    assert np.allclose(fitted, ref, rtol=1e-5, atol=1e-5)


def test_colmap_binary_round_trip(tmp_path: Path) -> None:
    (tmp_path / "cameras.bin").write_bytes(
        struct.pack("<Q", 1)
        + struct.pack("<iiQQ3d", 1, 0, 504, 378, 400.0, 252.0, 189.0)
    )
    q = np.array([1.0, 0.0, 0.0, 0.0])
    t = np.array([0.5, -0.2, 1.0])
    name = b"0000.png\x00"
    (tmp_path / "images.bin").write_bytes(
        struct.pack("<Q", 1)
        + struct.pack("<i7di", 1, *q, *t, 1)
        + name
        + struct.pack("<Q", 1)
        + struct.pack("<ddq", 10.0, 20.0, 1)
    )
    (tmp_path / "points3D.bin").write_bytes(
        struct.pack("<Q", 1)
        + struct.pack("<Q3d3Bd", 1, 1.2, -0.3, 3.4, 200, 100, 50, 0.2)
        + struct.pack("<Q2i", 1, 1, 0)
    )
    model = read_colmap_binary(tmp_path)
    assert model.cameras[1].model == "SIMPLE_PINHOLE"
    assert np.allclose(model.cameras[1].params, [400.0, 252.0, 189.0])
    assert model.images[1].name == "0000.png"
    assert np.allclose(qvec2rotmat(model.images[1].qvec), np.eye(3))
    assert np.allclose(model.xyz[0], [1.2, -0.3, 3.4])
    assert np.allclose(model.rgb[0], [200 / 255.0, 100 / 255.0, 50 / 255.0])


def test_extract_track_rgb_recovers_pixel_color(tmp_path: Path) -> None:
    (tmp_path / "cameras.bin").write_bytes(
        struct.pack("<Q", 1) + struct.pack("<iiQQ3d", 1, 0, 32, 24, 30.0, 16.0, 12.0)
    )
    q = np.array([1.0, 0.0, 0.0, 0.0])
    t = np.zeros(3)
    (tmp_path / "images.bin").write_bytes(
        struct.pack("<Q", 1)
        + struct.pack("<i7di", 1, *q, *t, 1)
        + b"0000.png\x00"
        + struct.pack("<Q", 1)
        + struct.pack("<ddq", 5.0, 7.0, 10)
    )
    (tmp_path / "points3D.bin").write_bytes(
        struct.pack("<Q", 1)
        + struct.pack("<Q3d3Bd", 10, 0.0, 0.0, 1.0, 0, 0, 0, 0.0)
        + struct.pack("<Q2i", 1, 1, 0)
    )
    model = read_colmap_binary(tmp_path)
    imgs = np.zeros((1, 24, 32, 3), dtype=np.uint8)
    imgs[0, 7, 5] = (120, 45, 210)
    rgb = extract_track_rgb(model, imgs)
    assert np.allclose(rgb[0], [120 / 255.0, 45 / 255.0, 210 / 255.0])


def test_tangent_gradients_zero_on_plane_and_match_finite_diff() -> None:
    h, w = 16, 20
    k = np.array([[150.0, 0.0, w / 2], [0.0, 150.0, h / 2], [0.0, 0.0, 1.0]])
    v_grid, u_grid = np.mgrid[0:h, 0:w] + 0.5
    x_dir = (u_grid - k[0, 2]) / k[0, 0]
    y_dir = (v_grid - k[1, 2]) / k[1, 1]
    rays_cam = torch.from_numpy(
        np.stack([x_dir, y_dir, np.ones_like(x_dir)], axis=-1)[None]
    )
    n_true = np.array([0.15, -0.25, -np.sqrt(1.0 - 0.15**2 - 0.25**2)])
    z = -2.5 / (n_true[0] * x_dir + n_true[1] * y_dir + n_true[2])
    depth = torch.from_numpy(z[None])
    normals = torch.from_numpy(np.broadcast_to(n_true, (1, h, w, 3)).copy())

    gx0, gy0 = tangent_gradients(depth, rays_cam, normals)
    assert gx0.abs().max() < 1e-10
    assert gy0.abs().max() < 1e-10

    rng = np.random.default_rng(11)
    d_pert = depth + torch.from_numpy(rng.normal(0.0, 0.03, size=depth.shape))
    gx, gy = tangent_gradients(d_pert, rays_cam, normals)

    eps = 1e-6
    for i, j in ((5, 7), (9, 12)):
        d_p = d_pert.clone()
        d_m = d_pert.clone()
        d_p[0, i, j] += eps
        d_m[0, i, j] -= eps
        tx_p, ty_p = closer_tangents(d_p[..., None] * rays_cam)
        tx_m, ty_m = closer_tangents(d_m[..., None] * rays_cam)
        lx_p = 0.5 * ((normals * tx_p).sum(-1) / tx_p.norm(dim=-1)).square().sum()
        lx_m = 0.5 * ((normals * tx_m).sum(-1) / tx_m.norm(dim=-1)).square().sum()
        ly_p = 0.5 * ((normals * ty_p).sum(-1) / ty_p.norm(dim=-1)).square().sum()
        ly_m = 0.5 * ((normals * ty_m).sum(-1) / ty_m.norm(dim=-1)).square().sum()
        assert np.isclose(
            gx[0, i, j].item(), (lx_p - lx_m).item() / (2 * eps), atol=1e-6
        )
        assert np.isclose(
            gy[0, i, j].item(), (ly_p - ly_m).item() / (2 * eps), atol=1e-6
        )


def test_multiview_gradient_matches_naive_loop_and_recovers_shift() -> None:
    v_cnt, h, w = 3, 18, 22
    k_np = np.array([[40.0, 0.0, w / 2], [0.0, 40.0, h / 2], [0.0, 0.0, 1.0]])
    v_g, u_g = np.mgrid[0:h, 0:w].astype(np.float64)
    cam_dirs = np.stack(
        [
            (u_g - k_np[0, 2]) / k_np[0, 0],
            (v_g - k_np[1, 2]) / k_np[1, 1],
            np.ones_like(u_g),
        ],
        axis=-1,
    )
    centers = np.array([[-0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    rots = np.broadcast_to(np.eye(3), (v_cnt, 3, 3)).copy()
    # Flat wall at world Z = 3.0, perturb view 1 by +0.15 m
    depth = np.full((v_cnt, h, w), 3.0, dtype=np.float64)
    depth[1] = 3.15
    rays_w = np.broadcast_to(cam_dirs[None], (v_cnt, h, w, 3)).copy()
    k_all = np.broadcast_to(k_np[None], (v_cnt, 3, 3)).copy()

    g_mv, hit = multiview_gradient(
        torch.from_numpy(depth),
        torch.from_numpy(rays_w),
        torch.from_numpy(centers),
        torch.from_numpy(rots),
        torch.from_numpy(k_all),
    )

    # Naive Python reference
    ref = np.full((v_cnt, h, w), np.nan, dtype=np.float64)
    for s in range(v_cnt):
        xw = centers[s] + depth[s, ..., None] * rays_w[s]
        for t in range(v_cnt):
            if s == t:
                continue
            pc = (xw.reshape(-1, 3) - centers[t]) @ rots[t]
            for pt in pc:
                z = pt[2]
                if z <= 1e-4:
                    continue
                u = round(float(k_all[t, 0, 0] * pt[0] / z + k_all[t, 0, 2]))
                v = round(float(k_all[t, 1, 1] * pt[1] / z + k_all[t, 1, 2]))
                if 0 <= u < w and 0 <= v < h:
                    diff = depth[t, v, u] - z
                    if np.isnan(ref[t, v, u]) or abs(diff) < abs(ref[t, v, u]):
                        ref[t, v, u] = diff
    ref_hit = ~np.isnan(ref)
    ref_filled = np.nan_to_num(ref, nan=0.0)
    assert np.array_equal(hit.numpy(), ref_hit)
    assert np.allclose(g_mv.numpy(), ref_filled, atol=1e-12)
    # Interior hit pixels of perturbed view 1 should report +0.15 m nudge
    assert np.allclose(g_mv[1, hit[1]].numpy(), 0.15, atol=1e-12)


def test_combined_gradient_pins_top_half() -> None:
    rng = np.random.default_rng(5)
    shape = (2, 10, 12)
    gx = rng.normal(size=shape)
    gy = rng.normal(size=shape)
    g_mv = rng.normal(scale=0.05, size=shape)
    conf = rng.uniform(0.0, 1.0, size=shape)
    hit = np.ones(shape, dtype=bool)
    g_comb, pinned, lam = combined_gradient(gx, gy, g_mv, conf, hit, pin_fraction=0.5)
    assert pinned.sum() == conf.size // 2
    assert np.all(g_comb[pinned] == 0.0)
    assert np.allclose(g_comb[~pinned], (g_mv + lam * (gx + gy))[~pinned])


def test_multiview_nn_gradient_same_view_zero_and_ray_projection() -> None:
    # View 0: dense 1 cm grid at z=2.0 -> same-view NN is <= 0.01 m
    # View 1: single far-off cluster except one point close to view 0's (0, 0, 2.0)
    v_cnt, h, w = 2, 4, 4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.zeros((v_cnt, h, w, 3), dtype=np.float64)
    rays = np.zeros((v_cnt, h, w, 3), dtype=np.float64)
    rays[..., 2] = 1.0  # rays along +z
    # View 0: tightly spaced 1 cm grid at z=2.0
    pts[0, :, :, 0] = xx * 0.01
    pts[0, :, :, 1] = yy * 0.01
    pts[0, :, :, 2] = 2.0
    # View 1: 1.0 m grid at z=5.0, except (0, 0) at 4 mm in front of view 0 (0, 0)
    pts[1, :, :, 0] = xx * 1.0 + 10.0
    pts[1, :, :, 1] = yy * 1.0 + 10.0
    pts[1, :, :, 2] = 5.0
    pts[1, 0, 0] = np.array([0.001, 0.002, 1.996])

    g_nn, other_view = multiview_nn_gradient(pts, rays)
    # View 0 (0, 0) has NN in view 1 (dist ~0.0046 < 0.01): g_nn = 2.0 - 1.996 = +0.004
    assert other_view[0, 0, 0]
    assert np.isclose(g_nn[0, 0, 0], 0.004, atol=1e-12)
    # View 1 (0, 0) has NN at view 0 (0, 0): g_nn = 1.996 - 2.0 = -0.004
    assert other_view[1, 0, 0]
    assert np.isclose(g_nn[1, 0, 0], -0.004, atol=1e-12)
    # Updating along -g_nn makes (pts_new - pts_nn) orthogonal to ray
    pts_new = pts[0, 0, 0] - g_nn[0, 0, 0] * rays[0, 0, 0]
    assert np.isclose(np.dot(pts_new - pts[1, 0, 0], rays[0, 0, 0]), 0.0, atol=1e-12)
    # Other view 0 pixels (e.g. (3, 3)) have same-view NN at 0.01 m -> zero gradient
    assert not other_view[0, 3, 3]
    assert g_nn[0, 3, 3] == 0.0


def test_plane_tangent_gradients_scale_with_depth_and_match_finite_diff() -> None:
    h, w = 14, 18
    k = np.array([[150.0, 0.0, w / 2], [0.0, 150.0, h / 2], [0.0, 0.0, 1.0]])
    v_grid, u_grid = np.mgrid[0:h, 0:w] + 0.5
    x_dir = (u_grid - k[0, 2]) / k[0, 0]
    y_dir = (v_grid - k[1, 2]) / k[1, 1]
    rays_cam = torch.from_numpy(
        np.stack([x_dir, y_dir, np.ones_like(x_dir)], axis=-1)[None]
    )
    n_true = np.array([0.1, -0.2, -np.sqrt(1.0 - 0.1**2 - 0.2**2)])
    z = -2.0 / (n_true[0] * x_dir + n_true[1] * y_dir + n_true[2])
    depth = torch.from_numpy(z[None])
    normals = torch.from_numpy(np.broadcast_to(n_true, (1, h, w, 3)).copy())

    gx0, gy0 = plane_tangent_gradients(depth, rays_cam, normals)
    assert gx0.abs().max() < 1e-12
    assert gy0.abs().max() < 1e-12

    rng = np.random.default_rng(19)
    d_pert = depth * torch.from_numpy(1.0 + rng.normal(0.0, 0.02, size=depth.shape))
    gx1, gy1 = plane_tangent_gradients(d_pert, rays_cam, normals)
    # Scaling D -> 3 * D keeps shape fixed, so E_plane scales by 9 -> ∂E/∂D by 3
    gx3, gy3 = plane_tangent_gradients(3.0 * d_pert, rays_cam, normals)
    assert torch.allclose(gx3, 3.0 * gx1, rtol=1e-10, atol=1e-12)
    assert torch.allclose(gy3, 3.0 * gy1, rtol=1e-10, atol=1e-12)

    eps = 1e-6
    d_p, d_m = d_pert.clone(), d_pert.clone()
    d_p[0, 5, 7] += eps
    d_m[0, 5, 7] -= eps
    tx_p, ty_p = closer_tangents(d_p[..., None] * rays_cam)
    tx_m, ty_m = closer_tangents(d_m[..., None] * rays_cam)
    lx_p = 0.5 * (normals * tx_p).sum(-1).square().sum()
    lx_m = 0.5 * (normals * tx_m).sum(-1).square().sum()
    ly_p = 0.5 * (normals * ty_p).sum(-1).square().sum()
    ly_m = 0.5 * (normals * ty_m).sum(-1).square().sum()
    assert np.isclose(gx1[0, 5, 7].item(), (lx_p - lx_m).item() / (2 * eps), atol=1e-6)
    assert np.isclose(gy1[0, 5, 7].item(), (ly_p - ly_m).item() / (2 * eps), atol=1e-6)


def test_plane_depth_deltas_exact_perpendicular_and_grazing_gate() -> None:
    h, w = 12, 16
    k = np.array([[120.0, 0.0, w / 2], [0.0, 120.0, h / 2], [0.0, 0.0, 1.0]])
    v_grid, u_grid = np.mgrid[0:h, 0:w] + 0.5
    x_dir = (u_grid - k[0, 2]) / k[0, 0]
    y_dir = (v_grid - k[1, 2]) / k[1, 1]
    rays_cam = torch.from_numpy(
        np.stack([x_dir, y_dir, np.ones_like(x_dir)], axis=-1)[None]
    )
    n_true = np.array([0.15, -0.2, -np.sqrt(1.0 - 0.15**2 - 0.2**2)])
    z = -2.5 / (n_true[0] * x_dir + n_true[1] * y_dir + n_true[2])
    depth = torch.from_numpy(z[None])
    normals = torch.from_numpy(np.broadcast_to(n_true, (1, h, w, 3)).copy())

    dx0, dy0, valid0 = plane_depth_deltas(depth, rays_cam, normals)
    assert valid0.all()
    assert dx0.abs().max() < 1e-12
    assert dy0.abs().max() < 1e-12

    # Perturb border (0, 0) (forward neighbors) and interior (5, 7) (backward)
    d_pert = depth.clone()
    eps_border, eps_int = 0.03, -0.025
    d_pert[0, 0, 0] += eps_border
    d_pert[0, 5, 7] += eps_int
    dx, dy, _ = plane_depth_deltas(d_pert, rays_cam, normals)
    assert np.isclose(dx[0, 0, 0].item(), eps_border, atol=1e-10)
    assert np.isclose(dy[0, 0, 0].item(), eps_border, atol=1e-10)
    assert np.isclose(dx[0, 5, 7].item(), eps_int, atol=1e-10)
    assert np.isclose(dy[0, 5, 7].item(), eps_int, atol=1e-10)

    # Moving D by -dx puts pixel (5, 7) back on its neighbor's target plane
    pts_new = (d_pert[0, 5, 7] - dx[0, 5, 7]) * rays_cam[0, 5, 7]
    pts_nb = d_pert[0, 5, 6] * rays_cam[0, 5, 6]
    assert torch.isclose(
        ((pts_new - pts_nb) * normals[0, 5, 7]).sum(),
        torch.tensor(0.0, dtype=torch.float64),
        atol=1e-12,
    )

    # Grazing normal (orthogonal to ray at (3, 4)) gets gated to 0
    normals_graz = normals.clone()
    r = rays_cam[0, 3, 4]
    n_g = torch.tensor([r[2], 0.0, -r[0]], dtype=torch.float64)
    normals_graz[0, 3, 4] = n_g / n_g.norm()
    dx_g, dy_g, valid_g = plane_depth_deltas(d_pert, rays_cam, normals_graz)
    assert not valid_g[0, 3, 4]
    assert dx_g[0, 3, 4] == 0.0
    assert dy_g[0, 3, 4] == 0.0


def test_pose_metrics_recovers_sim3() -> None:
    rng = np.random.default_rng(42)
    gt = np.zeros((5, 4, 4), dtype=np.float64)
    gt[:, 3, 3] = 1.0
    for i in range(5):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        gt[i, :3, :3] = q
        gt[i, :3, 3] = rng.normal(size=3)
    s_true = 2.3
    r_true, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(r_true) < 0:
        r_true[:, 0] *= -1
    t_true = np.array([0.4, -1.1, 0.7])
    pred = np.zeros_like(gt)
    pred[:, 3, 3] = 1.0
    for i in range(5):
        pred[i, :3, :3] = r_true.T @ gt[i, :3, :3]
        pred[i, :3, 3] = (gt[i, :3, 3] - t_true) @ r_true / s_true
    rmse, med, rot_err, (s, r, t) = pose_metrics(pred, gt)
    assert rmse < 1e-10
    assert med < 1e-10
    assert rot_err < 1e-10
    angle = 1e-4  # one of the five cameras turned about its own axis
    cos, sin = np.cos(angle), np.sin(angle)
    pred[0, :3, :3] = pred[0, :3, :3] @ [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]
    assert abs(pose_metrics(pred, gt)[2] - np.degrees(angle) / 5) < 1e-10
    assert np.isclose(s, s_true)
    assert np.allclose(r, r_true)
    assert np.allclose(t, t_true)
