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
from experiments.scripts.e102g_normals import fit_ppd_view, gt_camera_normals
from src.refinement.normals import closer_neighbor_normals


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
    assert np.isclose(s, s_true)
    assert np.allclose(r, r_true)
    assert np.allclose(t, t_true)
