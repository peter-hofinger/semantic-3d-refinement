import numpy as np

from src.backbone.loopmap import to_geometry

H, W = 24, 32


def pinhole() -> tuple[np.ndarray, np.ndarray]:
    """Two views: LoopMap-style intrinsics (first centre at 0) and a rotated pose."""
    k = np.array([[30.0, 0, 15.5], [0, 31.0, 11.5], [0, 0, 1]])
    c, s = np.cos(0.3), np.sin(0.3)
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    pose[:3, 3] = [0.4, -0.2, 1.0]
    return np.stack([k, k]), np.stack([np.eye(4), pose])


def test_points_match_loopmap_unprojection() -> None:
    k, pose = pinhole()
    depth = np.random.default_rng(0).uniform(1, 3, (2, H, W)).astype(np.float32)
    geometry = to_geometry(depth, k, pose, (H, W))
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    camera = np.stack([(u - 15.5) / 30, (v - 11.5) / 31, np.ones_like(u)], axis=-1)
    expected = np.einsum("nij,nhwj->nhwi", pose[:, :3, :3], camera * depth[..., None])
    expected += pose[:, None, None, :3, 3]
    from_rays = geometry.ray_origins + depth[..., None] * geometry.ray_directions
    np.testing.assert_allclose(geometry.world_points(), expected, atol=1e-5)
    np.testing.assert_allclose(from_rays, expected, atol=1e-5)


def test_resized_grid_keeps_the_plane_and_the_field_of_view() -> None:
    k, pose = pinhole()
    depth = np.full((2, H, W), 2.0, dtype=np.float32)
    geometry = to_geometry(depth, k, pose[[0, 0]], (3 * H, 3 * W))
    points = geometry.world_points()
    np.testing.assert_allclose(points[..., 2], 2.0)
    # the image's left edge sees the same ray at either resolution
    np.testing.assert_allclose(
        points[0, 0, 0, 0], 2.0 * (-0.5 + 0.5 / 3 - 15.5) / 30, rtol=1e-6
    )
