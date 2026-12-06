import dataclasses

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from src.refinement.photo_ba import (
    BAInputs,
    PhotoBAConfig,
    apply_pose_update,
    camera_points,
    edge_energy,
    inverse_depth_planes,
    log_range,
    photometric_energy,
    refine,
    rodrigues,
    scale_focal,
    scale_intrinsics,
    segment_table,
    snap_edges,
    source_views,
    tangent_energy,
)

H, W, FOCAL, PLANE = 40, 48, 60.0, 2.0


def pinholes(n: int) -> torch.Tensor:
    return torch.tensor(
        [[FOCAL, 0, (W - 1) / 2], [0, FOCAL, (H - 1) / 2], [0, 0, 1]]
    ).repeat(n, 1, 1)


def sideways(offsets: list[float]) -> torch.Tensor:
    """Cameras with identity rotation at x = offsets."""
    poses = torch.eye(4).repeat(len(offsets), 1, 1)
    poses[:, 0, 3] = torch.tensor(offsets)
    return poses


def texture(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A smooth analytic texture on the plane, in [0, 1]."""
    return (
        0.5
        + 0.2 * torch.sin(23 * x + 0.5)
        + 0.2 * torch.sin(17 * y + 1.0)
        + 0.1 * torch.sin(11 * (x + y))
    )


def plane_scene(offsets: list[float]) -> BAInputs:
    """Views of the textured plane z = PLANE, rendered exactly (no interpolation)."""
    n = len(offsets)
    v, u = torch.meshgrid(
        torch.arange(H).float(), torch.arange(W).float(), indexing="ij"
    )
    x = (u - (W - 1) / 2) / FOCAL * PLANE
    y = (v - (H - 1) / 2) / FOCAL * PLANE
    gray = torch.stack([texture(x + o, y) for o in offsets])
    normals = torch.zeros(n, H, W, 3)
    normals[..., 2] = -1.0
    return BAInputs(
        depth=torch.full((n, H, W), PLANE),
        confidence=torch.full((n, H, W), 10.0),
        k=pinholes(n),
        cam_to_world=sideways(offsets),
        gray=gray,
        normals=normals,
        prior_depth=torch.full((n, H, W), 3.0),
        segments=torch.zeros(n, H, W, dtype=torch.int64),
    )


def frozen(**overrides: float | bool | tuple) -> PhotoBAConfig:
    """A config whose learning rates are zero unless overridden."""
    base = {
        "levels": (1,),
        "n_src": 2,
        "lr_pose": 0.0,
        "lr_focal": 0.0,
        "lr_depth": 0.0,
        "lr_dense": 0.0,
        "lr_edge": 0.0,
        "edge": False,
    }
    return PhotoBAConfig(**(base | overrides))


def test_rodrigues_matches_scipy_and_is_identity_at_zero() -> None:
    omega = torch.randn(5, 3, generator=torch.Generator().manual_seed(0)).double()
    expected = Rotation.from_rotvec(omega.numpy()).as_matrix()
    assert np.allclose(rodrigues(omega).numpy(), expected, atol=1e-12)
    assert torch.equal(rodrigues(torch.zeros(2, 3)), torch.eye(3).repeat(2, 1, 1))


def test_zero_update_keeps_cameras() -> None:
    poses = sideways([0.0, 0.3])
    assert torch.equal(apply_pose_update(poses, torch.zeros(2, 6)), poses)
    k = pinholes(2)
    assert torch.equal(scale_focal(k, torch.zeros(1)), k)
    scaled = scale_focal(k, torch.tensor([np.log(2.0)]))
    assert torch.allclose(scaled[:, [0, 1], [0, 1]], 2 * k[:, [0, 1], [0, 1]])
    assert torch.equal(scaled[:, :, 2], k[:, :, 2])


def test_pose_update_is_right_multiplied() -> None:
    """A translation update moves the camera along its own axes."""
    rotation = torch.from_numpy(
        Rotation.from_euler("y", 90, degrees=True).as_matrix()
    ).float()
    poses = torch.eye(4).repeat(1, 1, 1)
    poses[0, :3, :3] = rotation
    moved = apply_pose_update(poses, torch.tensor([[0.0, 0, 0, 0, 0, 1.0]]))
    assert torch.allclose(moved[0, :3, 3], rotation @ torch.tensor([0.0, 0, 1.0]))


def test_pooled_pinhole_sees_the_pooled_pixel_centre() -> None:
    """A 2 x 2 pooled pixel looks along the ray of the centre of its four pixels."""
    k = pinholes(1)
    pooled = camera_points(torch.ones(1, H // 2, W // 2), scale_intrinsics(k, 2))
    full = camera_points(torch.ones(1, H, W), k)
    centre = full.reshape(1, H // 2, 2, W // 2, 2, 3).mean((2, 4))
    assert torch.allclose(pooled, centre, atol=1e-6)


def test_photometric_energy_is_lowest_at_the_truth() -> None:
    scene = plane_scene([0.0, 0.1, 0.2])
    src = torch.tensor([[1, 2], [0, 2], [1, 0]])

    def energy(depth: torch.Tensor, poses: torch.Tensor) -> float:
        return float(photometric_energy(depth, scene.k, poses, scene.gray, src, 0.5))

    truth = energy(scene.depth, scene.cam_to_world)
    assert truth < 0.35  # the rest is pixels out of view, which cost 1
    assert energy(scene.depth * 1.1, scene.cam_to_world) > truth + 0.05
    assert energy(scene.depth, sideways([0.0, 0.13, 0.2])) > truth + 0.05


def test_out_of_view_pixels_cost_one() -> None:
    scene = plane_scene([0.0, 5.0])  # the second camera sees none of the first's points
    far = photometric_energy(
        scene.depth,
        scene.k,
        scene.cam_to_world,
        scene.gray,
        torch.tensor([[1], [0]]),
        0.5,
    )
    assert float(far) == pytest.approx(1.0, abs=1e-6)


def test_refine_recovers_a_depth_scale_error() -> None:
    scene = plane_scene([0.0, 0.1, 0.2])
    bad = dataclasses.replace(scene, depth=scene.depth * 1.15)
    cfg = frozen(steps=200, lr_depth=1e-2, w_prior=0.0, w_tan=0.0)
    result = refine(bad, cfg)
    assert float((result.depth / PLANE - 1).abs().median()) < 0.01
    assert result.log["photo_final"] < result.log["photo_raw"]


def test_refine_lowers_the_energy_of_a_wrong_pose() -> None:
    scene = plane_scene([0.0, 0.1, 0.2])
    bad = dataclasses.replace(scene, cam_to_world=sideways([0.0, 0.13, 0.2]))
    result = refine(bad, frozen(steps=300, lr_pose=2e-3, w_tan=0.0))
    assert result.log["photo_final"] < 0.5 * result.log["photo_raw"]
    assert not torch.equal(result.cam_to_world, bad.cam_to_world)


def test_zero_learning_rates_return_the_backbone() -> None:
    scene = plane_scene([0.0, 0.1, 0.2])
    result = refine(scene, frozen(steps=3))
    assert torch.equal(result.depth, scene.depth)
    assert torch.equal(result.cam_to_world, scene.cam_to_world)
    assert torch.equal(result.k, scene.k)


def test_refine_is_finite_with_every_term_on() -> None:
    scene = plane_scene([0.0, 0.1, 0.2])
    cfg = PhotoBAConfig(levels=(2, 1), steps=3, min_segment=50, n_src=2)
    result = refine(scene, cfg)
    assert torch.isfinite(result.depth).all()
    assert result.depth.min() >= cfg.depth_range[0]


def test_inputs_contract_rejects_non_unit_normals() -> None:
    scene = plane_scene([0.0, 0.1])
    with pytest.raises(AssertionError):
        dataclasses.replace(scene, normals=scene.normals * 2)


def tilted_plane() -> tuple[torch.Tensor, torch.Tensor]:
    """Depth of the plane z = 2 + 0.3 x (camera frame) and its unit normal."""
    u = torch.arange(W).float().expand(H, W)
    r = (u - (W - 1) / 2) / FOCAL
    depth = (PLANE / (1 - 0.3 * r))[None]
    normal = torch.tensor([0.3, 0.0, -1.0])
    return depth, (normal / normal.norm()).expand(1, H, W, 3)


def test_tangent_energy_is_zero_for_the_true_normal_and_ignores_scale() -> None:
    depth, normal = tilted_plane()
    k = pinholes(1)
    smooth = torch.ones(1, H, W - 1), torch.ones(1, H - 1, W)
    right = tangent_energy(depth, k, normal, *smooth)
    assert float(right) < 1e-10
    assert float(tangent_energy(3 * depth, k, normal, *smooth)) == pytest.approx(
        float(right), abs=1e-10
    )
    flat = torch.zeros_like(normal)
    flat[..., 2] = -1.0
    assert float(tangent_energy(depth, k, flat, *smooth)) > 0.01


def test_edge_energy_closed_form() -> None:
    log_depth = torch.zeros(1, 2, 2)
    target = torch.zeros(1, 2, 2)
    target[0, 0, 0] = 0.1
    mask = torch.zeros(1, 2, 2)
    mask[0, 0, 0] = 1.0
    assert float(edge_energy(log_depth, target, mask, 0.02)) == pytest.approx(
        0.1**2 / (2 * 0.02**2) / 4
    )
    assert float(edge_energy(log_depth, target, torch.zeros(1, 2, 2), 0.02)) == 0.0


def step_edge() -> tuple[torch.Tensor, torch.Tensor]:
    """A blurred depth step (1 m | 2 m) at column 20 and a sharp monocular one."""
    depth = torch.ones(1, 30, 40)
    depth[..., 20:] = 2.0
    depth[..., 19] = 1.3
    depth[..., 20] = 1.6
    prior = 3 * torch.ones(1, 30, 40)
    prior[..., 20:] = 6.0
    return depth, prior


def test_snapping_puts_ramp_pixels_on_their_own_surface() -> None:
    depth, prior = step_edge()
    out = snap_edges(depth, prior, torch.full_like(depth, 10.0), PhotoBAConfig())
    assert torch.allclose(out[..., 19], torch.ones(1, 30), atol=1e-4)
    assert torch.allclose(out[..., 20], 2 * torch.ones(1, 30), atol=1e-4)
    far = torch.ones(1, 30, 40, dtype=torch.bool)
    far[..., 15:25] = False
    assert torch.equal(out[far], depth[far])


def test_snapping_leaves_a_smooth_surface_alone() -> None:
    depth = 2 + 0.01 * torch.arange(40.0).expand(1, 30, 40)
    out = snap_edges(depth, depth * 3, torch.full_like(depth, 10.0), PhotoBAConfig())
    assert torch.equal(out, depth)


def test_log_range_and_planes_on_a_step() -> None:
    depth, _ = step_edge()
    assert float(log_range(depth)[0, 5, 5]) == 0.0
    assert float(log_range(depth)[0, 5, 19]) > 0.1
    su, _, rho = inverse_depth_planes(depth).unbind(1)
    assert float(rho[0, 5, 5]) == 1.0
    assert float(su[0, 5, 5]) == 0.0
    assert float(su[0, 5, 25]) == 0.0


def test_source_views_skip_the_camera_that_looks_away() -> None:
    scene = plane_scene([0.0, 0.1, 0.2, 0.3, 0.0])
    poses = scene.cam_to_world.clone()
    poses[4, :3, :3] = torch.from_numpy(
        Rotation.from_euler("y", 180, degrees=True).as_matrix()
    ).float()
    src = source_views(scene.depth, scene.k, poses, 3)
    assert src.shape == (5, 3)
    for view in range(4):
        assert 4 not in src[view].tolist()
    for view in range(5):
        assert view not in src[view].tolist()


def test_segment_table_numbers_big_segments_and_shares_the_rest() -> None:
    ids = torch.zeros(2, 20, 30, dtype=torch.int64)
    ids[0, 10:] = 5  # 300 px of 5, 300 of 0
    ids[0, :2, :25] = 7  # 50 px: too small, takes the view's rest index
    table = segment_table(ids, 200)
    assert table[0, 10, 0] == 2 and table[0, 5, 29] == 1 and table[0, 0, 0] == 0
    assert (table[1] == 4).all()
    assert int(table.max()) + 1 == 5
