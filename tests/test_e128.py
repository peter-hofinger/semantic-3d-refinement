"""E128's helpers: the batched pinhole fit, the fitted edge prior, the arms' config."""

from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e128_helpers import (
    arms,
    fast_rig,
    paired,
    scorer,
    sharp_prior,
)
from src.evaluation.labeled import align_output, ground_truth_cloud, surface_metrics
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras, lift
from src.refinement.multiview import fit_pinhole


def test_batched_pinhole_fit_equals_the_per_view_fit() -> None:
    rng = np.random.default_rng(0)
    h, w = 24, 32
    pose = np.tile(np.eye(4), (2, 1, 1))
    c, s = np.cos(0.4), np.sin(0.4)
    pose[1, :3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    local = np.stack([(u - 15) / 30, (v - 12) / 31, np.ones_like(u)], -1)
    local = local + 0.01 * rng.normal(size=(2, h, w, 3))
    rays = np.einsum("nij,nhwj->nhwi", pose[:, :3, :3], local)
    origins = rng.normal(size=(2, h, w, 3)) * 0.01
    geometry = Geometry(
        depth=np.full((2, h, w), 2.0, np.float32),
        confidence=np.ones((2, h, w), np.float32),
        intrinsics=np.tile(np.eye(3, dtype=np.float32), (2, 1, 1)),
        cam_to_world=pose.astype(np.float32),
        ray_origins=origins.astype(np.float32),
        ray_directions=rays.astype(np.float32),
    )
    _, k, pose_back = fast_rig(geometry, "cpu")
    torch.testing.assert_close(
        torch.linalg.inv(pose_back)[:, :3, :3],
        torch.from_numpy(pose[:, :3, :3]).float(),
    )
    for view in range(2):
        ray_map = np.concatenate(
            [geometry.ray_origins[view], geometry.ray_directions[view]], -1
        ).astype(np.float64)
        expected = fit_pinhole(ray_map, geometry.cam_to_world[view, :3, :3])[1]
        np.testing.assert_allclose(k[view], expected, rtol=1e-5, atol=1e-4)


def test_edge_prior_undoes_scale_and_shift_despite_outliers() -> None:
    generator = torch.Generator().manual_seed(0)
    depth = 1 + 3 * torch.rand(2, 20, 30, generator=generator)
    blurred = depth.clone()
    blurred[:, :, 14:16] = 10.0
    found = sharp_prior(7.0 / depth + 2.0, blurred)
    torch.testing.assert_close(found, depth, rtol=2e-3, atol=0)


def test_arms_inherit_and_merge() -> None:
    table = arms(Path("configs/e128.yaml"), ["base", "grid16_flat"])
    assert (table["base"].matcher, table["base"].size) == ("pairwise", 800)
    flat = table["grid16_flat"]
    assert (flat.solver, flat.stride, flat.last) == ("grid", 8, 4)
    assert flat.cfg == (("sigma_image", 1000.0),)


def test_paired_summary_counts_wins() -> None:
    rows = [{"a": 2.0, "b": 1.0}, {"a": 3.0, "b": 3.5}, {"a": 4.0, "b": 3.0}]
    assert "better on 2 of 3" in paired(rows, "b", "a")


def test_score_is_the_protocols_chamfer_on_every_pixel() -> None:
    h, w = 24, 32
    rng = np.random.default_rng(0)
    k = np.tile(
        np.array([[30, 0, 15.5], [0, 30, 11.5], [0, 0, 1]], np.float32), (2, 1, 1)
    )
    pose = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    pose[1, 0, 3] = 0.3
    depth = (2 + rng.random((2, h, w))).astype(np.float32)
    images = np.zeros((2, h, w, 3), np.uint8)
    views = Views("scene", ["a", "b"], images, k, pose)
    truth = GroundTruth(np.zeros((2, h, w), np.int32), depth, {0: "wall"})
    score = scorer(views, truth)
    # The views count pixel centers from 0.5, the refiner from 0.
    centered = torch.from_numpy(k).clone()
    centered[:, :2, 2] -= 0.5
    rig = Cameras(centered, torch.linalg.inv(torch.from_numpy(pose)))
    assert score(rig, torch.from_numpy(depth)) < 1e-3
    # Scale is gauge: cameras and depth of twice the size are the same surface.
    twice = rig.world_to_cam.clone()
    twice[:, :3, 3] *= 2
    assert score(Cameras(rig.k, twice), 2 * torch.from_numpy(depth)) < 1e-3
    noisy = depth + 0.05 * rng.normal(size=depth.shape).astype(np.float32)
    cloud = ground_truth_cloud(depth, truth.instance_ids, truth.classes, k, pose)
    points = lift(torch.from_numpy(noisy), rig).double().numpy()
    expected = surface_metrics(align_output(cloud, points)[0], cloud, ["wall"])
    np.testing.assert_allclose(
        score(rig, torch.from_numpy(noisy)), expected["chamfer_cm"], rtol=1e-6
    )
