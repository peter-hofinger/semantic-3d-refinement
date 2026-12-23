"""The entrypoint on a rendered room: labels, the filter's subset, and the files."""

import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src import panoptic_surface as p
from src.geometry import Geometry
from src.loaders import Views
from src.refinement.cameras import lift
from src.segmentation.associate import ID_STRIDE
from src.segmentation.base import NO_INSTANCE, Segmentation

VIEWS, HEIGHT, WIDTH = 4, 60, 80
FLOOR, WALL, BOX = 0.45, 2.0, 1.2  # m below, ahead, ahead
CFG = p.Settings.load()


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests must pass, and mean the same, without a GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def room() -> tuple[Views, Geometry, np.ndarray]:
    """A box before a wall on a floor, four cameras side by side; and what is where."""
    k = np.array([[75, 0, WIDTH / 2], [0, 75, HEIGHT / 2], [0, 0, 1]], np.float32)
    pose = np.tile(np.eye(4, dtype=np.float32), (VIEWS, 1, 1))
    pose[:, 0, 3] = np.linspace(-0.15, 0.15, VIEWS)
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    x, y = (u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]
    floor = np.where(y > 0, FLOOR / np.maximum(y, 1e-6), 1e9)
    depth = np.tile(np.minimum(floor, WALL), (VIEWS, 1, 1))
    what = np.tile((floor < WALL).astype(int), (VIEWS, 1, 1))  # wall 0, floor 1
    box = (np.abs(x * BOX + pose[:, 0, 3, None, None]) < 0.25) & (np.abs(y) < 0.2)
    depth[box], what[box] = BOX, 2
    k = np.tile(k, (VIEWS, 1, 1))
    images = np.random.default_rng(0).integers(0, 255, (*depth.shape, 3), np.uint8)
    geometry = Geometry(depth.astype(np.float32), np.ones_like(depth), k, pose)
    names = [str(i) for i in range(VIEWS)]
    return Views("room", names, images, k, pose), geometry, what


def masks(what: np.ndarray) -> Segmentation:
    """The true masks linked, but half of the floor is masked in no view."""
    ids = what.astype(np.int32)
    ids[(what == 1) & (np.arange(WIDTH) > WIDTH // 2)] = NO_INSTANCE
    return Segmentation(
        ids, {0: "wall", 1: "floor", 2: "box"}, {0: 1.0, 1: 1.0, 2: 0.8}
    )


def test_every_pixel_gets_its_label_and_the_bare_floor_is_filled() -> None:
    views, geometry, what = room()
    out = p.panoptic_surface(views.images, geometry, masks(what), CFG)
    seg = out.segmentation
    found = np.vectorize({**seg.classes, NO_INSTANCE: ""}.get)(seg.instance_ids)
    true = np.array(["wall", "floor", "box"])[what]
    assert (found == true).mean() > 0.98
    assert (found[true == "floor"] == "floor").mean() > 0.95
    box = next(i for i, c in seg.classes.items() if c == "box")
    assert seg.scores[box] == pytest.approx(0.8)
    assert out.keep.all()
    np.testing.assert_allclose(out.points, geometry.world_points(), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(out.normals, axis=-1), 1)
    assert len(out.cloud(views.images)) == what.size


def test_the_filter_drops_points_and_never_moves_or_relabels_one() -> None:
    views, geometry, what = room()
    geometry.depth[0, 10:12, 10:12] = 0.7  # a speck in the air
    full, clean = (
        p.panoptic_surface(views.images, geometry, masks(what), CFG, filter_visible=f)
        for f in (False, True)
    )
    assert not clean.keep[0, 10:12, 10:12].any()
    assert 0.7 < clean.keep.mean() < 1
    np.testing.assert_array_equal(full.points, clean.points)
    np.testing.assert_array_equal(
        full.segmentation.instance_ids, clean.segmentation.instance_ids
    )
    assert len(clean.cloud(views.images)) == clean.keep.sum()


def test_small_things_go_and_no_masks_give_no_labels() -> None:
    views, geometry, what = room()
    given = masks(what)
    given.instance_ids[:, :5, :5], given.classes[7] = 7, "lamp"
    out = p.panoptic_surface(views.images, geometry, given, CFG)
    assert "lamp" not in out.segmentation.classes.values()
    nothing = Segmentation.empty(*what.shape)
    bare = p.panoptic_surface(views.images, geometry, nothing, CFG)
    assert (bare.segmentation.instance_ids == NO_INSTANCE).all()


def test_a_pinhole_comes_back_from_its_rays_despite_steps_in_the_map() -> None:
    _, geometry, _ = room()
    turn = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]], np.float32)
    geometry.cam_to_world[:, :3, :3] = turn
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    k = geometry.intrinsics[0]
    x, y = (u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]
    rays = np.stack((x + 1e-3 * (-1.0) ** (u // 14), y, np.ones_like(u)), -1)
    shape = (*geometry.depth.shape, 3)
    geometry.ray_directions = np.broadcast_to(rays @ turn.T, shape).copy()
    origins = geometry.cam_to_world[:, None, None, :3, 3]
    geometry.ray_origins = np.broadcast_to(origins, shape).copy()
    plain = replace(geometry, ray_origins=None, ray_directions=None)
    (depth, fitted), (_, true) = p.pinholes(geometry), p.pinholes(plain)
    close = partial(torch.testing.assert_close, rtol=0)
    close(fitted.world_to_cam, true.world_to_cam, atol=1e-5)
    close(fitted.k, true.k, atol=0.1)
    world = torch.from_numpy(plain.world_points()).double()
    close(lift(depth, true), world, atol=1e-5)


def test_the_command_writes_the_cloud_its_labels_and_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From per-view masks with view-local ids, as SAM 3's cache holds them."""
    views, geometry, what = room()
    ids = (what + ID_STRIDE * np.arange(VIEWS)[:, None, None]).astype(np.int32)
    names = {
        ID_STRIDE * v + i: c
        for v in range(VIEWS)
        for i, c in enumerate(("wall", "floor", "box"))
    }
    views.save(tmp_path / "views.npz")
    geometry.save(tmp_path / "geometry.npz")
    Segmentation(ids, names, dict.fromkeys(names, 0.9)).save(tmp_path / "masks.npz")
    monkeypatch.setattr(sys, "argv", [
        "panoptic_surface", str(tmp_path / "views.npz"), str(tmp_path / "geometry.npz"),
        "--masks", str(tmp_path / "masks.npz"), "--filter-visible",
        "--out", str(tmp_path / "cloud.ply"),
    ])  # fmt: skip
    p.main()
    seg = Segmentation.load(tmp_path / "cloud_segmentation.npz")
    assert sorted(seg.classes.values()) == ["box", "floor", "wall"]
    header = (tmp_path / "cloud.ply").read_bytes().split(b"end_header")[0].decode()
    count = int(header.split("element vertex ")[1].split()[0])
    assert 0.7 * what.size < count < what.size
    run = yaml.safe_load((tmp_path / "cloud.yaml").read_text())
    assert run["labels"]["smooth"] == CFG.labels.smooth
    assert run["command"]["filter_visible"] == "True"
