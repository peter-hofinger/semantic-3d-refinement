"""Gaps close on flat surfaces, labels do not cross a wall, flat patches join hosts."""

import numpy as np
import pytest
import torch

from src.panoptic_surface import Settings
from src.refinement.cameras import Cameras
from src.segmentation import surface_labels
from src.segmentation.surface_labels import (
    NONE,
    Seen,
    classify,
    graph_of,
    groups,
    join_candidates,
    observe,
    onto_simplex,
    potts,
    settled,
    spread,
    unmasked,
    votes,
)

STEP = 0.0125  # m between neighbours of a sheet
CFG = Settings.load().labels


def sheet(origin: list, right: list, up: list, rows: int, cols: int) -> tuple:
    """Points and unit normals of a flat grid, `STEP` between neighbours."""
    r, c = np.mgrid[0:rows, 0:cols].reshape(2, -1)
    right, up = np.array(right, float), np.array(up, float)
    points = np.array(origin) + STEP * (c[:, None] * right + r[:, None] * up)
    normals = np.tile(np.cross(right, up), (len(points), 1))
    return torch.from_numpy(points), torch.from_numpy(normals)


def grid(rows: int, cols: int) -> torch.Tensor:
    """The edges of a grid cut into triangles."""
    at = torch.arange(rows * cols).reshape(rows, cols)
    sides = ((at[:, :-1], at[:, 1:]), (at[:-1], at[1:]), (at[:-1, 1:], at[1:, :-1]))
    return torch.cat([torch.stack((a.flatten(), b.flatten()), 1) for a, b in sides])


def test_projection_onto_the_simplex_is_exact() -> None:
    generator = torch.Generator().manual_seed(0)
    x = 3 * torch.randn(500, 7, generator=generator, dtype=torch.double)
    u = onto_simplex(x)
    torch.testing.assert_close(u.sum(1), torch.ones(500, dtype=torch.double))
    assert (u >= 0).all()
    corners = torch.eye(7, dtype=torch.double)
    ahead = ((x - u)[:, None] * (corners[None] - u[:, None])).sum(-1)
    assert ahead.max() < 1e-9


def test_settled_points_agree_with_the_full_optimum() -> None:
    """Fixing them first must leave labels and values of the minimizer as they are."""
    generator = torch.Generator().manual_seed(2)
    points, _ = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 14, 14)
    edges = grid(14, 14)
    unary = -torch.rand(len(points), 4, generator=generator, dtype=torch.double)
    unary[:, 1] -= 1.5 * (points[:, 0] > 0.08)
    weight = 0.25 * torch.rand(len(edges), generator=generator, dtype=torch.double)
    label = settled(unary, edges, weight)
    share = float((label != NONE).double().mean())
    assert 0.2 < share < 0.98, share
    full, gap = potts(unary, edges, weight, (6000, 1e-6))
    assert gap < 1e-5
    fixed = label != NONE
    assert full[fixed].gather(1, label[fixed, None]).min() > 1 - 1e-3
    best, sure, gap, free = classify(unary, edges, weight, 6000, 1e-6)
    assert gap < 1e-5
    assert free == pytest.approx(1 - share)
    value, chosen = full.max(1)
    clear = value > 0.99
    assert clear.double().mean() > 0.9
    assert (best[clear] == chosen[clear]).all()
    assert sure[clear].min() > 0.97


def test_solving_piece_by_piece_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pieces without a common edge have independent minimizers and stay whole."""
    generator = torch.Generator().manual_seed(3)
    points, _ = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 12, 12)
    edges = torch.cat([grid(12, 12) + i * len(points) for i in range(5)])
    unary = -torch.rand(5 * len(points), 4, generator=generator, dtype=torch.double)
    unary[:, 1] -= 1.5 * (points[:, 0].repeat(5) > 0.07)
    weight = 0.25 * torch.rand(len(edges), generator=generator, dtype=torch.double)
    group = groups(edges, len(unary), 200)
    assert (group[edges[:, 0]] == group[edges[:, 1]]).all()
    assert group.unique().tolist() == [0, 1, 2, 3]
    whole = classify(unary, edges, weight, 6000, 1e-6)
    monkeypatch.setattr(surface_labels, "SOLVED", 200)
    parts = classify(unary, edges, weight, 6000, 1e-6)
    assert max(whole[2], parts[2]) < 1e-5
    clear = whole[1] > 0.99
    assert clear.double().mean() > 0.9
    assert (whole[0][clear] == parts[0][clear]).all()


def test_the_gap_certifies_the_optimum_of_a_small_problem() -> None:
    """Two labels on a chain, where the relaxation is tight: try every assignment."""
    generator = torch.Generator().manual_seed(1)
    unary = torch.randn(10, 2, generator=generator)
    edges = torch.stack((torch.arange(9), torch.arange(1, 10)), 1)
    weight = torch.rand(9, generator=generator)
    codes = (torch.arange(1024)[:, None] >> torch.arange(10)) & 1
    data = unary[torch.arange(10), codes].sum(1)
    jumps = ((codes[:, 1:] != codes[:, :-1]) * 2 * weight).sum(1)
    u, gap = potts(unary, edges, weight, (4000, 1e-6))
    energy = (unary * u).sum() + (weight * (u[:-1] - u[1:]).abs().sum(1)).sum()
    assert gap < 1e-4
    assert float(energy) == pytest.approx(float((data + jumps).min()), abs=1e-3)


def test_floor_with_half_its_mask_missing_is_filled_up_to_the_wall() -> None:
    """The bare half takes the floor's label; the votes alone hold the border."""
    floor = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 40, 40)
    wall = sheet([0, 40 * STEP, STEP], [1, 0, 0], [0, 0, 1], 40, 40)
    points, normals = (torch.cat(x) for x in zip(floor, wall, strict=True))
    normals[1600:] = torch.tensor([0.0, -1, 0]).double()
    on_wall = torch.arange(3200) >= 1600
    masked = ~on_wall & (points[:, 1] < 19.5 * STEP)
    unary = torch.zeros(3200, 3)
    unary[masked, 0] = unary[on_wall, 1] = -1
    edges, g = graph_of(points, normals, STEP, CFG)
    label, sure, gap, _ = classify(unary, edges, CFG.smooth * g, 4000, 1e-4)
    assert gap < 1e-3
    assert sure.min() > 0.5
    assert torch.equal(label, on_wall.long())


def regions(points: torch.Tensor, normals: torch.Tensor, mine: torch.Tensor) -> tuple:
    """The candidates' tables where each region votes for its own mask only."""
    edges, g = graph_of(points, normals, STEP, CFG)
    count = int(mine.max()) + 1
    border = torch.zeros(count, count, dtype=torch.double)
    a, b = mine[edges].unbind(1)
    border.index_put_((a, b), g.double(), accumulate=True)
    border.index_put_((b, a), g.double(), accumulate=True)
    return np.diag(torch.bincount(mine).double().numpy()), border.numpy()


def test_a_patch_joins_the_desk_it_lies_in_and_an_object_apart_stays() -> None:
    desk = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 40, 40)
    inside = (desk[0][:, :2] - 20 * STEP).abs().amax(1) < 5.5 * STEP
    given, border = regions(*desk, inside.long())
    assert join_candidates(given, border, CFG).tolist() == [0, 0]
    raised = desk[0].clone()
    raised[inside, 2] += 2.5 * STEP
    given, border = regions(raised, desk[1], inside.long())
    assert join_candidates(given, border, CFG).tolist() == [0, 1]


def test_a_join_needs_more_border_than_the_votes_it_gives_up() -> None:
    """Joining pays up to a border of data x votes - object cost, exactly."""
    given = np.diag([100.0, 400.0])
    even = CFG.data * 100 - CFG.object_cost
    for border, final in ((even - 0.1, [0, 1]), (even + 0.1, [1, 1])):
        table = np.array([[0, border], [border, 0]])
        assert join_candidates(given, table, CFG).tolist() == final


def test_labels_spread_within_a_group_only() -> None:
    edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])
    group = torch.tensor([0, 0, 0, 1, 1])
    label = torch.tensor([7, NONE, NONE, NONE, 2])
    got = spread(label, group, edges, torch.ones(4))
    assert got.tolist() == [7, 7, 7, 2, 2]


def test_votes_come_from_views_that_see_the_point_head_on() -> None:
    points, normals = sheet([-0.1, 0.1, 1], [1, 0, 0], [0, -1, 0], 17, 17)
    k = torch.tensor([[80.0, 0, 31.5], [0, 80, 31.5], [0, 0, 1]]).double()
    pose = torch.eye(4).double().repeat(2, 1, 1)
    depth = torch.ones(2, 64, 64).double()
    depth[1] = 0.8  # the second view sees something in front
    seen = observe(points, normals, STEP, depth, Cameras(k.repeat(2, 1, 1), pose), CFG)
    assert (seen.weight[:, 0] > 0.9).all()
    assert (seen.weight[:, 1] == 0).all()
    ids = torch.zeros(2, 64, 64, dtype=torch.long)
    ids[1] = 1
    at, label, value = votes(seen, ids, torch.tensor([3, 4]), torch.tensor([0.5, 1]), 5)
    assert (label == 3).all()
    assert len(at) == len(points)
    torch.testing.assert_close(value, 0.5 * seen.weight[:, 0])


def test_labels_do_not_cross_a_thin_partition_but_close_gaps_on_each_side() -> None:
    """A wall on one side, a board on the other, 2 cm apart, a third of each unseen."""
    front, n = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 60, 60)
    back = front - torch.tensor([0, 0, 0.02])
    points, normals = torch.cat((front, back)), torch.cat((n, -n))
    generator = torch.Generator().manual_seed(0)
    points = points + 0.001 * torch.randn(points.shape, generator=generator)
    side = (torch.arange(len(points)) >= len(front)).long()
    unary = torch.zeros(len(points), 2)
    unary[torch.arange(len(points)), side] = -1.0
    x = points[:, 0] - points[:, 0].mean()
    bare = (x.abs() < 0.125) & (points[:, 1] > 0.1)
    unary[bare] = 0
    assert bare.double().mean() > 0.25

    def bleed(normals: torch.Tensor) -> float:
        edges, g = graph_of(points, normals, STEP, CFG)
        label, *_ = classify(unary, edges, 0.1 * g, 4000, 1e-5)
        return float((label != side).double().mean())

    edges, _ = graph_of(points, normals, STEP, CFG)
    assert (side[edges[:, 0]] == side[edges[:, 1]]).all()
    assert len(torch.unique(edges, dim=0)) == len(edges) > 3 * len(points)
    assert bleed(normals) == 0
    assert bleed(torch.cat((n, n))) > 0


def test_a_view_without_a_mask_counts_as_unmasked_and_no_other() -> None:
    seen = Seen(*torch.zeros((2, 3, 4), dtype=torch.int64), torch.rand(3, 4))
    ids = torch.tensor([0, NONE, 1, 0])[:, None, None]
    got = unmasked(seen, ids, torch.tensor([5, NONE]))
    torch.testing.assert_close(got, seen.weight[:, 1] + seen.weight[:, 2])
