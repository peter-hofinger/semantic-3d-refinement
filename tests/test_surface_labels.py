"""Gaps close on flat surfaces, labels do not cross a wall, flat patches join hosts."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.panoptic_surface import Settings
from src.refinement.cameras import Cameras
from src.segmentation.base import Segmentation
from src.segmentation.surface_labels import (
    NONE,
    Ballots,
    Graph,
    Knots,
    Masks,
    Seen,
    ballots,
    best_views,
    candidates_at,
    classify,
    data_term,
    decide,
    join_candidates,
    knots_of,
    label_points,
    nearest,
    observe,
    onto_simplex,
    possible,
    potts,
    read_masks,
    settled,
    spread,
    total,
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


def listed(edges: torch.Tensor, weight: torch.Tensor, count: int) -> Graph:
    """The neighbour lists of undirected edges (E, 2) with weights (E,)."""
    both = [(int(a), int(b), float(w)) for (a, b), w in zip(edges, weight, strict=True)]
    both += [(b, a, w) for a, b, w in both]
    mine = [[(b, w) for a, b, w in both if a == k] for k in range(count)]
    most = max(map(len, mine))
    near = torch.tensor(
        [[b for b, _ in m] + [k] * (most - len(m)) for k, m in enumerate(mine)]
    )
    g = torch.tensor([[w for _, w in m] + [0.0] * (most - len(m)) for m in mine])
    return Graph(near, g.to(weight))


def of(points: torch.Tensor, normals: torch.Tensor, side: float = 2.0) -> Knots:
    """Knots of a few points of `STEP` spacing."""
    return knots_of(points, normals, STEP, replace(CFG, knot=side))


def solve(unary: torch.Tensor, graph: Graph, gap: float) -> tuple[torch.Tensor, float]:
    """`potts` with every label allowed everywhere."""
    return potts(unary, graph, torch.ones_like(unary, dtype=torch.bool), 6000, gap)


def test_projection_onto_the_simplex_is_exact() -> None:
    generator = torch.Generator().manual_seed(0)
    x = 3 * torch.randn(500, 7, generator=generator, dtype=torch.double)
    u = onto_simplex(x)
    torch.testing.assert_close(u.sum(1), torch.ones(500, dtype=torch.double))
    assert (u >= 0).all()
    corners = torch.eye(7, dtype=torch.double)
    ahead = ((x - u)[:, None] * (corners[None] - u[:, None])).sum(-1)
    assert ahead.max() < 1e-9


def test_projection_keeps_its_digits_far_from_the_simplex() -> None:
    x = torch.tensor([[1e13, 1e13, -1e13], [-3e12, 2e12, 1e12]])
    expected = torch.tensor([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    assert torch.equal(onto_simplex(x), expected)


def test_what_is_ruled_out_beforehand_agrees_with_the_full_optimum() -> None:
    """`settled` and `possible` must leave the minimizer as it is."""
    generator = torch.Generator().manual_seed(2)
    points, _ = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 14, 14)
    edges = grid(14, 14)
    unary = -torch.rand(len(points), 4, generator=generator, dtype=torch.double)
    unary[:, 1] -= 1.5 * (points[:, 0] > 0.08)
    weight = 0.25 * torch.rand(len(edges), generator=generator, dtype=torch.double)
    graph = listed(edges, weight, len(points))
    label, may = settled(unary, graph), possible(unary, graph)
    share = float((label != NONE).double().mean())
    assert 0.2 < share < 0.98, share
    assert may.sum(1).double().mean() < 2.5
    full, gap = solve(unary, graph, 1e-6)
    assert gap < 1e-5
    fixed = label != NONE
    assert full[fixed].gather(1, label[fixed, None]).min() > 1 - 1e-3
    assert full[~may].max() < 1e-3
    best, gap = classify(unary, graph, 6000, 1e-6)
    assert gap < 1e-5
    value, chosen = full.max(1)
    clear = value > 0.99
    assert clear.double().mean() > 0.9
    assert (best[clear] == chosen[clear]).all()


def test_labels_nobody_asks_for_and_other_pieces_change_nothing() -> None:
    """Pieces have independent minimizers, and a label that saves nothing never wins."""
    generator = torch.Generator().manual_seed(3)
    points, _ = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 12, 12)
    count, copies = len(points), 3
    edges = torch.cat([grid(12, 12) + i * count for i in range(copies)])
    unary = torch.zeros(copies * count, 9, dtype=torch.double)
    for i in range(copies):  # each piece asks for labels of its own
        mine = slice(i * count, (i + 1) * count)
        noise = torch.rand(count, 2, generator=generator, dtype=torch.double)
        unary[mine, 2 * i : 2 * i + 2] = -noise
        unary[mine, 2 * i] -= 0.7 * (points[:, 0] > 0.07)
    unary[:, 6:8] = 0.2  # nobody's
    weight = 0.25 * torch.rand(len(edges), generator=generator, dtype=torch.double)
    graph = listed(edges, weight, len(unary))
    assert not possible(unary, graph)[:, 6:8].any()
    best, gap = classify(unary, graph, 6000, 1e-6)
    full, whole = solve(unary, graph, 1e-6)
    assert max(gap, whole) < 1e-5
    value, chosen = full.max(1)
    clear = value > 0.99
    assert clear.double().mean() > 0.9
    assert (best[clear] == chosen[clear]).all()


def test_given_labels_stay_and_act_on_their_neighbours() -> None:
    """A chain without votes takes the label of its known end."""
    edges = torch.stack((torch.arange(5), torch.arange(1, 6)), 1)
    graph = listed(edges, torch.ones(5), 6)
    known = torch.tensor([1, NONE, NONE, NONE, NONE, NONE])
    unary = torch.zeros(6, 3)
    unary[1:, 1] = -0.01
    label, _ = classify(unary, graph, 4000, 1e-6, known)
    assert label.tolist() == [1] * 6


def test_rows_nobody_saw_have_no_say_and_follow_their_neighbours() -> None:
    """A strip without votes takes the labels at its ends and changes none of them."""
    generator = torch.Generator().manual_seed(9)
    edges = torch.stack((torch.arange(29), torch.arange(1, 30)), 1)
    graph = listed(edges, torch.full((29,), 0.3), 30)
    unary = -torch.rand(30, 3, generator=generator)
    unary[:10, 0] -= 1
    unary[20:, 1] -= 1
    unary[10:20] = 0
    label, _ = classify(unary, graph, 4000, 1e-6)
    ends = [classify(unary[x], listed(edges[:9], torch.full((9,), 0.3), 10), 4000, 1e-6)
            for x in (slice(10), slice(20, 30))]  # fmt: skip
    assert torch.equal(label[:10], ends[0][0])
    assert torch.equal(label[20:], ends[1][0])
    assert label[10:20].tolist() == [int(label[9])] * 5 + [int(label[20])] * 5


def test_the_gap_certifies_the_optimum_of_a_small_problem() -> None:
    """Two labels on a chain, where the relaxation is tight: try every assignment."""
    generator = torch.Generator().manual_seed(1)
    unary = torch.randn(10, 2, generator=generator)
    edges = torch.stack((torch.arange(9), torch.arange(1, 10)), 1)
    weight = torch.rand(9, generator=generator)
    codes = (torch.arange(1024)[:, None] >> torch.arange(10)) & 1
    data = unary[torch.arange(10), codes].sum(1)
    jumps = ((codes[:, 1:] != codes[:, :-1]) * 2 * weight).sum(1)
    u, gap = solve(unary, listed(edges, weight, 10), 1e-6)
    energy = (unary * u).sum() + (weight * (u[:-1] - u[1:]).abs().sum(1)).sum()
    assert gap < 1e-4
    assert float(energy) == pytest.approx(float((data + jumps).min()), abs=1e-3)


def test_floor_with_half_its_mask_missing_is_filled_up_to_the_wall() -> None:
    """The bare half takes the floor's label; the votes alone hold the border."""
    floor = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 40, 40)
    wall = sheet([0, 40 * STEP, STEP], [1, 0, 0], [0, 0, 1], 40, 40)
    points, normals = (torch.cat(x) for x in zip(floor, wall, strict=True))
    normals[1600:] = torch.tensor([0.0, -1, 0]).double()
    knots = of(points, normals)
    on_wall = knots.normal[:, 1] < -0.5
    masked = ~on_wall & (knots.point[:, 1] < 19.5 * STEP)
    unary = torch.zeros(len(on_wall), 3)
    unary[masked, 0] = unary[on_wall, 1] = -1
    unary *= knots.pixels[:, None]
    graph = Graph(knots.graph.near, CFG.smooth * knots.graph.weight)
    label, gap = classify(unary, graph, 4000, 1e-4)
    assert gap < 1e-3
    assert torch.equal(label, on_wall.long())


def regions(points: torch.Tensor, normals: torch.Tensor, mine: torch.Tensor) -> tuple:
    """The candidates' tables where each region votes for its own mask only."""
    knots = of(points, normals, 1.0)
    label = torch.zeros(len(knots.pixels), dtype=torch.long)
    label[knots.of] = mine
    count = int(mine.max()) + 1
    other = label[knots.graph.near]
    code = (label[:, None] * count + other).flatten()
    border = total(code, knots.graph.weight.flatten(), count**2).reshape(count, count)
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
    got = spread(label, group, listed(edges, torch.ones(4), 5))
    assert got.tolist() == [7, 7, 7, 2, 2]


def voting(ids: torch.Tensor, group: list, score: list, solid: list) -> Masks:
    """Masks that vote for classes only."""
    none = torch.full((len(group),), NONE)
    return Masks(
        ids, torch.tensor(score), torch.tensor(group), none,
        torch.tensor(solid), torch.zeros(0, dtype=torch.long),
    )  # fmt: skip


def test_a_point_takes_its_best_candidate_whatever_the_order_of_the_votes() -> None:
    """The last write to a repeated index is not the last vote (E159b)."""
    generator = torch.Generator().manual_seed(8)
    points, candidates = 3000, 40
    weight = torch.rand(points, candidates, generator=generator)
    weight *= torch.rand(points, candidates, generator=generator) > 0.5
    voter, candidate = weight.nonzero(as_tuple=True)
    cast = Ballots(voter, candidate, weight[voter, candidate])
    alone = Graph(torch.arange(points)[:, None], torch.zeros(points, 1))
    group = torch.zeros(points, dtype=torch.long)
    kind, nobody = (
        torch.zeros(candidates, dtype=torch.long),
        torch.full((points,), NONE),
    )
    got = candidates_at(group, cast, kind, alone, nobody)
    assert torch.equal(got, weight.argmax(1))


def test_votes_come_from_views_that_see_the_point_head_on() -> None:
    points, normals = sheet([-0.1, 0.1, 1], [1, 0, 0], [0, -1, 0], 17, 17)
    k = torch.tensor([[80.0, 0, 31.5], [0, 80, 31.5], [0, 0, 1]]).double()
    pose = torch.eye(4).double().repeat(2, 1, 1)
    depth = torch.ones(2, 64, 64).double()
    depth[1] = 0.8  # the second view sees something in front
    knots = of(points, normals)
    rig = Cameras(k.repeat(2, 1, 1), pose)
    seen = observe(knots.point, knots.normal, STEP, depth, rig, CFG)
    assert (seen.weight[:, 0] > 0.9).all()
    assert (seen.weight[:, 1] == 0).all()
    ids = torch.zeros(2, 64, 64, dtype=torch.long)
    ids[1] = 1
    got = data_term(seen, voting(ids, [3, 4], [0.5, 1], [True] * 5), CFG.absent)
    torch.testing.assert_close(got[:, 3], -0.5 * seen.weight[:, 0])
    assert (got[:, [0, 1, 2, 4, 5]] == 0).all()


def test_labels_do_not_cross_a_thin_partition_but_close_gaps_on_each_side() -> None:
    """A wall on one side, a board on the other, 2 cm apart, a third of each unseen."""
    front, n = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 60, 60)
    back = front - torch.tensor([0, 0, 0.02])
    points, normals = torch.cat((front, back)), torch.cat((n, -n))
    generator = torch.Generator().manual_seed(0)
    points = points + 0.001 * torch.randn(points.shape, generator=generator)
    side = (torch.arange(len(points)) >= len(front)).long()
    x = points[:, 0] - points[:, 0].mean()
    bare = (x.abs() < 0.125) & (points[:, 1] > 0.1)
    assert bare.double().mean() > 0.25

    def bleed(normals: torch.Tensor) -> float:
        knots = of(points, normals)
        votes = torch.zeros(len(points), 2).double()
        votes[torch.arange(len(points)), side] = -1.0
        votes[bare] = 0
        unary = total(knots.of, votes, len(knots.pixels))
        graph = Graph(knots.graph.near, 0.1 * knots.graph.weight.double())
        label, *_ = classify(unary, graph, 4000, 1e-5)
        return float((label[knots.of] != side).double().mean())

    assert bleed(normals) == 0
    assert bleed(torch.cat((n, n))) > 0


def test_a_view_without_a_mask_speaks_against_things_and_an_unasked_one_not() -> None:
    generator = torch.Generator().manual_seed(4)
    weight = torch.rand(3, 4, generator=generator)
    weight[:, 3] = 0  # SAM 3 never saw this view
    seen = Seen(torch.zeros(3, 4, dtype=torch.int32), weight)
    ids = torch.tensor([0, NONE, 1, NONE])[:, None, None]
    got = data_term(seen, voting(ids, [0, NONE], [1.0, 1.0], [True, False]), 0.5)
    against = 0.5 * (weight[:, 1] + weight[:, 2])
    torch.testing.assert_close(got[:, 0], against - weight[:, 0])
    assert (got[:, 1:] == 0).all()


def test_keyframes_cover_the_surface_before_they_repeat_a_view() -> None:
    """Views 0 and 1 see the same half, view 2 the other, view 3 all of it badly."""
    points, normals = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 4, 8)
    knots = of(points, normals, 1.0)
    left = (knots.point[:, 0] < knots.point[:, 0].mean()).float()
    weight = torch.stack((left, 0.9 * left, 1 - left, torch.full_like(left, 0.4)), 1)
    seen = Seen(torch.zeros_like(weight, dtype=torch.int32), weight)
    assert sorted(best_views(knots, seen, 2, 1.0)) == [0, 2]
    assert sorted(best_views(knots, seen, 4, 1.0)) == [0, 2]
    assert len(best_views(knots, seen, 4, 0.5)) == 1


def test_more_views_of_a_surface_fill_its_knots_and_add_none() -> None:
    generator = torch.Generator().manual_seed(5)
    points, normals = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0], 40, 40)
    lowest, highest = points[:1] - STEP, points[-1:] + STEP
    sizes = []
    for views in (4, 40):
        shift = STEP * (torch.rand(views, 1, 2, generator=generator).double() - 0.5)
        moved = points.repeat(views, 1, 1)
        moved[:, :, :2] += shift
        many = torch.cat((lowest, highest, moved.flatten(0, 1)))
        knots = of(many, normals[:1].expand(len(many), 3))
        assert int(knots.pixels.sum()) == len(many) == len(knots.of)
        assert torch.equal(torch.bincount(knots.of), knots.pixels)
        sizes.append(len(knots.pixels))
    assert sizes[1] <= 1.1 * sizes[0]


def test_neighbours_are_mutual_and_their_weights_equal() -> None:
    generator = torch.Generator().manual_seed(6)
    points = torch.rand(4000, 3, generator=generator).double() * 0.2
    normals = torch.nn.functional.normalize(
        torch.randn(4000, 3, generator=generator).double(), dim=-1
    )
    knots = of(points, normals)
    pixels = nearest(points, normals, STEP, CFG)
    for graph, normal in ((knots.graph, knots.normal), (pixels, normals)):
        count = len(normal)
        a, slot = (graph.weight > 0).nonzero(as_tuple=True)
        b, w = graph.near[a, slot], graph.weight[a, slot]
        assert (a != b).all()
        assert (normal[a] * normal[b]).sum(-1).min() > 0
        there, back = (x.argsort() for x in (a * count + b, b * count + a))
        assert torch.equal(a[there], b[back])
        assert torch.equal(b[there], a[back])
        assert torch.equal(w[there], w[back])


@pytest.mark.parametrize("density", [2, 8])
def test_a_knot_edge_stands_for_the_pixel_edges_across_it(density: int) -> None:
    """A straight border costs about the same on knots and on pixels."""
    rng = np.random.default_rng(density)
    half, cuts = 18.0, ([], [])  # in h
    for _ in range(4):
        flat = rng.uniform(-half, half, (int(density * 4 * half**2), 2))
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        points = torch.from_numpy(flat @ turn[:2])
        normals = torch.from_numpy(turn[2]).expand(len(flat), 3)
        knots = knots_of(points, normals, 1.0, CFG)
        for cut, at, graph in (
            (cuts[0], points, nearest(points, normals, 1.0, CFG)),
            (cuts[1], knots.point.double(), knots.graph),
        ):
            left = at @ torch.from_numpy(turn[0]) < 0
            crosses = left[:, None] != left[graph.near]
            cut.append(float((graph.weight * crosses).sum() / 2))
    assert np.mean(cuts[1]) == pytest.approx(np.mean(cuts[0]), rel=0.2)


def test_the_band_ends_where_a_solve_over_all_pixels_does() -> None:
    """Knots of 2 h, then the pixels at borders, against pixels from the start."""
    height, width, views = 48, 64, 3
    k = torch.tensor([[60.0, 0, 31.5], [0, 60, 23.5], [0, 0, 1]]).double()
    pose = torch.eye(4).double().repeat(views, 1, 1)
    pose[:, 0, 3] = torch.tensor([0.0, 0.05, -0.04])
    rig = Cameras(k.repeat(views, 1, 1), pose)
    v, u = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    ray = torch.stack(((u - 31.5) / 60, (v - 23.5) / 60, torch.ones(height, width)), -1)
    depth = torch.ones(views, height, width).double()
    points = ray.double() - pose[:, None, None, :3, 3]
    normals = torch.tensor([0.0, 0, -1]).double().expand_as(points)
    ids = np.zeros((views, height, width), np.int32)
    x, y = points[..., 0].numpy(), points[..., 1].numpy()
    ids[(x - 0.1) ** 2 + y**2 < 0.15**2] = 1
    ids[(abs(x + 0.3) < 0.08) & (abs(y) < 0.2)] = 2
    ids[np.random.default_rng(0).random(ids.shape) < 0.15] = NONE
    linked = Segmentation(ids, {0: "floor", 1: "chair", 2: "table"})
    out = label_points(points, normals, depth, rig, linked, CFG)
    names = out.classes | {NONE: "nothing"}
    banded = np.vectorize(names.get)(out.instance_ids).ravel()

    masks, segments = read_masks(linked, depth.device)
    flat, spacing = (points.reshape(-1, 3), normals.reshape(-1, 3)), 1 / 60
    seen = observe(*flat, spacing, depth, rig, CFG)
    nobody = torch.full((len(flat[0]),), NONE)
    group, _ = decide(
        data_term(seen, masks, CFG.absent), ballots(seen, masks), masks.kind,
        nearest(*flat, spacing, CFG), CFG, (nobody, nobody),
    )  # fmt: skip
    exact = np.array([*(segments[k] for k in range(3)), "nothing"])[group.numpy()]
    assert set(exact) >= {"floor", "chair", "table"}
    assert (banded == exact).mean() > 0.995


def test_the_order_of_the_pixels_changes_no_bit() -> None:
    """What a GPU's threads do to a sum: every order gives the same knots and energy."""
    generator = torch.Generator().manual_seed(7)
    points = torch.rand(5000, 3, generator=generator).double()
    normals = torch.nn.functional.normalize(
        torch.randn(5000, 3, generator=generator).double(), dim=-1
    )
    first = of(points, normals)
    order = torch.randperm(5000, generator=generator)
    second = of(points[order], normals[order])
    assert torch.equal(first.of[order], second.of)
    for a, b in zip(first[1:4] + first.graph, second[1:4] + second.graph, strict=True):
        assert torch.equal(a, b)
    value = torch.rand(5000, generator=generator)
    index = torch.randint(0, 9, (5000,), generator=generator)
    one, two = total(index, value, 9), total(index[order], value[order], 9)
    assert torch.equal(one, two)
    torch.testing.assert_close(one, torch.bincount(index, value.double(), 9))
