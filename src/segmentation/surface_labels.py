"""Panoptic labels for points on a surface: votes of all views, one convex energy.

Painting 2D masks onto points leaves every pixel that the detector skipped without a
label, and each pixel with the opinion of its own view alone. Here every point hears all
views that see it, and points close in space share what they heard.

**Votes.** View v sees point p with normal n_p by weight

    w_pv = [|z_pv - D_v| < d_z] max(0, -r_pv . n_p) exp(-|grad D_v|^2 / s_e^2)

(visible, head-on, away from depth edges; the gradient is relative to the depth). A mask
votes its detection score for its class: psi_p(c) = -sum_v w_pv score. One more label
stands for *nothing here*, with psi_p = 0. A view that sees p and has no mask there
speaks against things, psi_p(c) += a w_pv, but not against floor, wall and ceiling: they
may grow into what the detector skipped, objects may not. A view that the detector never
saw says nothing.

**Energy.** The relaxed multilabel Potts model on the graph of the 8 nearest neighbours,
never between two points that face away from each other,

    min_{u_p in simplex} sum_p <psi_p, u_p> + l sum_pq g_pq |u_p - u_q|_1,
    g_pq = exp(-|x_p - x_q|^2 / len^2).

**Knots, then a band.** Many views show the same spot, so labels need fewer unknowns
than there are pixels. The pixels of all views that lie in one voxel of side s and face
the same half space (a wall's two sides do not) are one *knot* and share its label; the
surface of the room bounds the number of knots, more views only fill them. Knots k and l
of N_k and N_l pixels in neighbouring voxels stand for the pixel edges between them,

    G_kl = b sqrt((N_k + N_l) / 2) exp(-|x_k - x_l|^2 / s^2),

whose number grows with the square root of the density of points; b is measured on that
graph (E159b). Knots find where labels go, but blur small objects and make their borders
too long. So the pixels of knots that touch another label are solved again on their own
graph, all others fixed (banded graph cuts, Lombaert et al. 2005). No point moves.

**Solver.** `settled` and `possible` rule labels out by proof; what is left is solved by
the primal-dual method of Chambolle and Pock (2011) with the diagonal steps of Pock and
Chambolle (2011) and the exact projection onto the simplex (Held, Wolfe, Crowder 1974).
The dual bounds the minimum, so the duality gap certifies the result.

**Objects.** Candidates are the linked masks of the thing classes; a point takes the
candidate of its class with the most votes. Joining candidate a to its neighbour b
changes the cost by

    a_d (votes a's points cast for a, minus those for b) - sum_{border} g_pq - F,

F the cost of describing one more object (label costs, Delong et al. 2012); the best
join is taken until none lowers it. Objects under `least` pixels over all views are
dropped.

**Repeatable.** On a GPU a sum over scattered indices depends on the order of its
threads, and so does the last write to a repeated index. Such sums are taken in fixed
point (`total`) or along a fixed list of neighbours, and no index is written twice, so
equal inputs give equal labels.

Weights are E158's, chosen on dev. Left out because labels did not need them (E158j,
E158j-2): a filter for flying points, weights that fall at creases, smoothed normals.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import Tensor
from torch.nn.functional import normalize

from src.reconstruction.visible_points import footprint
from src.refinement.cameras import Cameras, project
from src.segmentation.base import NO_INSTANCE as NONE
from src.segmentation.base import Segmentation

STUFF = frozenset({"floor", "wall", "ceiling"})
UNIT = 2.0**-20  # of the fixed-point sums
AXIS = (0.48, 0.6, 0.64)  # a unit vector; its sign along a normal tells two sides apart
BLANK = -2  # the label of a row that is left out of the energy
BITS = 20  # per voxel coordinate in a knot's key
REACH = 1.5  # longest edge between knots, in s
ROWS = 1 << 18  # knots handled at once where all their neighbours are copied
CHECK = 50  # iterations between two readings of the duality gap
WORTH = 0.01  # of the labels left must go in a sweep of `possible` for another one
FAR = 1e30  # stands for infinity in a list padded to equal length


@dataclass(frozen=True, kw_only=True)
class LabelConfig:
    """Set in `configs/panoptic_surface.yaml`; h is the median footprint of a pixel."""

    slack: float  # d_z relative to depth, at least 2 h
    edge: float  # s_e, relative depth change per pixel
    absent: float  # a
    neighbours: int  # of a pixel
    span: float  # longest edge, in h
    length: float  # len in h, where g falls to 1 / e
    knot: float  # s, in h
    border: float  # b
    smooth: float  # l
    iterations: int
    gap: float  # stop at this duality gap relative to |E|
    data: float  # a_d, per pixel whose votes are all for its own mask
    object_cost: float  # F
    least: int  # pixels of a thing over all views


class Graph(NamedTuple):
    """Symmetric neighbour lists (K, D): who, and with what weight (0: nobody)."""

    near: Tensor
    weight: Tensor


class Knots(NamedTuple):
    """K knots of the N pixels' points."""

    of: Tensor  # (N,) the knot of each pixel
    point: Tensor  # (K, 3) mean of its points
    normal: Tensor  # (K, 3) unit
    pixels: Tensor  # (K,) how many
    graph: Graph


class Seen(NamedTuple):
    """Where each view sees each point, and how well; both (N, V)."""

    pixel: Tensor  # int32, row-major
    weight: Tensor  # w, 0 where unseen


class Masks(NamedTuple):
    """The linked masks: what each id votes for among C classes and M candidates."""

    ids: Tensor  # (V, H, W)
    score: Tensor  # per id
    group: Tensor  # per id, its class
    thing: Tensor  # per id, its candidate, NONE for stuff
    solid: Tensor  # (C,) which classes are things
    kind: Tensor  # (M,) the class of each candidate


class Ballots(NamedTuple):
    """Sparse votes for candidates, sorted by voter and candidate."""

    voter: Tensor
    candidate: Tensor
    weight: Tensor


# --- graphs ---------------------------------------------------------------------------


def total(index: Tensor, value: Tensor, count: int) -> Tensor:
    """Sum value (N, ...) at index (N,) into (count, ...) double, in any order alike."""
    units = (value.double() / UNIT).round().long()
    out = torch.zeros((count, *value.shape[1:]), dtype=torch.int64, device=value.device)
    return out.index_add_(0, index, units).double() * UNIT


def knots_of(
    points: Tensor, normals: Tensor, spacing: float, cfg: LabelConfig
) -> Knots:
    """Pool points and unit normals (N, 3) in voxels, and tie neighbouring ones."""
    assert points.shape == normals.shape == (len(points), 3), points.shape
    low, most = points.amin(0), (1 << BITS) - 2
    cell = ((points - low) / (cfg.knot * spacing)).long().clamp_max(most - 1) + 1
    front = (normals * normals.new_tensor(AXIS)).sum(-1) > 0
    key = (((cell[:, 0] << BITS) | cell[:, 1]) << BITS | cell[:, 2]) << 1 | front
    keys, of, pixels = torch.unique(key, return_inverse=True, return_counts=True)
    point = total(of, points - low, len(keys)) / pixels[:, None]
    normal = normalize(total(of, normals, len(keys)), dim=-1).float()
    at = (point / (cfg.knot * spacing)).float()
    graph = tied(keys, at, normal, pixels, cfg.border)
    return Knots(of, (point + low).float(), normal, pixels, graph)


def tied(
    keys: Tensor, at: Tensor, normal: Tensor, pixels: Tensor, border: float
) -> Graph:
    """Tie knots within `REACH` in the 27 voxels around each; keys sorted, at in s."""
    r = torch.arange(-1, 2, device=keys.device)
    step = torch.cartesian_prod(r, r, r) * r.new_tensor([1 << 2 * BITS, 1 << BITS, 1])
    step = (2 * step.sum(1)[:, None] + r.new_tensor([0, 1])).flatten()
    pairs, weights = [], []
    for own in torch.arange(len(keys), device=keys.device).split(ROWS):
        wanted = (keys[own] & ~1)[:, None] + step
        near = torch.searchsorted(keys, wanted).clamp_max(len(keys) - 1)
        far = (at[own, None] - at[near]).square().sum(-1)
        real = (keys[near] == wanted) & (near != own[:, None]) & (far < REACH**2)
        real &= (normal[own, None] * normal[near]).sum(-1) > 0
        density = (pixels[own, None] + pixels[near]).float() / 2
        weight = border * density.sqrt() * torch.exp(-far)
        pairs.append(torch.stack((own[:, None].expand_as(near)[real], near[real])))
        weights.append(weight[real])
    return listed(*torch.cat(pairs, 1), torch.cat(weights), len(keys))


def nearest(points: Tensor, normals: Tensor, spacing: float, cfg: LabelConfig) -> Graph:
    """Tie each point (N, 3) to its nearest ones, and they to it."""
    at, count = points.cpu().numpy(), len(points)
    near = cKDTree(at, balanced_tree=False, compact_nodes=False).query(
        at, cfg.neighbours + 1, distance_upper_bound=cfg.span * spacing, workers=-1
    )[1]
    near = torch.from_numpy(near).to(points.device)
    own = torch.arange(count, device=points.device)[:, None].expand_as(near)
    real = (near != own) & (near < count)
    p, q = own[real], near[real]
    key = torch.unique(torch.cat((p * count + q, q * count + p)))
    p, q = key // count, key % count
    facing = (normals[p] * normals[q]).sum(-1) > 0
    p, q = p[facing], q[facing]
    far = (points[p] - points[q]).square().sum(-1) / (cfg.length * spacing) ** 2
    return listed(p, q, torch.exp(-far).float(), count)


def listed(p: Tensor, q: Tensor, weight: Tensor, count: int) -> Graph:
    """Turn directed edges, sorted by p and both ways each, into neighbour lists."""
    degree = torch.bincount(p, minlength=count)
    slot = torch.arange(len(p), device=p.device) - (degree.cumsum(0) - degree)[p]
    own = torch.arange(count, device=p.device)[:, None]
    near = own.repeat(1, max(int(degree.max()), 1) if count else 1)
    out = torch.zeros(near.shape, device=p.device, dtype=weight.dtype)
    near[p, slot], out[p, slot] = q, weight
    return Graph(near, out)


def without(graph: Graph, label: Tensor, unary: Tensor) -> tuple[Tensor, Tensor, Graph]:
    """Rows whose label is NONE, their unary with known neighbours, and their graph.

    An edge to a neighbour known to be c costs 2 G (1 - u_pc): linear, so it moves into
    the unary term, up to a constant. Edges to `BLANK` neighbours go.
    """
    left = (label == NONE).nonzero()[:, 0]
    number = torch.full_like(label, NONE)
    number[left] = torch.arange(len(left), device=left.device)
    near, weight, rest = graph.near[left], graph.weight[left], unary[left]
    known = label[near]
    for slot in range(near.shape[1]):
        at = (known[:, slot] >= 0).nonzero()[:, 0]
        rest[at, known[at, slot]] -= 2 * weight[at, slot]
    p, slot = ((known == NONE) & (weight > 0)).nonzero(as_tuple=True)
    return left, rest, listed(p, number[near[p, slot]], weight[p, slot], len(left))


def touching(label: Tensor, graph: Graph) -> Tensor:
    """Which rows have a neighbour with another label (K,)."""
    parts = zip(*(x.split(ROWS) for x in (label, *graph)), strict=True)
    rows = [((label[near] != own[:, None]) & (g > 0)).any(1) for own, near, g in parts]
    return torch.cat(rows)


# --- votes ----------------------------------------------------------------------------


@torch.no_grad()
def observe(  # noqa: PLR0913, PLR0917 - points, the views that see them, the settings
    points: Tensor, normals: Tensor, spacing: float,
    depth: Tensor, cameras: Cameras, cfg: LabelConfig,
) -> Seen:  # fmt: skip
    """Weigh every point (N, 3) in every view (the module's w_pv)."""
    (views, height, width), count = depth.shape, len(points)
    _, centre = cameras.rotation_centre()
    points, normals = points.to(depth), normals.to(depth)
    pixel = torch.zeros(count, views, dtype=torch.int32, device=depth.device)
    weight = torch.zeros(count, views, device=depth.device)
    for view, plane in enumerate(depth):
        down, across = torch.gradient(plane)
        calm = torch.exp(-(down**2 + across**2) / (plane * cfg.edge) ** 2).flatten()
        image, z = project(points, cameras, view)
        spot = image.round()
        inside = (z > 0) & (spot >= 0).all(-1)
        inside &= (spot[:, 0] < width) & (spot[:, 1] < height)
        own = inside.nonzero()[:, 0]
        at = (spot[own, 1] * width + spot[own, 0]).long()
        there = plane.flatten()[at]
        close = (z[own] - there).abs() < (cfg.slack * there).clamp_min(2 * spacing)
        ray = normalize(points[own] - centre[view], dim=-1)
        facing = (-(ray * normals[own]).sum(-1)).clamp_min(0)
        pixel[own, view] = at.int()
        vote = (close * facing * calm[at]).float()
        assert torch.isfinite(vote).all(), "a vote is not finite"
        weight[own, view] = vote
    return Seen(pixel, weight)


def best_views(knots: Knots, seen: Seen, most: int, share: float) -> list[int]:
    """Choose the views that see the most surface head-on, by falling gain.

    Greedily maximizes f(S) = sum_k N_k max_{v in S} w_kv, which is submodular, so the
    result reaches 1 - 1 / e of the best set of its size (Nemhauser et al. 1978). Stops
    at `most` views or once f(S) is `share` of what all views reach.
    """
    assert most >= 1 and 0 < share <= 1, (most, share)
    pixels, weight = knots.pixels.double(), seen.weight.double()
    whole = float(pixels @ weight.amax(1))
    reached = torch.zeros_like(pixels)
    out: list[int] = []
    while len(out) < min(most, weight.shape[1]):
        gain = pixels @ (weight - reached[:, None]).clamp_min(0)
        gain[out] = -1
        out.append(int(gain.argmax()))
        reached = torch.maximum(reached, weight[:, out[-1]])
        if float(pixels @ reached) >= share * whole:
            break
    return out


def shown(
    seen: Seen, masks: Masks, label_of: Tensor, view: int
) -> tuple[Tensor, Tensor]:
    """Return the mask id and its label (N,) a view shows at each point, or NONE."""
    mask = masks.ids[view].flatten()[seen.pixel[:, view].long()].long()
    mask = torch.where(seen.weight[:, view] > 0, mask, NONE)
    return mask, torch.where(mask >= 0, label_of[mask.clamp_min(0)], NONE)


def data_term(seen: Seen, masks: Masks, absent: float) -> Tensor:
    """Return psi (N, C + 1), the last column for *nothing*."""
    count, views = seen.weight.shape
    out = torch.zeros(count, len(masks.solid) + 1, device=seen.weight.device)
    for view in range(views):
        mask, label = shown(seen, masks, masks.group, view)
        own = (label >= 0).nonzero()[:, 0]
        out[own, label[own]] -= seen.weight[own, view] * masks.score[mask[own]]
        bare = seen.weight[:, view] * (label == NONE)
        out[:, :-1] += absent * bare[:, None] * masks.solid
    return out


def ballots(seen: Seen, masks: Masks) -> Ballots:
    """Collect the votes for candidates, each voter's summing to one."""
    (voters, views), count = seen.weight.shape, len(masks.kind)
    key, value = [], []
    for view in range(views):
        mask, label = shown(seen, masks, masks.thing, view)
        own = (label >= 0).nonzero()[:, 0]
        key.append(own * count + label[own])
        value.append(seen.weight[own, view] * masks.score[mask[own]])
    pair, where = torch.unique(torch.cat(key), return_inverse=True)
    voter, weight = pair // count, total(where, torch.cat(value), len(pair))
    weight = weight / total(voter, weight, voters).clamp_min(1e-9)[voter]
    return Ballots(voter, pair % count, weight)


# --- energy ---------------------------------------------------------------------------


def onto_simplex(x: Tensor) -> Tensor:
    """Euclidean projection of the rows (N, C) onto the probability simplex.

    A shift of a row changes nothing; with its largest entry at 0, the sums below keep
    their digits however large the entries are.
    """
    x = x - x.amax(1, keepdim=True)
    ordered = x.sort(dim=1, descending=True).values
    size = x.shape[1]
    excess = ordered @ torch.ones(size, size, dtype=x.dtype, device=x.device).triu() - 1
    rank = torch.arange(1, size + 1, device=x.device)
    last = (ordered * rank > excess).sum(1, keepdim=True)
    return (x - excess.gather(1, last - 1) / last).clamp_min(0)


@torch.no_grad()
def settled(unary: Tensor, graph: Graph, known: Tensor | None = None) -> Tensor:
    """Labels (K,) that every minimizer of `potts` shares, NONE where undecided.

    Moving mass d at k from other classes to c = argmin psi_k saves at least d m, m the
    margin to the second class, and saves 2 d G at a neighbour already settled on c; any
    other neighbour can charge at most 2 d G. So c is certain wherever

        m + 2 sum_{l settled on c} G_kl > 2 sum_{other l} G_kl,

    and each settled knot may settle its neighbours. known: labels given beforehand,
    NONE where there is none.
    """
    assert unary.shape[1] > 1, "one class leaves nothing to decide"
    low, best = unary.topk(2, dim=1, largest=False)
    margin, best = low[:, 1] - low[:, 0], best[:, 0]
    charge = 2 * graph.weight.sum(1) * (1 + 1e-5)
    label = torch.full_like(best, NONE) if known is None else known.clone()
    left = (label == NONE).nonzero()[:, 0]
    while True:
        helps = [
            (graph.weight[some] * (label[graph.near[some]] == best[some, None])).sum(1)
            for some in left.split(ROWS)
        ]
        new = margin[left] + 4 * torch.cat(helps) > charge[left]
        if not new.any():
            return label
        label[left[new]] = best[left[new]]
        left = left[~new]


@torch.no_grad()
def possible(unary: Tensor, graph: Graph) -> Tensor:
    """Which labels (K, C) a minimizer of `potts` may still use where, the rest is out.

    In a piece without edges to others, a label that costs nowhere less than *nothing*,
    the last class, is out: moving its mass to *nothing* raises no term. And as in
    `settled`, for one label c: moving its mass d at k to b = argmin psi_k saves
    d (psi_kc - psi_kb). A neighbour charges at most d G for either label, and pays d G
    where c is already out or where only b is left. So c is out wherever

        psi_kc - psi_kb > sum_l G_kl (+-1 for c, +-1 for b),

    and each label ruled out may rule out others around it. Every sweep is a proof, so
    they stop when the next would cost more than it saves `potts`.
    """
    piece = pieces(graph)
    wanted = torch.zeros(int(piece.max()) + 1, unary.shape[1], device=unary.device)
    out = wanted.index_add_(0, piece, (unary < 0).float())[piece] > 0
    out[:, -1] = True
    own = torch.arange(len(unary), device=unary.device)
    best = torch.where(out, unary, FAR).argmin(1)
    slack = unary - unary[own, best][:, None]
    slack = slack - 1e-5 * graph.weight.sum(1, keepdim=True)
    while True:
        charge, alone = torch.zeros_like(unary), out.sum(1) == 1
        for near, weight in zip(graph.near.T, graph.weight.T, strict=True):
            only = alone[near] & out[near, best]
            charge += weight[:, None] * (2.0 * out[near] - 2.0 * only[:, None])
        gone = out & (slack > charge)
        gone[own, best] = False
        out &= ~gone
        if int(gone.sum()) <= WORTH * int(out.sum()):
            return out


def pieces(graph: Graph) -> Tensor:
    """Return the connected piece (K,) of each row."""
    a, slot = (graph.weight > 0).nonzero(as_tuple=True)
    b, count = graph.near[a, slot], len(graph.near)
    ends = a.cpu().numpy(), b.cpu().numpy()
    tie = coo_matrix((np.ones(len(a), np.int8), ends), shape=(count, count))
    return torch.from_numpy(connected_components(tie, directed=False)[1]).to(a)


@torch.no_grad()
def classify(
    unary: Tensor, graph: Graph, iterations: int, tolerance: float,
    known: Tensor | None = None,
) -> tuple[Tensor, float]:  # fmt: skip
    """Label (K,) with more than half of the relaxed mass, else the last; and the gap.

    `potts` runs only on what `settled` and `possible` leave open. A row without any
    vote, where all labels cost 0, has no say: it is left out and then takes the label
    that its neighbours favour. known: (K,) labels given beforehand, NONE where there is
    none; their rows of unary are not read.
    """
    label, gap, nothing = settled(unary, graph, known), 0.0, unary.shape[1] - 1
    blank = (label == NONE) & (unary == 0).all(1)
    label[blank] = BLANK
    if (label == NONE).any():
        left, rest, inner = without(graph, label, unary)
        u, gap = potts(rest, inner, possible(rest, inner), iterations, tolerance)
        sure, best = u.max(1)
        label[left] = torch.where(sure > 0.5, best, nothing)  # noqa: PLR2004 - a majority
    label = spread(torch.where(blank, NONE, label), torch.zeros_like(label), graph)
    return torch.where(label == NONE, nothing, label), gap


@torch.no_grad()
def potts(
    unary: Tensor, graph: Graph, may: Tensor, iterations: int, tolerance: float
) -> tuple[Tensor, float]:
    """Minimize <unary, u> + sum_kl G_kl |u_k - u_l|_1 over simplices (K, C).

    Only pairs (k, c) with `may` true carry an unknown, the others are 0. The dual y in
    [-1, 1] has one entry per pair and neighbour. Both ends of an edge compute it from
    the same numbers, so y_kl = -y_lk holds to the last bit, and no step writes to a
    neighbour. The steps are the diagonal ones for the operator G (u_k - u_l):
    1 / (2 G_kl) for y, which the scaling of y by G turns into 1 / 2, and
    1 / sum_l G_kl for u. Stops after `iterations` or at the relative duality gap.
    Returns u and that gap, (E(u) - bound) / max(|E(u)|, 1).
    """
    assert may.shape == unary.shape and may.any(1).all(), "a row without a label"
    assert (graph.weight >= 0).all(), "an edge pays for a jump"
    (count, labels), device = may.shape, unary.device
    k, c = may.nonzero(as_tuple=True)
    own = torch.arange(len(k), device=device)
    pair = torch.full((count, labels), len(k), device=device)
    pair[k, c] = own
    weight, psi = graph.weight[k], unary[k, c]
    near = torch.where(weight > 0, pair[graph.near[k], c[:, None]], own[:, None])
    share = weight * torch.where(near < len(k), 0.5, 1.0)  # of an edge's two readings
    size = may.sum(1)
    row = k, own - (size.cumsum(0) - size)[k]
    padded = psi.new_full((count, int(size.max())), FAR)
    pace = 1 / graph.weight.sum(1).clamp_min(1e-9)[k]
    u, gap = (1 / size[k]).to(psi), float("inf")
    ahead, dual = u, torch.zeros_like(weight, dtype=psi.dtype)
    for i in range(1, iterations + 1):
        dual.add_(ahead[:, None] - at_or_zero(ahead, near), alpha=0.5).clamp_(-1, 1)
        pulled = (weight * dual).sum(1) + psi
        padded[row] = pace * pulled - u
        new = onto_simplex(-padded)[row]
        ahead, u = 2 * new - u, new
        if i % CHECK == 0 or i == iterations:
            jumps = (share * (u[:, None] - at_or_zero(u, near)).abs()).double().sum()
            energy = float((psi * u).double().sum() + jumps)
            padded[row] = pulled
            gap = (energy - float(padded.amin(1).double().sum())) / max(abs(energy), 1)
            if gap < tolerance:
                break
    assert torch.isfinite(u).all(), "Chambolle-Pock diverged"
    out = torch.zeros_like(unary)
    out[k, c] = u
    return out, gap


def at_or_zero(value: Tensor, index: Tensor) -> Tensor:
    """Read value[index], and 0 where the index is one past the end."""
    return torch.cat((value, value.new_zeros(1)))[index]


# --- objects --------------------------------------------------------------------------


def candidates_at(
    group: Tensor, cast: Ballots, kind: Tensor, graph: Graph, known: Tensor
) -> Tensor:
    """Candidate (K,) of its class with the most votes, NONE off the things.

    Rows without such a vote take it from their neighbours of the same class.
    known: (K,) candidates given beforehand, NONE where there is none.
    """
    fits = kind[cast.candidate] == group[cast.voter]
    voter, label, weight = (x[fits] for x in cast)
    order = weight.argsort(stable=True)
    order = order[voter[order].argsort(stable=True)]
    voter, label = voter[order], label[order]
    last = torch.ones(len(voter), dtype=torch.bool, device=voter.device)
    last[:-1] = voter[1:] != voter[:-1]
    out = known.clone()
    out[voter[last]] = label[last]
    return spread(out, torch.where(torch.isin(group, kind), group, NONE), graph)


def spread(label: Tensor, group: Tensor, graph: Graph) -> Tensor:
    """Give each knot labelled NONE the label its neighbours of the same group favour.

    Every sweep moves the labelled front by one edge, by the largest summed weight, the
    lowest label on ties.
    """
    label = label.clone()
    left = ((label == NONE) & (group >= 0)).nonzero()[:, 0]
    while len(left):
        near, weight = graph.near[left], graph.weight[left]
        offer = torch.where(group[near] == group[left, None], label[near], NONE)
        offer = torch.where(weight > 0, offer, NONE)
        front = (offer >= 0).any(1)
        if not front.any():
            break
        offer, weight = offer[front], weight[front] * (offer[front] >= 0)
        same = offer[:, :, None] == offer[:, None]
        support = (same * weight[:, None]).sum(2) * (offer >= 0)
        best = support == support.amax(1, keepdim=True)
        label[left[front]] = torch.where(best, offer, label.max() + 1).amin(1)
        left = left[~front]
    return label


def join_candidates(
    given_up: np.ndarray, border: np.ndarray, cfg: LabelConfig
) -> np.ndarray:
    """Greedy joins on the region graph: each candidate's final label (K,).

    given_up: (K, K) votes that a's points cast for b, so a's own are on the diagonal;
    border: (K, K) symmetric sums of G over the edges between a and b.
    """
    labels = len(given_up)
    assert given_up.shape == border.shape == (labels, labels), border.shape
    cast, border = given_up.astype(np.float64), border.astype(np.float64)
    np.fill_diagonal(border, 0)
    final, alive = np.arange(labels), np.ones(labels, bool)
    while alive.sum() > 1:
        change = cfg.data * (np.diag(cast)[:, None] - cast) - border - cfg.object_cost
        change[(border <= 0) | ~alive[:, None] | ~alive[None]] = np.inf
        a, b = np.unravel_index(change.argmin(), change.shape)
        if change[a, b] >= 0:
            break
        cast[b] += cast[a]
        border[b] += border[a]
        border[:, b] += border[:, a]
        border[b, b] = 0
        alive[a] = False
        final[final == a] = b
    return final


def given_up(z: Tensor, cast: Ballots, pixels: Tensor, count: int) -> Tensor:
    """Votes (count, count) that the pixels of candidate a cast for candidate b."""
    own = z[cast.voter] >= 0
    voter, label, weight = (x[own] for x in cast)
    pair = z[voter] * count + label
    return total(pair, weight * pixels[voter], count**2).reshape(count, count)


def borders(z: Tensor, graph: Graph, count: int) -> Tensor:
    """Sum the weights (count, count) of the edges between two candidates."""
    other = torch.where(graph.weight > 0, z[graph.near], NONE)
    p, slot = ((other >= 0) & (z[:, None] >= 0) & (other != z[:, None])).nonzero(
        as_tuple=True
    )
    pair = z[p] * count + other[p, slot]
    return total(pair, graph.weight[p, slot], count**2).reshape(count, count)


# --- all of it ------------------------------------------------------------------------


def read_masks(linked: Segmentation, device: torch.device) -> tuple[Masks, dict]:
    """Return the masks as tensors, and the class of each output segment.

    Segments 0 to C - 1 are the classes, for stuff; C + k is candidate k.
    """
    names = sorted(set(linked.classes.values()))
    things = [i for i, c in linked.classes.items() if c not in STUFF]
    number = {c: k for k, c in enumerate(names)}
    size = max(int(linked.instance_ids.max()), *linked.classes) + 1
    group, thing = torch.full((2, size), NONE, device=device)
    score = torch.zeros(size, device=device)
    for i, c in linked.classes.items():
        group[i], score[i] = number[c], linked.scores.get(i, 1.0)
    for k, i in enumerate(things):
        thing[i] = k
    solid = torch.tensor([c not in STUFF for c in names], device=device)
    kind = torch.tensor([number[linked.classes[i]] for i in things], device=device)
    ids = torch.from_numpy(linked.instance_ids).to(device)
    segments = dict(enumerate(names)) | {
        len(names) + k: linked.classes[i] for k, i in enumerate(things)
    }
    return Masks(ids, score, group, thing, solid, kind.long()), segments


def decide(  # noqa: PLR0913, PLR0917 - what is asked, on which graph, what is known
    unary: Tensor, cast: Ballots, kind: Tensor, graph: Graph, cfg: LabelConfig,
    known: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """Class (K,), C for *nothing*, and candidate (K,) of every row, before joins."""
    tie = Graph(graph.near, cfg.smooth * graph.weight)
    group, _ = classify(unary, tie, cfg.iterations, cfg.gap, known[0])
    return group, candidates_at(group, cast, kind, graph, known[1])


@torch.no_grad()
def label_points(  # noqa: PLR0913, PLR0917 - pixels, their cameras, the masks
    points: Tensor, normals: Tensor, depth: Tensor, cameras: Cameras,
    linked: Segmentation, cfg: LabelConfig, asked: list[int] | None = None,
) -> Segmentation:  # fmt: skip
    """Label every pixel of V depth maps from masks that are linked across the views.

    points, normals: (V, H, W, 3) of the pixels, normals unit and towards the camera.
    Floor, wall and ceiling become one segment each. A mask whose id has no class counts
    as no mask. asked: the views the detector saw, None for all; others have no vote.
    """
    shape, device = tuple(depth.shape), depth.device
    assert points.shape == normals.shape == (*shape, 3), normals.shape
    assert linked.instance_ids.shape == shape, linked.instance_ids.shape
    assert (depth > 0).all() and torch.isfinite(depth).all(), "depth must be positive"
    if not linked.classes:
        return Segmentation.empty(*shape)
    masks, segments = read_masks(linked, device)
    classes, count = len(masks.solid), len(masks.kind)
    spacing = footprint(depth, cameras)
    where = spacing, depth, cameras, cfg

    # --- on knots
    points, normals = points.reshape(-1, 3), normals.reshape(-1, 3)
    knots = knots_of(points, normals, spacing, cfg)
    seen = heard_only(observe(knots.point, knots.normal, *where), asked)
    unary = data_term(seen, masks, cfg.absent) * knots.pixels[:, None]
    cast, unknown = ballots(seen, masks), torch.full_like(knots.pixels, NONE)
    group, z = decide(unary, cast, masks.kind, knots.graph, cfg, (unknown, unknown))

    # --- on the pixels whose knots touch another label, all others fixed
    open_ = touching(torch.where(z >= 0, classes + 1 + z, group), knots.graph)
    ring = open_ | touching(open_.long(), knots.graph)
    here = ring[knots.of].nonzero()[:, 0]
    knot = knots.of[here]
    inner = open_[knot].nonzero()[:, 0]
    near, facing = points[here].float(), normals[here].float()
    seen = heard_only(observe(near[inner], facing[inner], *where), asked)
    unary = torch.zeros(len(here), classes + 1, device=device)
    unary[inner] = data_term(seen, masks, cfg.absent)
    own = ballots(seen, masks)
    own = own._replace(voter=inner[own.voter])
    graph = nearest(near, facing, spacing, cfg)
    known = (torch.where(open_, NONE, x)[knot] for x in (group, z))
    group_here, z_here = decide(unary, own, masks.kind, graph, cfg, tuple(known))

    # --- joins
    given = given_up(torch.where(open_, NONE, z), cast, knots.pixels, count)
    given += given_up(z_here, own, torch.ones_like(knot), count)
    square = (x.cpu().numpy() for x in (given, borders(z_here, graph, count)))
    final = torch.from_numpy(join_candidates(*square, cfg)).to(z)
    group, z = group[knots.of], z[knots.of]
    group[here], z[here] = group_here, z_here
    stuff = torch.cat((~masks.solid, masks.solid.new_zeros(1)))
    out = torch.where(stuff[group], group, NONE)
    out[z >= 0] = classes + final[z[z >= 0]]
    return kept(out.reshape(shape), linked, segments, cfg.least)


def heard_only(seen: Seen, asked: list[int] | None) -> Seen:
    """Take the vote from the views that are not in `asked`; None: all were asked."""
    if asked is not None:
        silent = torch.ones(seen.weight.shape[1], dtype=torch.bool)
        silent[asked] = False
        seen.weight[:, silent.to(seen.weight.device)] = 0
    return seen


def kept(
    out: Tensor, linked: Segmentation, segments: dict[int, str], least: int
) -> Segmentation:
    """Drop things of under `least` pixels and hand the segments (V, H, W) over."""
    size = torch.bincount(out.flatten() + 1, minlength=len(segments) + 1)[1:].tolist()
    stay = [i for i, c in segments.items() if size[i] >= (1 if c in STUFF else least)]
    out = torch.where(torch.isin(out, torch.tensor(stay).to(out)), out, NONE)
    things = [i for i, c in linked.classes.items() if c not in STUFF]
    first = len(segments) - len(things)
    scores = {first + k: linked.scores.get(i, 1.0) for k, i in enumerate(things)}
    return Segmentation(
        out.cpu().numpy().astype(np.int32),
        {i: segments[i] for i in stay},
        {i: scores.get(i, 1.0) for i in stay},
    )
