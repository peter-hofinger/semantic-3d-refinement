"""Panoptic labels for points on a surface: votes of all views, one convex energy.

Painting 2D masks onto points leaves every pixel that the detector skipped without a
label, and each pixel with the opinion of its own view alone. Here every point hears all
views that see it, and points close in space share what they heard.

**Votes.** View v sees point x_p, with normal n_p, with weight

    w_pv = [|z_pv - D_v| < d_z] max(0, -r_pv . n_p) exp(-|grad D_v|^2 / s_e^2)

(visible, head-on, away from depth edges; the gradient is relative to the depth). A mask
votes its detection score for its class: psi_p(c) = -sum_v w_pv score. One more label
stands for *nothing here*, with psi_p = 0. A view that sees x_p and has no mask there
speaks against things, psi_p(c) += k w_pv, but not against floor, wall and ceiling: they
may grow into what the detector skipped, objects may not.

**Energy.** On the graph that ties each point to its 8 nearest, never two that face away
from each other (the two sides of a thin wall), the relaxed multilabel Potts model

    min_{u_p in simplex} sum_p <psi_p, u_p> + l sum_pq g_pq |u_p - u_q|_1,
    g_pq = exp(-|x_p - x_q|^2 / (2 h)^2),   h the median footprint of a pixel,

is solved by the primal-dual method of Chambolle and Pock (2011) with their diagonal
steps (Pock and Chambolle 2011) and the exact projection onto the simplex (Held, Wolfe,
Crowder 1974). The dual bounds the minimum, so the duality gap certifies the result.

**Objects.** Candidates are the linked masks of the thing classes; a point takes the
candidate of its class with the most votes. Joining candidate a to its neighbour b
changes the cost by

    a_d (votes a's points cast for a, minus those for b) - sum_{border} g_pq - F,

F the cost of describing one more object (label costs, Delong et al. 2012); the best
join is taken until none lowers it. Objects under `least` pixels over all views are
dropped.

Weights are E158's, chosen on dev. Left out because labels did not need them (E158j,
E158j-2): a filter for flying points, weights that fall at creases, smoothed normals.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import Tensor
from torch.nn.functional import normalize

from src.reconstruction.visible_points import footprint
from src.refinement.cameras import Cameras, lift, project
from src.segmentation.base import NO_INSTANCE as NONE
from src.segmentation.base import Segmentation

STUFF = frozenset({"floor", "wall", "ceiling"})
CHECK = 50  # iterations between two readings of the duality gap
PART, ROWS = 8, 1 << 18  # classes and points handled at once, for memory
SOLVED = 1_600_000  # points per Potts problem, for a 10 GB card


@dataclass(frozen=True, kw_only=True)
class LabelConfig:
    """Set in `configs/panoptic_surface.yaml`; h is the median footprint of a pixel."""

    slack: float  # d_z relative to depth, at least 2 h
    edge: float  # s_e, relative depth change per pixel
    absent: float  # k
    neighbours: int
    span: float  # longest edge, in h
    length: float  # in h, where g falls to 1 / e
    smooth: float  # l
    iterations: int
    gap: float  # stop at this duality gap relative to |E|
    data: float  # a_d, per point whose votes are all for its own mask
    object_cost: float  # F
    least: int  # pixels of a thing over all views


@dataclass(frozen=True)
class Seen:
    """Point p's pixel (int16) and weight in every view (N, V); 0 where unseen."""

    u: Tensor
    v: Tensor
    weight: Tensor


@torch.no_grad()
def observe(  # noqa: PLR0913, PLR0917 - points, the views that see them, the settings
    points: Tensor, normals: Tensor, spacing: float,
    depth: Tensor, cameras: Cameras, cfg: LabelConfig,
) -> Seen:  # fmt: skip
    """Weigh every point in every view (the module's w_pv)."""
    assert points.shape == normals.shape == (len(points), 3), points.shape
    views, height, width = depth.shape
    points, normals = points.to(depth), normals.to(depth)
    _, centre = cameras.rotation_centre()
    down, across = (torch.gradient(depth, dim=axis)[0] / depth for axis in (1, 2))
    calm = torch.exp(-(down**2 + across**2) / cfg.edge**2)
    us, vs, weights = [], [], []
    for view in range(views):
        image, z = project(points, cameras, view)
        pixel = image.round()
        inside = (z > 0) & (pixel >= 0).all(-1)
        inside &= (pixel[:, 0] < width) & (pixel[:, 1] < height)
        u = pixel[:, 0].clamp(0, width - 1).long()
        v = pixel[:, 1].clamp(0, height - 1).long()
        there = depth[view, v, u]
        near = inside & ((z - there).abs() < (cfg.slack * there).clamp_min(2 * spacing))
        ray = normalize(points - centre[view], dim=-1)
        facing = (-(ray * normals).sum(-1)).clamp_min(0)
        us.append(u.short())
        vs.append(v.short())
        weights.append((near * facing * calm[view, v, u]).float())
    out = Seen(torch.stack(us, 1), torch.stack(vs, 1), torch.stack(weights, 1))
    assert torch.isfinite(out.weight).all(), "a vote is not finite"
    return out


def votes(
    seen: Seen, ids: Tensor, label_of: Tensor, score_of: Tensor, labels: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Sparse votes (point, label, weight), one entry per pair, sorted by point.

    ids: (V, H, W) mask ids; label_of and score_of: per mask id, label NONE is no vote.
    """
    count, views = seen.weight.shape
    key = torch.zeros(0, dtype=torch.int64, device=ids.device)
    value = torch.zeros(0, device=ids.device)
    for view in range(views):
        mask = ids[view, seen.v[:, view].long(), seen.u[:, view].long()].long()
        label = torch.where(mask >= 0, label_of[mask.clamp_min(0)], NONE)
        at = ((label >= 0) & (seen.weight[:, view] > 0)).nonzero()[:, 0]
        new = seen.weight[at, view] * score_of[mask[at]]
        key, where = torch.unique(
            torch.cat((key, at * labels + label[at])), return_inverse=True
        )
        value = torch.zeros(len(key), device=key.device).index_add_(
            0, where, torch.cat((value, new.float()))
        )
    assert not len(key) or int(key[-1]) < count * labels
    return key // labels, key % labels, value


def unmasked(seen: Seen, ids: Tensor, label_of: Tensor) -> Tensor:
    """Sum the weight (N,) of the views that see a point where no labelled mask is."""
    out = torch.zeros(len(seen.weight), device=seen.weight.device)
    for view in range(seen.weight.shape[1]):
        mask = ids[view, seen.v[:, view].long(), seen.u[:, view].long()].long()
        bare = (mask < 0) | (label_of[mask.clamp_min(0)] == NONE)
        out += seen.weight[:, view] * bare
    return out


def graph_of(
    points: Tensor, normals: Tensor, spacing: float, cfg: LabelConfig
) -> tuple[Tensor, Tensor]:
    """Edges (E, 2) of the graph, once each, and their weights g (E,)."""
    at = points.cpu().numpy()
    tree = cKDTree(at, balanced_tree=False, compact_nodes=False)
    reach = cfg.span * spacing
    near = tree.query(at, cfg.neighbours + 1, distance_upper_bound=reach, workers=-1)[1]
    near = torch.from_numpy(near).to(points.device)
    own = torch.arange(len(at), device=points.device)[:, None].expand_as(near)
    real = (near != own) & (near < len(at))
    pairs = torch.stack((own[real], near[real]), 1).sort(1).values
    key = torch.unique(pairs[:, 0] * len(at) + pairs[:, 1])
    p, q = key // len(at), key % len(at)
    facing = (normals[p] * normals[q]).sum(-1) > 0
    p, q = p[facing], q[facing]
    far = (points[p] - points[q]).square().sum(-1) / (cfg.length * spacing) ** 2
    return torch.stack((p, q), 1), torch.exp(-far).float()


def onto_simplex(x: Tensor) -> Tensor:
    """Euclidean projection of the rows (N, C) onto the probability simplex."""
    ordered = x.sort(dim=1, descending=True).values
    excess = ordered.cumsum(1) - 1
    rank = torch.arange(1, x.shape[1] + 1, device=x.device)
    last = (ordered * rank > excess).sum(1, keepdim=True)
    return (x - excess.gather(1, last - 1) / last).clamp_min(0)


def sum_at(ends: tuple[Tensor, ...], value: Tensor, count: int) -> Tensor:
    """Sum of the edge values (E,) at each of the edges' ends, per point (count,)."""
    out = torch.zeros(count, device=value.device, dtype=value.dtype)
    for end in ends:
        out.index_add_(0, end, value)
    return out


@torch.no_grad()
def settled(unary: Tensor, edges: Tensor, weight: Tensor) -> Tensor:
    """Labels (N,) that every minimizer of `potts` shares, NONE where undecided.

    Moving mass d at p from other classes to k = argmin psi_p saves at least d m, m the
    margin to the second class, and saves 2 d g at a neighbour already settled on k; any
    other neighbour can charge at most 2 d g. So k is certain wherever

        m + 2 sum_{q settled on k} g_pq > 2 sum_{other q} g_pq,

    and each settled point may settle its neighbours.
    """
    count = len(unary)
    assert unary.shape[1] > 1, "one class leaves nothing to decide"
    p, q = edges.unbind(1)
    low, best = unary.topk(2, dim=1, largest=False)
    margin, best = low[:, 1] - low[:, 0], best[:, 0]
    total = sum_at((p, q), weight, count)
    label = torch.full_like(best, NONE)
    while True:
        helps = sum_at((p,), weight * (label[q] == best[p]), count)
        helps += sum_at((q,), weight * (label[p] == best[q]), count)
        new = (label == NONE) & (margin + 4 * helps > 2 * total * (1 + 1e-5))
        if not new.any():
            return label
        label[new] = best[new]


@torch.no_grad()
def classify(
    unary: Tensor, edges: Tensor, weight: Tensor, iterations: int, tolerance: float
) -> tuple[Tensor, Tensor, float, float]:
    """Best class, its relaxed value, the gap and the share of points left to solve.

    `potts` runs only on the points that `settled` leaves: an edge to a neighbour
    settled on k costs 2 g (1 - u_pk), which is linear and moves into the unary term.
    What is left falls into thousands of pieces without a common edge, so any grouping
    of whole pieces has the same minimizer; the gap is the largest of the groups'.
    """
    label = settled(unary, edges, weight)
    free = label == NONE
    sure, gap = torch.ones(len(unary), device=unary.device), 0.0
    if free.any():
        number = free.cumsum(0) - 1
        rest = unary[free]
        for p, q in (edges.unbind(1), edges.flip(1).unbind(1)):
            tied = free[p] & ~free[q]
            rest.index_put_(
                (number[p[tied]], label[q[tied]]), -2 * weight[tied], accumulate=True
            )
        inner = free[edges].all(1)
        graph, tie = number[edges[inner]], weight[inner]
        value, chosen = rest[:, 0].clone(), label[free]
        group = groups(graph, len(rest), SOLVED)
        for i in range(int(group.max()) + 1):
            mine, own = group == i, group[graph[:, 0]] == i
            local = mine.cumsum(0) - 1
            u, left = potts(
                rest[mine], local[graph[own]], tie[own], (iterations, tolerance)
            )
            value[mine], chosen[mine] = u.max(1)
            gap = max(gap, left)
        label[free], sure[free] = chosen, value.to(sure)
    return label, sure, gap, float(free.double().mean())


def groups(edges: Tensor, count: int, most: int) -> Tensor:
    """Pack whole connected pieces into groups of about `most` points, (count,)."""
    p, q = edges.cpu().numpy().T
    graph = coo_matrix((np.ones(len(p), np.int8), (p, q)), shape=(count, count))
    piece = connected_components(graph, directed=False)[1]
    group = (np.bincount(piece).cumsum() - 1) // most
    return torch.from_numpy(np.unique(group, return_inverse=True)[1][piece]).to(edges)


@torch.no_grad()
def potts(
    unary: Tensor, edges: Tensor, weight: Tensor, stop: tuple[int, float]
) -> tuple[Tensor, float]:
    """Minimize <unary, u> + sum_e weight_e |u_p - u_q|_1 over simplices (N, C).

    `stop`: the most iterations, and the relative duality gap that ends them earlier.
    The dual lives in +-weight and u in [0, 1], so the dual step is scaled by the mean
    weight and the primal one by its inverse; their product, which convergence needs
    bounded, stays that of the diagonal steps.
    Returns u and the relative duality gap (E(u) - bound) / max(|E(u)|, 1).
    """
    (count, labels), (iterations, tolerance) = unary.shape, stop
    p, q = edges.unbind(1)
    assert weight.shape == (len(edges),) and (weight >= 0).all(), weight.shape
    degree = sum_at((p, q), torch.ones_like(weight), count).clamp_min(1)
    pace = float(weight.mean()) if len(weight) else 1.0
    step, limit = 1 / (pace * degree[:, None]), weight[:, None]
    u = torch.full_like(unary, 1 / labels)
    ahead, dual, gap = u, unary.new_zeros(len(edges), labels), float("inf")

    def pulled() -> Tensor:
        """K^T dual + unary."""
        return unary.clone().index_add_(0, p, dual).index_add_(0, q, -dual)

    for i in range(1, iterations + 1):
        for some in torch.arange(labels).split(PART):
            c = slice(int(some[0]), int(some[-1]) + 1)
            step_up = (
                ahead[:, c][p].sub_(ahead[:, c][q]).mul_(pace / 2).add_(dual[:, c])
            )
            dual[:, c] = torch.clamp(step_up, -limit, limit)
        new = pulled().mul_(-step).add_(u)
        for rows in new.split(ROWS):
            rows.copy_(onto_simplex(rows))
        ahead, u = u.neg_().add_(new, alpha=2), new
        if i % CHECK == 0 or i == iterations:
            jumps = sum(
                float((x[p].sub_(x[q]).abs_().sum(1) * weight).double().sum())
                for x in u.split(PART, dim=1)
            )
            energy = float((unary * u).double().sum()) + jumps
            bound = float(pulled().amin(1).double().sum())
            gap = (energy - bound) / max(abs(energy), 1.0)
            if gap < tolerance:
                break
    assert torch.isfinite(u).all(), "Chambolle-Pock diverged"
    return u, gap


def spread(
    label: Tensor, group: Tensor, edges: Tensor, weight: Tensor, sweeps: int = 2000
) -> Tensor:
    """Give each point labelled NONE the label its neighbours of the same group favour.

    Every sweep moves the labelled front by one edge, by the largest summed weight.
    """
    p, q = torch.cat((edges, edges.flip(1))).unbind(1)
    w = torch.cat((weight, weight))
    same = (group[p] == group[q]) & (group[p] >= 0)
    p, q, w = p[same], q[same], w[same]
    label = label.clone()
    labels = int(label.max()) + 1 if len(label) else 0
    for _ in range(sweeps):
        active = (label[p] == NONE) & (label[q] != NONE)
        if not active.any():
            break
        key, where = torch.unique(
            p[active] * labels + label[q[active]], return_inverse=True
        )
        total = torch.zeros(len(key), device=w.device).index_add_(0, where, w[active])
        order = total.argsort(stable=True)
        label[key[order] // labels] = key[order] % labels
        p, q, w = (t[(label[p] == NONE)] for t in (p, q, w))
    return label


def join_candidates(
    given_up: np.ndarray, border: np.ndarray, cfg: LabelConfig
) -> np.ndarray:
    """Greedy joins on the region graph: each candidate's final label (K,).

    given_up: (K, K) votes that a's points cast for b, so a's own are on the diagonal;
    border: (K, K) symmetric sums of g over the edges between a and b.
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


def table(
    linked: Segmentation, label: dict[int, int], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Label and score of every mask id, as `votes` reads them."""
    size = max(int(linked.instance_ids.max()), *linked.classes) + 1
    label_of = torch.full((size,), NONE, device=device)
    score_of = torch.zeros(size, device=device)
    for i, own in label.items():
        label_of[i], score_of[i] = own, linked.scores.get(i, 1.0)
    return label_of, score_of


def objects_at(
    group: Tensor, cast: tuple[Tensor, Tensor, Tensor], kind: Tensor,
    graph: tuple[Tensor, Tensor], cfg: LabelConfig,
) -> Tensor:  # fmt: skip
    """Return the joined candidate (N,) of every point on a thing, else NONE.

    group: (N,) class; cast: `votes` for the K candidates; kind: (K,) their classes.
    """
    (at, label, value), (edges, g), count = cast, graph, len(kind)
    total = torch.zeros(len(group), device=g.device).index_add_(0, at, value)
    value = value / total.clamp_min(1e-9)[at]
    fits = kind[label] == group[at]
    order = value[fits].argsort(stable=True)
    z = torch.full_like(group, NONE)
    z[at[fits][order]] = label[fits][order]
    z = spread(z, torch.where(torch.isin(group, kind), group, NONE), edges, g)
    own = z[at] >= 0
    code = z[at][own] * count + label[own]
    given = torch.bincount(code, value[own].double(), count**2)
    p, q = z[edges].unbind(1)
    both = (p >= 0) & (q >= 0) & (p != q)
    code = torch.cat((p[both] * count + q[both], q[both] * count + p[both]))
    border = torch.bincount(code, g[both].double().repeat(2), count**2)
    square = (x.reshape(count, count).cpu().numpy() for x in (given, border))
    final = torch.from_numpy(join_candidates(*square, cfg)).to(z)
    return torch.where(z >= 0, final[z.clamp_min(0)], NONE)


@torch.no_grad()
def label_points(
    normals: Tensor, depth: Tensor, cameras: Cameras,
    linked: Segmentation, cfg: LabelConfig,
) -> Segmentation:  # fmt: skip
    """Label every pixel of V depth maps from masks that are linked across the views.

    normals: (V, H, W, 3), unit, towards each pixel's camera. Floor, wall and ceiling
    become one segment each. A mask whose id has no class counts as no mask. The votes
    for the candidates wait in main memory while the energy is solved: 20 views of
    504 x 336 fill a 10 GB card.
    """
    shape, device = tuple(depth.shape), depth.device
    assert normals.shape == (*shape, 3), normals.shape
    assert linked.instance_ids.shape == shape, linked.instance_ids.shape
    assert (depth > 0).all() and torch.isfinite(depth).all(), "depth must be positive"
    if not linked.classes:
        return Segmentation.empty(*shape)
    names = sorted(set(linked.classes.values()))
    things = [i for i, c in linked.classes.items() if c not in STUFF]
    number = {c: k for k, c in enumerate(names)}
    solid = torch.tensor([c not in STUFF for c in names], device=device)
    kind = torch.tensor([number[linked.classes[i]] for i in things], device=device)

    spacing = footprint(depth, cameras)
    points = lift(depth, cameras).reshape(-1, 3).float()
    normals = normals.reshape(-1, 3).float()
    ids = torch.from_numpy(linked.instance_ids).to(device)
    seen = observe(points, normals, spacing, depth, cameras, cfg)
    label_of, score_of = table(
        linked, {i: number[c] for i, c in linked.classes.items()}, device
    )
    unary = torch.zeros(len(points), len(names) + 1, device=device)
    at, label, value = votes(seen, ids, label_of, score_of, len(names))
    unary[at, label] = -value
    unary[:, :-1] += cfg.absent * unmasked(seen, ids, label_of)[:, None] * solid
    index = {i: k for k, i in enumerate(things)}
    cast = votes(seen, ids, *table(linked, index, device), max(len(things), 1))
    cast = tuple(x.cpu() for x in cast)
    del seen, at, label, value
    edges, g = graph_of(points, normals, spacing, cfg)
    del points, normals, ids
    torch.cuda.empty_cache()

    group, sure, *_ = classify(unary, edges, cfg.smooth * g, cfg.iterations, cfg.gap)
    del unary
    group = torch.where((sure > 0.5) & (group < len(names)), group, NONE)  # noqa: PLR2004 - a majority of the relaxed mass
    out = torch.where(torch.isin(group, solid.nonzero()), NONE, group)
    if things:
        cast = tuple(x.to(device) for x in cast)
        z = objects_at(group, cast, kind, (edges, g), cfg)
        out = torch.where(z >= 0, z + len(names), out)

    classes = dict(enumerate(names)) | {
        len(names) + k: linked.classes[i] for k, i in enumerate(things)
    }
    scores = {len(names) + k: linked.scores.get(i, 1.0) for k, i in enumerate(things)}
    found, count = (x.tolist() for x in torch.unique(out, return_counts=True))
    kept = [
        i for i, n in zip(found, count, strict=True)
        if i != NONE and (n >= cfg.least or classes[i] in STUFF)
    ]  # fmt: skip
    out = torch.where(torch.isin(out, torch.tensor(kept).to(out)), out, NONE)
    return Segmentation(
        out.reshape(shape).cpu().numpy().astype(np.int32),
        {i: classes[i] for i in kept},
        {i: scores.get(i, 1.0) for i in kept},
    )
