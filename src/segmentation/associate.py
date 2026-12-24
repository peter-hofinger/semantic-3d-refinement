"""Link per-view instance masks across views by reprojecting them with depth.

Mask a in view i and mask b in view j overlap by the fraction of a's pixels that,
lifted with i's depth and projected into j, land inside b, counting only pixels
that are visible in j (inside the image and in front within a depth tolerance).
Optionally a direction only counts if most of a's pixels inside j's image are
visible there: if a is largely hidden in j, the overlap rests on a sliver of it.
Two masks are linked if both directions overlap enough and their classes agree;
optionally masks of different classes are linked too at a stricter overlap
(near-synonym prompts like "monitor" / "tv" name one object differently per view).
Links are added greedily, strongest first, and never put two masks of the same
view into one object. An object takes the class covering most of its pixels.
With detection scores, low-score masks can be dropped before linking, or kept only
if they end up linked to a mask in another view (false detections rarely reappear
at the same 3D place).
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from torch import Tensor

from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation
from src.segmentation.multicut import multicut as solve_multicut

log = logging.getLogger(__name__)


@dataclass
class Associator:
    """Settings for linking masks across views."""

    min_overlap: float = 0.5  # both directions must reach this
    depth_tolerance: float = (
        0.05  # relative depth difference that still counts as visible
    )
    min_visible: int = 50  # pixels of a mask that must be visible in the other view
    # share of a mask's pixels inside the other view's image that must be visible
    min_visible_fraction: float = 0.0
    # overlap needed to link masks of different classes; None: never link them
    cross_class_overlap: float | None = None
    device: str | None = None  # where overlaps are computed; None: CUDA if available
    # scores as in SAM 3's threshold: a mask passes if its score is above the value
    min_score: float = 0.0  # masks not passing are dropped before linking
    # masks not passing are kept only if linked to a mask in another view
    keep_linked_below: float = 0.0
    # each view is compared with this many most covisible views, and along a maximum
    # spanning tree of all; None: with all views, whose number of pairs is quadratic
    neighbours: int | None = None

    def overlaps(
        self, seg: Segmentation, geometry: Geometry
    ) -> dict[tuple[int, int], float]:
        """Directed overlap a -> b for every pair of masks in different views.

        Each view's labeled pixels are projected into all views it is compared with at
        once, in torch on `device` (CUDA if available), in float64 as the depth's lift.
        """
        device = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        num, height, width = seg.instance_ids.shape
        ids = torch.from_numpy(seg.instance_ids).to(device)
        depth = torch.from_numpy(geometry.depth).to(device, torch.float64)
        points = torch.from_numpy(geometry.world_points()).to(device, torch.float64)
        world_to_cam = torch.from_numpy(np.linalg.inv(geometry.cam_to_world))
        world_to_cam = world_to_cam.to(device, torch.float64)
        k = torch.from_numpy(geometry.intrinsics).to(device, torch.float64)
        stride = num * ID_STRIDE + 1  # ids + 1 of any view, NO_INSTANCE -> 0
        overlap: dict[tuple[int, int], float] = {}
        compared = ~torch.eye(num, dtype=torch.bool)
        if self.neighbours is not None and num > self.neighbours + 1:
            share = covisible_shares(points, depth, world_to_cam, k)
            compared = covisible_graph(share, self.neighbours)
        for i in range(num):
            labeled = (ids[i] >= 0) & (depth[i] > 0)
            src_ids, src_pts = ids[i][labeled].long(), points[i][labeled]
            others = compared[i].nonzero()[:, 0].to(device)
            if not len(src_ids) or not len(others):
                continue
            rot = world_to_cam[others, :3, :3]
            cam = src_pts @ rot.transpose(1, 2) + world_to_cam[others, None, :3, 3]
            z, kj = cam[..., 2], k[others, :, :, None]
            u = torch.floor(kj[:, 0, 0] * cam[..., 0] / z + kj[:, 0, 2])
            v = torch.floor(kj[:, 1, 1] * cam[..., 1] / z + kj[:, 1, 2])
            inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            row, pixel = inside.nonzero(as_tuple=True)
            j, u, v = others[row], u[row, pixel].long(), v[row, pixel].long()
            target = depth[j, v, u]
            # (target view, source mask) as one key; and with the mask landed on
            source = j * stride + src_ids[pixel] + 1
            known = target > 0
            visible = (z[row, pixel] - target).abs() <= self.depth_tolerance * target
            landed = ids[j, v, u].long() + 1
            in_keys, in_frame = torch.unique(source[known], return_counts=True)
            a_keys, a_count = torch.unique(source[visible], return_counts=True)
            pair_keys, n = torch.unique(
                source[visible] * stride + landed[visible], return_counts=True
            )
            at = torch.searchsorted(in_keys, a_keys)  # visible pixels are known ones
            assert bool((in_keys[at] == a_keys).all())  # noqa: S101
            frame = in_frame[at]
            enough = (a_count >= self.min_visible) & (
                a_count >= self.min_visible_fraction * frame
            )
            a_of_pair = torch.searchsorted(a_keys, pair_keys // stride)
            keep = (pair_keys % stride > 0) & enough[a_of_pair]
            a = (pair_keys[keep] // stride % stride - 1).tolist()
            b = (pair_keys[keep] % stride - 1).tolist()
            shares = (n[keep].double() / a_count[a_of_pair[keep]]).tolist()
            overlap.update(zip(zip(a, b, strict=True), shares, strict=True))
        return overlap

    def _needed(self, same_class: bool) -> float:  # noqa: FBT001
        """Overlap a link needs; inf for different classes unless allowed."""
        if same_class:
            return self.min_overlap
        if self.cross_class_overlap is None:
            return np.inf
        return max(self.cross_class_overlap, self.min_overlap)

    def _drop_low(self, seg: Segmentation) -> Segmentation:
        """Remove masks below `min_score` (their pixels become unlabeled)."""
        if self.min_score > 0 or self.keep_linked_below > 0:
            assert seg.scores, "score options need a segmentation with scores"  # noqa: S101
        if self.min_score <= 0:
            return seg
        drop = [m for m, s in seg.scores.items() if s <= self.min_score]
        keep = {m for m in seg.classes if m not in set(drop)}
        return Segmentation(
            np.where(np.isin(seg.instance_ids, drop), NO_INSTANCE, seg.instance_ids),
            {m: seg.classes[m] for m in keep},
            {m: seg.scores[m] for m in keep},
        )

    def associate(
        self,
        seg: Segmentation,
        geometry: Geometry,
        overlap: dict[tuple[int, int], float] | None = None,
        *,
        multicut: bool = False,
    ) -> Segmentation:
        """Give masks that show the same object one shared id.

        `overlap` replaces the reprojection overlaps (E152m's match votes); `multicut`
        clusters by `src.segmentation.multicut` instead of greedy union.
        """
        for i, view_ids in enumerate(seg.instance_ids):
            local = np.unique(view_ids[view_ids >= 0]) // ID_STRIDE
            assert np.all(local == i), f"ids in view {i} are not view-local"  # noqa: S101
        seg = self._drop_low(seg)
        if overlap is None:
            overlap = self.overlaps(seg, geometry)
        group = (self._cut if multicut else self._greedy)(seg, overlap)
        views: dict[int, set[int]] = defaultdict(set)
        for m, r in group.items():
            views[r].add(m // ID_STRIDE)
        roots = {
            m: r
            for m, r in group.items()
            if len(views[r]) > 1 or seg.scores.get(m, 1.0) > self.keep_linked_below
        }
        new_id = {r: n for n, r in enumerate(sorted(set(roots.values())))}
        lookup = np.full(max(seg.classes) + 2, NO_INSTANCE, dtype=np.int32)
        for m, r in roots.items():
            lookup[m] = new_id[r]
        ids = lookup[seg.instance_ids]  # NO_INSTANCE = -1 indexes the last slot
        return Segmentation(
            ids, *object_labels(seg, {m: new_id[r] for m, r in roots.items()})
        )

    def _greedy(
        self, seg: Segmentation, overlap: dict[tuple[int, int], float]
    ) -> dict[int, int]:
        """Mask -> group root by greedy union, strongest link first, one mask a view."""
        pairs = {(min(a, b), max(a, b)) for a, b in overlap}
        edges = sorted(
            (
                (score, a, b)
                for a, b in pairs
                if (score := min(overlap.get((a, b), 0.0), overlap.get((b, a), 0.0)))
                >= self._needed(seg.classes.get(a) == seg.classes.get(b))
            ),
            reverse=True,
        )
        parent = {m: m for m in seg.classes}
        views = {m: {m // ID_STRIDE} for m in seg.classes}

        def root(m: int) -> int:
            while parent[m] != m:
                parent[m] = parent[parent[m]]
                m = parent[m]
            return m

        for _, a, b in edges:
            ra, rb = root(a), root(b)
            if ra != rb and not views[ra] & views[rb]:
                parent[rb] = ra
                views[ra] |= views.pop(rb)
        return {m: root(m) for m in seg.classes}

    def _cut(
        self, seg: Segmentation, overlap: dict[tuple[int, int], float]
    ) -> dict[int, int]:
        """Mask -> group by a minimum cost multicut, one mask a view (E152m, Link-C).

        A pair overlapping in both directions gets w = logit(s) - logit(theta), s the
        smaller direction clipped to [0.01, 0.99] and theta the overlap greedy needs, so
        an edge alone is joined exactly when greedy would join it; inside a group the
        weak overlaps now count against it. A pair seen from one side only carries no
        edge: the other side was not visible enough to judge.
        """
        masks = sorted(seg.classes)
        index = {m: k for k, m in enumerate(masks)}
        weights: dict[tuple[int, int], float] = {}
        for (a, b), forward in overlap.items():
            if a < b and (b, a) in overlap:
                theta = self._needed(seg.classes.get(a) == seg.classes.get(b))
                if np.isfinite(theta):
                    s = float(np.clip(min(forward, overlap[b, a]), 0.01, 0.99))
                    w = np.log(s / (1 - s)) - np.log(theta / (1 - theta))
                    weights[index[a], index[b]] = float(w)
        labels = solve_multicut(len(masks), weights, [m // ID_STRIDE for m in masks])
        return {m: masks[labels.index(labels[index[m]])] for m in masks}


def covisible_shares(
    points: Tensor, depth: Tensor, world_to_cam: Tensor, k: Tensor
) -> Tensor:
    """Share (V, V) of view i's pixels that view j sees within 5 % of its depth.

    Read on every 8th pixel in both directions, which is enough to rank views.
    """
    views, height, width = depth.shape
    out = torch.zeros(views, views, dtype=torch.float64)
    coarse, valid = points[:, ::8, ::8], depth[:, ::8, ::8] > 0
    for i in range(views):
        cam = (
            coarse[i][valid[i]] @ world_to_cam[:, :3, :3].mT
            + world_to_cam[:, None, :3, 3]
        )
        z = cam[..., 2]
        u = torch.floor(k[:, None, 0, 0] * cam[..., 0] / z + k[:, None, 0, 2])
        v = torch.floor(k[:, None, 1, 1] * cam[..., 1] / z + k[:, None, 1, 2])
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        at = v.clamp(0, height - 1) * width + u.clamp(0, width - 1)
        there = depth.flatten(1).gather(1, at.nan_to_num().long())
        out[i] = (inside & ((z - there).abs() <= 0.05 * there)).double().mean(1).cpu()
    return out


def covisible_graph(share: Tensor, most: int) -> Tensor:
    """Symmetric (V, V) bool: each view's `most` best partners and a spanning tree.

    A pair counts by the larger of its two shares. The maximum spanning tree keeps the
    graph in one piece, so that an object can be linked along any chain of views.
    """
    both = torch.maximum(share, share.mT).fill_diagonal_(-1)
    best = both.argsort(dim=1, descending=True, stable=True)[:, :most]
    out = torch.zeros_like(both, dtype=torch.bool).scatter_(1, best, value=True)
    cost = np.triu(2.0 - both.numpy(), 1)  # in [1, 2]: 0 would mean no edge
    a, b = csgraph.minimum_spanning_tree(sparse.csr_matrix(cost)).nonzero()
    out[a, b] = True
    return (out | out.mT).fill_diagonal_(fill_value=False)


def touch_shares(
    seg: Segmentation, geometry: Geometry, side: float
) -> tuple[dict[int, int], dict[tuple[int, int], float]]:
    """Cube count of each object and, per touching pair (a, b), the share of a's cubes.

    Each object's points fall into cubes of the given side; a touches b by the share
    of a's cubes that lie in or next to (26-neighbourhood) a cube of b.
    """
    assert side > 0, side  # noqa: S101
    ids = seg.instance_ids
    assert ids.shape == geometry.depth.shape, (ids.shape, geometry.depth.shape)  # noqa: S101
    labeled = (ids >= 0) & (geometry.depth > 0) & np.isin(ids, list(seg.classes))
    cells = np.floor(geometry.world_points()[labeled] / side).astype(np.int64)
    cells -= cells.min(0) - 1
    span = int(cells.max()) + 2
    key = (cells[:, 0] * span + cells[:, 1]) * span + cells[:, 2]
    cube = np.unique(np.stack([ids[labeled].astype(np.int64), key], 1), axis=0)
    obj, k = cube[:, 0], cube[:, 1]
    steps = np.array(
        [
            (a * span + b) * span + c
            for a in (-1, 0, 1)
            for b in (-1, 0, 1)
            for c in (-1, 0, 1)
        ]
    )
    near = np.unique(
        np.stack([np.repeat(obj, len(steps)), (k[:, None] + steps).ravel()], 1), axis=0
    )
    order = np.argsort(near[:, 1], kind="stable")
    near_obj, near_key = near[order, 0], near[order, 1]
    lo = np.searchsorted(near_key, k, "left")
    n = np.searchsorted(near_key, k, "right") - lo
    a = np.repeat(obj, n)
    b = near_obj[np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
    pairs, count = np.unique(np.stack([a, b], 1)[a != b], axis=0, return_counts=True)
    objects, size = np.unique(obj, return_counts=True)
    cubes = dict(zip(objects.tolist(), size.tolist(), strict=True))
    shares = {
        (int(x), int(y)): c / cubes[int(x)]
        for (x, y), c in zip(pairs.tolist(), count.tolist(), strict=True)
    }
    return cubes, shares


def merge_touching(
    seg: Segmentation, geometry: Geometry, side: float, contact: float
) -> Segmentation:
    """Merge objects of one class whose points touch in 3D (issue #59, E59c).

    Objects of one class merge, transitively, when the smaller one touches the other
    (`touch_shares`) by at least `contact`. SAM 3 often splits one object into part
    masks in a view, which the linking keeps apart (it never joins two masks of one
    view).
    """
    assert 0 < contact <= 1, contact  # noqa: S101
    cubes, shares = touch_shares(seg, geometry, side)
    links = [
        (a, b)
        for (a, b), share in shares.items()
        if seg.classes[a] == seg.classes[b]
        and share >= contact
        and (cubes[a], a) <= (cubes[b], b)
    ]
    return joined(seg, links)


def absorb_parts(
    seg: Segmentation,
    geometry: Geometry,
    side: float,
    absorb: tuple[float, float],
    hosts: set[str] | None = None,
) -> Segmentation:
    """Join each small object to the other-class object it touches most (E59d).

    Object a joins b if a touches b by at least `absorb[0]` and has at most
    `absorb[1]` times b's cubes: a part mask SAM 3 named by a near-synonym (a "desk"
    on a table). Only objects of the `hosts` classes take parts (None: all). Run
    after `merge_touching`, so sizes are those of whole objects. The joined object
    takes the class covering most of its pixels.
    """
    parts = absorbed_pairs(seg, geometry, side, absorb, hosts)
    return joined(seg, [(b, a) for a, (b, _, _) in parts.items()])


def absorbed_pairs(
    seg: Segmentation,
    geometry: Geometry,
    side: float,
    absorb: tuple[float, float],
    hosts: set[str] | None = None,
) -> dict[int, tuple[int, float, float]]:
    """`absorb_parts`'s choice: absorbed object -> (host, contact share, size ratio)."""
    need, ratio = absorb
    assert 0 < need <= 1, need  # noqa: S101
    assert 0 < ratio < 1, ratio  # noqa: S101
    cubes, shares = touch_shares(seg, geometry, side)
    best: dict[int, tuple[float, int]] = {}
    for (a, b), share in shares.items():
        other = seg.classes[a] != seg.classes[b]
        host = hosts is None or seg.classes[b] in hosts
        if other and host and share >= need and cubes[a] <= ratio * cubes[b]:
            best[a] = max(best.get(a, (0.0, b)), (share, b))
    return {a: (b, s, cubes[a] / cubes[b]) for a, (s, b) in best.items()}


CONTAINED = 0.9  # share of a child's points inside its host's box for `contained_in`


def part_tree(
    seg: Segmentation,
    geometry: Geometry,
    side: float,
    absorb: tuple[float, float],
    hosts: set[str] | None = None,
) -> dict[int, tuple[int, str]]:
    """`absorb_parts`' joins kept as edges: child -> (host, kind) (E152f).

    Every pair `absorbed_pairs` returns stays two objects linked child -> host instead
    of one. A child has at most `absorb[1]` < 1 times its host's cubes, so the edges
    form a forest, and joining along all of them is `absorb_parts` (the coarse cut);
    joining none is the input (the fine cut). The kind is `contained_in` if at least
    `CONTAINED` of the child's points lie in its host's axis-aligned box grown by one
    cube side, else `part_of`.
    """
    points = geometry.world_points()
    ok = geometry.depth > 0
    out = {}
    for a, (b, _, _) in absorbed_pairs(seg, geometry, side, absorb, hosts).items():
        child = points[(seg.instance_ids == a) & ok]
        host = points[(seg.instance_ids == b) & ok]
        inside = np.all(
            (child >= host.min(0) - side) & (child <= host.max(0) + side), axis=1
        )
        out[a] = (b, "contained_in" if inside.mean() >= CONTAINED else "part_of")
    return out


def coarse(seg: Segmentation, tree: dict[int, tuple[int, str]]) -> Segmentation:
    """Join every child into its host, transitively: the tree's coarse cut."""
    return joined(seg, [(b, a) for a, (b, _) in tree.items()])


def hierarchy_json(
    seg: Segmentation, tree: dict[int, tuple[int, str]], points: np.ndarray
) -> list[dict]:
    """Every object with its own box and its parent link, as a JSON-ready list."""
    assert points.shape == (*seg.instance_ids.shape, 3), points.shape  # noqa: S101
    out = []
    for i in sorted(seg.classes):
        mine = points[seg.instance_ids == i]
        if not len(mine):
            continue
        low, high = mine.min(0), mine.max(0)
        parent, kind = tree.get(i, (None, None))
        out.append(
            {
                "id": i,
                "name": seg.classes[i],
                "centre": [round(float(x), 3) for x in (low + high) / 2],
                "box": [round(float(x), 3) for x in high - low],
                "pixels": len(mine),
                "parent": parent,
                "edge": kind,
            }
        )
    return out


def claim_unclaimed(
    seg: Segmentation,
    geometry: Geometry,
    side: float,
    claim: tuple[int, int],
    label: str = "otherprop",
) -> Segmentation:
    """Turn 3D-connected unlabelled regions into new objects of class `label` (E83a).

    Most missed GT segments are small objects of the catch-all classes, which are never
    prompted, so no mask covers them. A pixel joins only if no mask lies within
    `claim[0]` pixels in its view (the rims SAM 3 leaves between masks would chain the
    room into one region); its points fall into cubes of the given side, and each
    26-connected set of at least `claim[1]` cubes becomes one object, scored 0 so that
    it ranks last for AP.
    """
    rim, min_cubes = claim
    assert rim >= 0, rim  # noqa: S101
    assert min_cubes >= 1, min_cubes  # noqa: S101
    ids = seg.instance_ids
    assert ids.shape == geometry.depth.shape, (ids.shape, geometry.depth.shape)  # noqa: S101
    near = np.stack(
        [
            ndimage.binary_dilation(v >= 0, iterations=rim) if rim else v >= 0
            for v in ids
        ]
    )
    free = ~near & (geometry.depth > 0)
    if not free.any():
        return seg
    cells = np.floor(geometry.world_points()[free] / side).astype(np.int64)
    cells -= cells.min(0) - 1
    span = int(cells.max()) + 2
    key = (cells[:, 0] * span + cells[:, 1]) * span + cells[:, 2]
    cube, pixel_cube = np.unique(key, return_inverse=True)
    steps = np.array(
        [
            (a * span + b) * span + c
            for a in (-1, 0, 1)
            for b in (-1, 0, 1)
            for c in (-1, 0, 1)
        ]
    )
    target = (cube[:, None] + steps).ravel()
    pos = np.clip(np.searchsorted(cube, target), 0, len(cube) - 1)
    hit = cube[pos] == target
    src = np.repeat(np.arange(len(cube)), len(steps))[hit]
    graph = sparse.coo_matrix((np.ones(hit.sum()), (src, pos[hit])), (len(cube),) * 2)
    _, component = csgraph.connected_components(graph, directed=False)
    sizes = np.bincount(component)
    keep = sizes[component] >= min_cubes
    start = max(seg.classes, default=-1) + 1
    region = np.unique(component[keep])
    new_id = np.full(len(sizes), NO_INSTANCE, dtype=np.int64)
    new_id[region] = start + np.arange(len(region))
    out = ids.copy()
    out[free] = np.where(keep[pixel_cube], new_id[component[pixel_cube]], NO_INSTANCE)
    classes = dict(seg.classes) | {int(start + n): label for n in range(len(region))}
    scores = dict(seg.scores) | {int(start + n): 0.0 for n in range(len(region))}
    return Segmentation(out.astype(np.int32), classes, scores)


def joined(seg: Segmentation, links: list[tuple[int, int]]) -> Segmentation:
    """Join the linked objects (a, b), transitively."""
    parent = {m: m for m in seg.classes}

    def root(m: int) -> int:
        while parent[m] != m:
            parent[m] = parent[parent[m]]
            m = parent[m]
        return m

    for a, b in links:
        parent[root(b)] = root(a)
    roots = {m: root(m) for m in seg.classes}
    new_id = {r: n for n, r in enumerate(sorted(set(roots.values())))}
    lookup = np.full(max(seg.classes) + 2, NO_INSTANCE, dtype=np.int32)
    for m, r in roots.items():
        lookup[m] = new_id[r]
    owner_of = {m: new_id[r] for m, r in roots.items()}
    return Segmentation(lookup[seg.instance_ids], *object_labels(seg, owner_of))


def object_labels(
    seg: Segmentation, owner: dict[int, int]
) -> tuple[dict[int, str], dict[int, float]]:
    """Class and score of each object from its masks (mask id -> object id).

    The class is the one covering most of the object's pixels over all views, the
    score the masks' detection scores weighted by their area.
    """
    masks, area = np.unique(seg.instance_ids, return_counts=True)
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    weighted: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for m, a in zip(masks.tolist(), area.tolist(), strict=True):
        if m not in owner:
            continue
        votes[owner[m]][seg.classes[m]] += a
        if m in seg.scores:
            weighted[owner[m]][0] += a * seg.scores[m]
            weighted[owner[m]][1] += a
    classes = {n: v.most_common(1)[0][0] for n, v in votes.items()}
    return classes, {n: s / a for n, (s, a) in weighted.items()}


def gt_geometry(views: Views, gt: GroundTruth) -> Geometry:
    """Ground-truth depth with the ground-truth cameras: the upper bound."""
    return Geometry(
        depth=gt.depth,
        confidence=(gt.depth > 0).astype(np.float32),
        intrinsics=views.intrinsics,
        cam_to_world=views.cam_to_world,
    )


def main() -> None:
    """Associate a cached per-view segmentation and cache the linked result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path, help="prepared views (.npz)")
    parser.add_argument("segmentation", type=Path, help="per-view Segmentation (.npz)")
    parser.add_argument(
        "--geometry",
        default="gt",
        help="'gt' for rendered ground truth, or a Geometry .npz (e.g. Déjà View)",
    )
    parser.add_argument(
        "--cross-class",
        type=float,
        help="also link masks of different classes at this overlap (default: never); "
        "output name gets _assoc-xc<value>-<geometry>",
    )
    parser.add_argument(
        "--min-visible-fraction",
        type=float,
        default=0.0,
        help="share of a mask's in-image pixels that must be visible in the other view "
        "for its overlap to count (default 0: off); output name gets vf<value>",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="drop masks scoring <= this before linking (needs saved scores); "
        "output name gets ms<value>",
    )
    parser.add_argument(
        "--keep-linked-below",
        type=float,
        default=0.0,
        help="keep masks scoring <= this only if linked to a mask in another view; "
        "output name gets kl<value>",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    views = Views.load(args.views)
    if args.geometry == "gt":
        gt = GroundTruth.load(args.views.with_name(f"gt_{args.views.stem}.npz"))
        geometry, tag = gt_geometry(views, gt), "gt"
    else:
        geometry, tag = Geometry.load(Path(args.geometry)), Path(args.geometry).stem
    seg = Segmentation.load(args.segmentation)
    start = time.perf_counter()
    linked = Associator(
        cross_class_overlap=args.cross_class,
        min_visible_fraction=args.min_visible_fraction,
        min_score=args.min_score,
        keep_linked_below=args.keep_linked_below,
    ).associate(seg, geometry)
    if args.keep_linked_below > 0:
        tag = f"kl{args.keep_linked_below:g}-{tag}"
    if args.min_score > 0:
        tag = f"ms{args.min_score:g}-{tag}"
    if args.min_visible_fraction > 0:
        tag = f"vf{args.min_visible_fraction:g}-{tag}"
    if args.cross_class is not None:
        tag = f"xc{args.cross_class:g}-{tag}"
    out = args.segmentation.with_name(f"{args.segmentation.stem}_assoc-{tag}.npz")
    linked.save(out)
    log.info(
        "%s: %d masks -> %d objects, %.0fs -> %s",
        views.scene_id,
        len(seg.classes),
        len(linked.classes),
        time.perf_counter() - start,
        out,
    )


if __name__ == "__main__":
    main()
