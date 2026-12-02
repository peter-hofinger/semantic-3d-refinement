"""Tighten mask borders with the other views (issue #109).

SAM 3 cuts each view on its own, so a mask's border bleeds differently in every view;
E59a's oracle that leaves 2 px around every border out of the score lifts val PQ from
0.258 to 0.362. A pixel near a border sees the same surface as pixels of other views:
`multiview.find_matches` lifts it with Deja View's depth into the neighbour views and
keeps the matches where the two views' depths agree, so occluded pixels drop out. The
label each match lands on is a vote, also near that view's own borders: the bleed sits
next to the object's border in every view, so leaving those out would leave a bled
pixel without votes, and the bleed differs from view to view, so the majority still
decides. A pixel within `radius` of a border takes the label most of its votes name, if
at least `min_votes` views name it and they are a majority. Pixels farther from borders
never change, nor does any segment's class.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import maximum_filter

from src.refinement.multiview import Matches, Scene, project
from src.segmentation.base import NO_INSTANCE


def border_band(ids: np.ndarray, radius: int) -> np.ndarray:
    """Mark pixels within `radius` px (chessboard) of a label change in their view."""
    assert ids.ndim == 3, ids.shape  # noqa: S101, PLR2004
    edge = np.zeros(ids.shape, dtype=bool)
    dx, dy = ids[:, :, 1:] != ids[:, :, :-1], ids[:, 1:] != ids[:, :-1]
    edge[:, :, 1:] |= dx
    edge[:, :, :-1] |= dx
    edge[:, 1:] |= dy
    edge[:, :-1] |= dy
    if radius == 0:
        return edge
    return maximum_filter(edge, size=(1, 2 * radius + 1, 2 * radius + 1))


def matched_labels(
    ids: np.ndarray, scene: Scene, matches: Matches
) -> tuple[np.ndarray, np.ndarray]:
    """Return each match's flat source pixel and the flat pixel it lands on."""
    _, h, w = ids.shape
    depth = scene.depth.reshape(-1)[matches.src].double()
    x = matches.offset.double() + depth[:, None] * matches.direction.double()
    u, r, z = project(x, scene.k[matches.dst].double())
    u, r = torch.round(u).long(), torch.round(r).long()
    inside = (u >= 0) & (u < w) & (r >= 0) & (r < h) & (z > 0)
    target = matches.dst * h * w + r * w + u
    return matches.src[inside].cpu().numpy(), target[inside].cpu().numpy()


def vote_borders(
    ids: np.ndarray, scene: Scene, matches: Matches, radius: int, min_votes: int
) -> np.ndarray:
    """Relabel border pixels by the labels the other views see on the same surface."""
    assert ids.shape == tuple(scene.depth.shape), (ids.shape, scene.depth.shape)  # noqa: S101
    assert radius >= 0 and min_votes >= 1, (radius, min_votes)  # noqa: S101, PT018
    flat, band = ids.reshape(-1), border_band(ids, radius).reshape(-1)
    src, target = matched_labels(ids, scene, matches)
    use = band[src] & (flat[target] != NO_INSTANCE)
    src, label = src[use], flat[target[use]].astype(np.int64)
    out = flat.copy()
    if len(src) == 0:
        return out.reshape(ids.shape)
    (s, lab), count = np.unique(np.stack([src, label]), axis=1, return_counts=True)
    total = np.bincount(s, weights=count, minlength=len(flat))[s]
    order = np.lexsort((-count, s))  # per source pixel, its most voted label first
    first = order[np.r_[True, s[order][1:] != s[order][:-1]]]
    win = first[(count[first] >= min_votes) & (2 * count[first] > total[first])]
    out[s[win]] = lab[win]
    return out.reshape(ids.shape)
