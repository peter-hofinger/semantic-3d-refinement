"""Optical hypotheses for mirrors and glass, and a dual-mode prior that repairs them.

A feed-forward backbone commits to one depth per pixel. On a mirror it may rebuild the
mirrored room, on clear glass the room behind the pane; both put points behind the
physical plane that frames the region (issue #152, E152c, E152d).

Local test (T9, training-free). Fit the frame's plane n x = o (RANSAC, then least
squares on the inliers) to the backbone's points on a ring around a region, n towards
the camera. Let d(x) = n x - o. The region's points decide between
  H0 diffuse  the region lies on its own surface: median(-d) <= behind_m;
  H1 mirror   it lies behind, and its reflection x' = x - 2 d(x) n lands on the room
              that the backbone built in front of the plane: median NN distance of x'
              to the room <= mirror_m;
  H2 glass    it lies behind, and its reflection lands in empty space.
A planar mirror is an exact virtual camera (reflection is an isometry with det -1), so
behind-the-plane points of a mirror are the room's points reflected; a pane shows
geometry that the reflection does not explain. This is the plane-symmetry argument of
Mirror3D (Tan et al., 3DV 2021, Sec. 3) applied to a backbone's points.

Dual-mode prior. An external model predicts per view the depth and normals of the
physical surface (mode A, mirrors and glass as flat surfaces) and of what is seen in or
through it (mode B). Where A and B disagree by more than `log_tol` in log depth or
`angle_deg` in normal, the pixel is optical, with no class detector. A backbone
followed the mode whose depth, scaled onto it by the median ratio on the pixels where
both modes agree, is closer in log depth. The repair replaces flagged pixels by mode A
scaled the same way and drops flying points (a large log-depth jump to a neighbour).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

H0, H1, H2 = "diffuse", "mirror", "glass"


def fit_plane(
    points: np.ndarray, tol: float, iters: int = 256, seed: int = 0
) -> tuple[np.ndarray, float, float]:
    """RANSAC plane n x = o through (N, 3) points, refitted on inliers; inlier share."""
    assert points.ndim == 2 and points.shape[1] == 3 and len(points) >= 3, points.shape  # noqa: PLR2004
    assert np.isfinite(points).all() and tol > 0
    rng = np.random.default_rng(seed)
    best, best_count = np.zeros(len(points), dtype=bool), -1
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-12:  # noqa: PLR2004 - collinear sample
            continue
        normal /= np.linalg.norm(normal)
        inliers = np.abs(points @ normal - normal @ a) < tol
        if inliers.sum() > best_count:
            best, best_count = inliers, int(inliers.sum())
    assert best_count >= 3, "no plane"  # noqa: PLR2004
    centre = points[best].mean(0)
    normal = np.linalg.svd(points[best] - centre, full_matrices=False)[2][2]
    share = float((np.abs((points - centre) @ normal) < tol).mean())
    return normal, float(normal @ centre), share


def facing(
    normal: np.ndarray, offset: float, eye: np.ndarray
) -> tuple[np.ndarray, float]:
    """Flip the plane's normal, if needed, so that the eye is in front of it."""
    return (normal, offset) if normal @ eye - offset >= 0 else (-normal, -offset)


def reflect(points: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Mirror image (N, 3) of points across the plane n x = o, |n| = 1."""
    assert abs(np.linalg.norm(normal) - 1) < 1e-6, normal  # noqa: PLR2004
    return points - 2 * (points @ normal - offset)[:, None] * normal


@dataclass(frozen=True)
class Verdict:
    """The chosen hypothesis of one region and the statistics that chose it."""

    label: str
    behind_m: float  # median depth of the region's points behind the frame plane
    mirror_m: float  # median distance of their reflections to the room, inf if none
    frame_inliers: float  # share of the ring on the fitted plane


def judge_region(  # noqa: PLR0913 - the region, its frame, the room and three tolerances
    inside: np.ndarray,
    ring: np.ndarray,
    room: np.ndarray,
    eye: np.ndarray,
    *,
    plane_tol: float,
    behind_m: float,
    mirror_m: float,
) -> tuple[Verdict, tuple[np.ndarray, float]]:
    """Decide H0, H1 or H2 for a region (see module); also return the frame plane."""
    assert inside.ndim == ring.ndim == room.ndim == 2, (inside.shape, ring.shape)  # noqa: PLR2004
    normal, offset, share = fit_plane(ring, plane_tol)
    normal, offset = facing(normal, offset, eye)
    depth = -(inside @ normal - offset)
    behind = float(np.median(depth))
    if behind <= behind_m:
        return Verdict(H0, behind, float("inf"), share), (normal, offset)
    back = inside[depth > behind_m]
    front = room[room @ normal - offset > plane_tol]
    if not len(front):
        return Verdict(H2, behind, float("inf"), share), (normal, offset)
    gap = float(np.median(cKDTree(front).query(reflect(back, normal, offset))[0]))
    label = H1 if gap <= mirror_m else H2
    return Verdict(label, behind, gap, share), (normal, offset)


def snap_depth(
    rays: np.ndarray, normal: np.ndarray, offset: float, origin: np.ndarray
) -> np.ndarray:
    """Ray parameter t (N,) at which origin + t ray meets the plane; inf if parallel."""
    along = rays @ normal
    t = (offset - origin @ normal) / np.where(np.abs(along) > 1e-9, along, np.nan)  # noqa: PLR2004
    return np.where(np.isfinite(t) & (t > 0), t, np.inf)


@dataclass
class DualModePrediction:
    """Per-view depth and normals of the physical surface (A) and of the seen one (B).

    On-disk schema (`save`, `load`): one .npz per scene with float32 arrays
    depth_surface, depth_reflected (V, H, W) in any shared scale, > 0 where valid;
    normal_surface, normal_reflected (V, H, W, 3) unit vectors in the camera frame
    (OpenCV: x right, y down, z forward); optional valid (V, H, W) bool and
    confidence_surface, confidence_reflected (V, H, W) in [0, 1].
    """

    depth_surface: np.ndarray
    normal_surface: np.ndarray
    depth_reflected: np.ndarray
    normal_reflected: np.ndarray
    valid: np.ndarray | None = None
    confidence_surface: np.ndarray | None = None
    confidence_reflected: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Check shapes, dtypes and ranges."""
        shape = self.depth_surface.shape
        assert len(shape) == 3 and self.depth_reflected.shape == shape, shape  # noqa: PLR2004
        for n in (self.normal_surface, self.normal_reflected):
            assert n.shape == (*shape, 3), n.shape
            assert np.allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-3)
        if self.valid is None:
            self.valid = (self.depth_surface > 0) & (self.depth_reflected > 0)
        assert self.valid.shape == shape and self.valid.dtype == bool
        for d in (self.depth_surface, self.depth_reflected):
            assert np.isfinite(d[self.valid]).all() and (d[self.valid] > 0).all()
        for c in (self.confidence_surface, self.confidence_reflected):
            assert c is None or (c.shape == shape and ((c >= 0) & (c <= 1)).all())

    def save(self, path: Path) -> None:
        """Write the schema above."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        np.savez_compressed(path, **{k: v for k, v in arrays.items() if v is not None})

    @classmethod
    def load(cls, path: Path) -> DualModePrediction:
        """Read the schema above."""
        with np.load(path) as f:
            return cls(**{k: f[k] for k in f.files})


@runtime_checkable
class DualModeOpticalPrior(Protocol):
    """Predicts both optical modes for a scene's views (V, H, W, 3) uint8."""

    def predict(self, images: np.ndarray) -> DualModePrediction:
        """Both modes for every view."""
        ...


@dataclass(frozen=True)
class CachedPrior:
    """A DualModeOpticalPrior that reads one .npz per scene from a folder."""

    root: Path
    scene: str

    def predict(self, images: np.ndarray) -> DualModePrediction:
        """Read the cached prediction of `scene`, checked against the images' size."""
        pred = DualModePrediction.load(self.root / f"{self.scene}.npz")
        assert pred.depth_surface.shape == images.shape[:3], (
            pred.depth_surface.shape,
            images.shape,
        )
        return pred


def divergent(pred: DualModePrediction, log_tol: float, angle_deg: float) -> np.ndarray:
    """Pixels (V, H, W) where the two modes disagree: the optical ones."""
    gap = np.abs(
        np.log(pred.depth_reflected.clip(1e-6)) - np.log(pred.depth_surface.clip(1e-6))
    )
    cos = (pred.normal_surface * pred.normal_reflected).sum(-1).clip(-1, 1)
    return pred.valid & ((gap > log_tol) | (np.degrees(np.arccos(cos)) > angle_deg))


def scale_onto(depth: np.ndarray, reference: np.ndarray, where: np.ndarray) -> float:
    """Return the median ratio reference / depth on `where`: depth's scale onto it."""
    assert where.any() and depth.shape == reference.shape == where.shape
    return float(np.median(reference[where] / depth[where]))


def followed_mode(
    backbone: np.ndarray, pred: DualModePrediction, optical: np.ndarray
) -> tuple[str, float, float]:
    """Return the mode the backbone follows on `optical`, and both log residuals."""
    agree = pred.valid & ~optical & (backbone > 0)
    out = []
    for depth in (pred.depth_surface, pred.depth_reflected):
        s = scale_onto(depth, backbone, agree)
        out.append(
            float(np.median(np.abs(np.log(backbone[optical] / (s * depth[optical])))))
        )
    return ("surface" if out[0] <= out[1] else "reflected"), out[0], out[1]


def flying(depth: np.ndarray, log_jump: float) -> np.ndarray:
    """Pixels (V, H, W) whose 3 x 3 window spans more than log_jump in log depth."""
    window = (1, 3, 3)
    hi, lo = maximum_filter(depth, window), minimum_filter(depth, window)
    return np.log(hi / lo.clip(1e-6)) > log_jump


def repair(
    backbone: np.ndarray,
    pred: DualModePrediction,
    *,
    log_tol: float,
    angle_deg: float,
    log_jump: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the depth with optical pixels set to scaled mode A, kept, optical."""
    assert backbone.shape == pred.depth_surface.shape and (backbone > 0).all()
    optical = divergent(pred, log_tol, angle_deg)
    out = backbone.copy()
    for v in range(len(backbone)):
        agree = pred.valid[v] & ~optical[v]
        if optical[v].any() and agree.any():
            s = scale_onto(pred.depth_surface[v], backbone[v], agree)
            out[v][optical[v]] = s * pred.depth_surface[v][optical[v]]
    keep = ~flying(out, log_jump)
    assert np.isfinite(out).all() and (out > 0).all()
    return out, keep, optical
